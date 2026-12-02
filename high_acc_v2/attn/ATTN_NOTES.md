# Attention offload (Granite 4.0 1B dense) - `high_acc_v2/attn`

**Why.** Your profile at about 130 tokens of context: `FLASH_ATTN_EXT` = 282 ms of a 651 ms token (it was 93 ms at about 20 tokens), about
1.7 ms per context token, all on the 300 MHz core (an F16 dot, an `expf` and an F16 multiply-add per head and position). Matmul is at the DDR wall.
Attention is now the part that grows with context, and it is where the grader's 1.62 tok/s comes from.

**What it is.** A second, small HLS IP (`attn_q`) that does attention for one layer and one query token:
reads that layer's K and V cache rows (4 KV heads x 128 halves per position, exactly as ggml stores them) from DDR **once**, shares each KV head
among its 4 query heads (GQA), two passes (scores + max, then exp / weighted V / normalise), writes 16 x 128 floats. One 128-bit AXI master,
direct into **HP2** (the port your design does not use yet). One job per layer per token (40 per decode token), started and polled from user space like the
GEMV jobs: no system call per job.

Model constants of this build: 16 Q heads, 4 KV heads, head dim 128, attention scale 1/128 (from the GGUF, passed per job), contexts up to 1024.

## Pieces

| path | what |
|---|---|
| `hls/attn_q.cpp/.h`, `attn_q_tb.cpp`, `run_attn_hls.tcl` | the kernel, its C testbench (vs double-precision softmax), the Vitis flow |
| `driver/attn_drv.c`, `attn_uapi.h` | driver: register page, query/result windows, **KV cache windows** (contiguous DMA memory the IP can read) |
| `driver/build_combined.sh`, `q4k-attn-overlay.dts` | ONE `gemv_q4k_drv.ko` containing both drivers + ONE overlay with both IPs (the grader takes one module and one dtbo) |
| `hal/attn_hal.c/.h`, `attn_hook.h` | user-space HAL and the ggml hook (`FLASH_ATTN_EXT` in the compute dispatcher) |
| `apply_attn.py` | llama.cpp patch: hook, CMake entry, and the KV cache allocation (CPU buffer of the KV cache comes from an attention window) |
| `build/build_vivado.tcl` | her `build_overlay.tcl` plus the attention IP on HP2 (set `U96_ATTN_IP_REPO`); her original is untouched |
| `tools/` | `csim_wsl.sh`, `test_attn.sh`, `attn_test.c`, `sim_attn_device.c` (host tests) |

## How the hook decides (so you know when it is silent)

It takes a `FLASH_ATTN_EXT` node only if: Q is F32 `[128, N, 16]`, K/V are F16 views of **a KV cache that lives in an attention window**, the mask is F16
and "plain causal" (leading zeros, then -inf, per query row), no sinks / row indirection / ALiBi / soft cap, one sequence, and the context fits the IP
(1024). Anything else, or any job error or timeout, leaves the node to ggml's CPU kernel unchanged (and a failure switches the offload off for the process).
Prompt processing works too: one IP job per prompt token (that token's causal length), so prefill attention is offloaded.
`GGML_ATTN_FPGA_PROFILE=1` prints why a node stays on the CPU and, at exit, the job count and where the time went. `GGML_ATTN_FPGA=0` turns it off.

## Build and bring-up (in this order)

1. **Kernel.** `vitis_hls -f hls/run_attn_hls.tcl` (csim must print `TEST PASSED`; `ATT_QH=1|2|4` trades DSPs for speed, default 2; look at the loop IIs
   in the csynth report: the pass loops should be II=1, `exp_stage` about II=4-6).
2. **Block design.** `U96_ATTN_IP_REPO=<attn_q_proj/solution1/impl/ip> ... vivado -mode batch -source build/build_vivado.tcl` with the same
   environment as your normal `build_overlay.tcl`. It adds the second IP at `0xA0010000` and connects its `m_axi_gmem` straight to `S_AXI_HP2_FPD`
   (no SmartConnect). Check timing (WNS >= 0) and the DSP/BRAM totals.
3. **Driver + overlay.** On the board: `driver/build_combined.sh` (one module) and
   `dtc -@ -I dts -O dtb -o q4k-attn-overlay.dtbo driver/q4k-attn-overlay.dts`. Load as you load the GEMV overlay today, with this dtbo instead.
   `dmesg | grep gemv_attn` should say `/dev/gemv_attn ready`. (For experiments the attention driver also builds alone: `driver/Makefile`.)
4. **llama.cpp.** `python3 runtime/apply_v2.py <llama>` then `python3 attn/apply_attn.py <llama>`, rebuild.
5. **Run** your `llama-cli` test with `GGML_ATTN_FPGA_PROFILE=1 GGML_PROFILE_OPS=1`. Expect `attn: attention IP ready, context up to 1024`,
   `attn: KV cache placed in a ... MiB window`, and `FLASH_ATTN_EXT` ms/graph far below 282.

## Verified here, and not

Verified on a PC: kernel C simulation (contexts 1..1024, `ATT_QH` 1/2/4, ASan/UBSan) against a double-precision softmax, worst error ~4e-7;
the real ggml (x86) with both patches applied: flash-attention graphs built as llama.cpp builds them, KV cache allocated through the patched allocation path,
decode and prompt cases (41 IP jobs, 1 and 3 threads), results within 1.4e-5 of ggml's own CPU kernel; an irregular mask, a context longer than the IP
supports, a failing job, a hanging job (2 s timeout) and `GGML_ATTN_FPGA=0` all give correct output via the CPU.
**Not verified (no Vitis, Vivado, board or kernel tree here):** HLS synthesis (II, timing, DSP/BRAM), the Tcl, the driver build (the GEMV
driver changes of v2 built and ran on your board, this adds a similar second driver), cache behaviour of the write-combined KV window on the real CPU,
any speed-up. The last WSL test run happened before WSL stopped responding; nothing changed in the tested code after it except packaging files.

## Things that can go wrong, and what they look like

* **CMA budget.** The KV window (about 80 MB at `-c 1024`: 40 layers x K+V x 1 KB per position) is allocated when llama.cpp creates the context, *before* the
  GEMV weights are staged (918 MB). If the weight staging then fails / falls back, lower `stage_mib` (the 128 MiB page-backed budget in the GEMV driver
  covers the rest; the module parameters are in `fpga_drv.c`). If the KV window cannot be allocated, llama.cpp silently uses ordinary memory and
  the attention stays on the CPU (`GGML_ATTN_FPGA_PROFILE=1` says so).
* **Write-combined KV.** The CPU writes each new K/V row through a write-combining mapping (cheap) but reading the cache on the CPU (the fallback path)
  is slow. That is why a failed job turns the offload off rather than retrying per layer. If you ever see `attn: job ... attention goes back to the CPU`, send me the line.
* **DSPs.** `ATT_QH=2` uses roughly 150 DSPs by my estimate (not synthesized); if the combined design does not fit or close timing at 250 MHz, rebuild with `ATT_QH=1`
  (half the speed, still tens of times faster than the CPU kernel).
* **Context.** Contexts above 1024 go to the CPU (build `ATT_MAXCTX=2048` for more, costs BRAM). The grader's `-c 1024` fits.

## Expected effect (estimate)

Per context position, 40 layers: about 256 cycles per layer (two passes of 64 beats x 2 cycles) = 41 us at 250 MHz, so about 5 ms per token at 130 positions
and 20 ms at 500, plus about 50 us per job of fixed cost (query copy, launch, result copy: about 2 ms per token). The CPU kernel needs about 1.7 ms per position.
