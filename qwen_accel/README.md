# Qwen2.5-0.5B Q8_0 whole-token accelerator (Ultra96-V2)

One HLS IP (`qwen_accel`) runs a whole decode step, or up to 2 prompt tokens at once: all 24 layers (RMSNorm, Q8 quantize, QKV+bias, RoPE, KV write, attention, O-proj, SiLU FFN, residuals) plus the final norm and `lm_head`. The residual stream stays in BRAM. The CPU supplies the embedding, RoPE tables and a layer table, starts the IP, polls a status word and copies the logits. One launch per token (or per 2 prompt tokens).

**Nothing here has been compiled, synthesized or run.** I had no C/C++ compiler or Vitis on the machine I wrote this on. I checked the engine pipeline (pack format, group assembly, accumulate line, column reduce) with a Python model, and checked that the patch script applies, is idempotent and finds its anchors in this exact llama.cpp tree. Everything else is code review only. The test ladder below is designed so the first failing stage tells you where to look.

## Files

| File | Purpose |
| --- | --- |
| `qwen_accel.cpp/.h`, `tb_qwen_accel.cpp`, `run_hls.tcl` | HLS kernel, C-sim/cosim testbench, flow script |
| `qwen_layout.h` | constants and mailbox layout shared by everything |
| `qwen_pack.h` | Q8_0 -> engine stream repack (HAL, tb and test share it) |
| `qwen_ref.h` | float reference of the whole datapath (tb and board test) |
| `qwen_drv.c`, `qwen_abi.h`, `qwen_regs.h` | ONE polling driver `qwen_drv.ko` (replaces `gemv_drv.ko` + `attn_drv.ko`), `/dev/fpga_qwen` |
| `qwen_hal.h` | user-space HAL: mmap, arena allocator, upload, launch, poll |
| `qwen_test.c`, `Makefile` | board test and build |
| `ggml_qwen_fpga.h` | the llama.cpp graph hook |
| `apply_llama_patch.py` | ONE script: embeds all headers, patches 3 llama.cpp files. Regenerate with `python3 build_patch.py` after editing any header |

## Design in one page

- **Boundary**: the hook in `ggml_cpu_try_fuse_ops()` fires on the first RMS_NORM (input `inp_embd`), scans the graph to `result_output`, validates it (plain Qwen2 graph, single sequence, cell index == position, causal mask, KV in the arena) and skips every node in between. Anything unexpected: the CPU runs the graph as before and the first reason is printed (`graph not offloaded (check at ggml_qwen_fpga.h:LINE ...)`).
- **Engines**: 2 identical engines, one AXI master each (`gmem0`, `gmem1`, one per HP port; two ports at 250 MHz give about 8 GB/s of port capacity, more than the DDR delivers). Matrix row `r` goes to engine `r%2`. Each engine reads ONE linear stream: 17-beat groups of 8 blocks (1 scale beat + 16 quant beats), same 34 bytes per block as ggml, so no bandwidth overhead. A 4 ns engine consumes 16 B/cycle, which is one block per 2.125 cycles, exactly the bus rate for 1 column; each engine does 16 int8 MACs per cycle (16 DSP). With B=2 columns a weight beat is reused twice, so prefill streams the weights once per 2 tokens (compute bound at that point).
- **Weights** are repacked once, at the first graph, into a physically contiguous non-cached arena (about 530 MiB). The KV cache is allocated by llama.cpp from the same arena (hook in the CPU buffer type), so the IP reads and writes the one true copy and there is no per-token KV copying.
- **Mailbox** (OCM is optional and OFF by default: on the stock Ultra96 image all 256 KiB of OCM holds firmware or its leftovers, see below) holds the mailbox (descriptor, embeddings, RoPE tables, layer table, status): CPU writes and polls it, the IP reads it through `gmem4` and writes the status word last. The driver defaults to a DDR mailbox (`use_ocm=0`). To try OCM, first verify a range is really unused and load with `use_ocm=1 ocm_base=0x...`; a dump of your board showed code at 0xFFFC0000, BL31 from 0xFFFEA000 and 0xdeadbeef fill in between.
- **Logits** go to a cached DDR buffer; the HAL invalidates it with one ioctl after the launch.
- **No interrupts.** The HAL polls the mailbox status word in user space. `ap_done` is only used by the diagnostic `QWEN_IOC_WAIT`.

## 1. HLS (Vitis HLS 2022.2)

```sh
vitis_hls -f run_hls.tcl                 # csim + csynth + export, 4 ns, xczu3eg
STEPS="csim" vitis_hls -f run_hls.tcl    # csim only
LAYERS=1 CLOCK_NS=5 vitis_hls -f run_hls.tcl
```

C-sim runs 5 launches (prefill 2, decode, B=2 with padding, B=2 with 2 logit columns, B=2 again) against `qwen_ref.h` and prints PASS/FAIL per quantity (tolerance is loose because Q8 requantization can flip a quant step). Cosim runs one decode launch only and is slow.

Check after `csynth` (history: v1 needed 1004 DSP / 692 BRAM18 / 266k LUT, v2 341 / 397 / 90k LUT; v3 = 2 engines at 16 MAC/cycle, 3 AXI masters, B<=2, 4-lane attention, 1024 positions): Fmax at 4 ns, DSP, BRAM18 (of 432), LUT (of 70k), and that the `w_compute` loops show II=2 and `w_fetch`/`w_assemble`/`w_accum`/`w_reduce` show II=1. If timing fails at 4 ns first try `CLOCK_NS=5`; fp32 `expf`/divide units and the 128-bit muxes are the usual longest paths. Knobs: `QW_MAXCTX` (score buffer, 1024 = 28 BRAM18), `QW_BMAX` (2; 1 halves the activation and FFN buffers again).

## 2. Vivado block design

Replace both old IPs by `qwen_accel` (add `qwen_proj/solution1/impl/ip` to the IP repo).

| Port | Connection |
| --- | --- |
| `s_axi_CTRL` | `M_AXI_HPM0_FPD`, **base 0xA0000000**, 64 KiB (same node the existing .dtbo describes). Remove the 0xA0010000 attention window |
| `m_axi_gmem0`, `m_axi_gmem1` | one per PS HP port (`S_AXI_HP0_FPD`, `S_AXI_HP1_FPD`), SmartConnect 1 SI / 1 MI each or direct. Address editor: `DDR_LOW` only. `gmem1` also carries the logits writes |
| `m_axi_gmem2` | mailbox master, light traffic: share HP0 through a 2 SI SmartConnect (with gmem0). Address editor: `DDR_LOW` **and `LPS_OCM`** (0xFFFC0000, 256 KiB) |
| `interrupt` | not present / leave open |
| `ap_clk` | 250 MHz PL clock, the same clock for the HP ports |

Everything fits behind two HP ports; the third master (`gmem2`) just joins one of them.

## 3. Board bring-up (Ultra96)

Program the bitstream and overlay with your existing loader (the .dtbo does not change), copy the HLS-generated `xqwen_accel_hw.h` next to `qwen_regs.h`, then:

```sh
make                       # qwen_drv.ko + qwen_test
sudo insmod qwen_drv.ko    # options: arena_mb=700 io_kb=4096 use_ocm=1 ocm_base=0xFFFC0000
dmesg | tail
sudo ./qwen_test           # stages 1-5
sudo ./qwen_test --bw      # + stage 6, full-size lm_head bandwidth
```

Stages and what a failure means:

1. device + mailbox read-back: driver or mapping problem (or OCM not writable; try `use_ocm=0`).
2. empty launch (`x` copied back): IP cannot read/write the mailbox, wrong register offsets, or OCM not reachable from `gmem4` (try `use_ocm=0`).
3. bad descriptor rejected: control flow of the IP.
4. norm + quantize + `lm_head` for B=1,2: engines, repack format, quantizer.
5. layers: QKV/RoPE/KV write/attention/FFN. Prefill 2 tokens, then a decode that reads the KV rows from DDR.
6. bandwidth: prints GB/s and the implied tok/s upper bound for a 525 MB token. This number, not the clock, decides the final speed.

If the bus hangs on insmod, the PL is not programmed or the register base is wrong. If a launch times out the IP is wedged: reboot before reloading the driver.

## 4. llama.cpp

```sh
python3 apply_llama_patch.py /path/to/llama.cpp          # --check, --revert also exist
cmake --build build -j4                                   # your Ultra96 toolchain
QWEN_TRACE=1 ./build/bin/llama-cli -m qwen2.5-0.5b-instruct-q8_0.gguf -c 1024 -t 1 -p "..." -n 64
QWEN_VALIDATE=1 ...      # FPGA result is compared with the CPU result for every graph, CPU result is used
```

Run as a user that can open `/dev/fpga_qwen` (mode 0666) and load the module before starting llama.cpp. The first graph uploads and repacks the weights (a few seconds on the 300 MHz core).

Environment: `QWEN_FPGA=0` (off), `QWEN_VALIDATE=1`, `QWEN_TRACE=1`, `QWEN_KV_MB=N` (arena space for the KV cache, default 96), `QWEN_TIMEOUT_S`. Build with `-DGGML_QWEN_FPGA_DISABLE` to compile the hook out.

Things that make the hook step aside (CPU path, correct but slow): context larger than the KV area (`-c` x 12 KiB per position must fit in `QWEN_KV_MB`; 1024 positions = 12 MiB), more than 1024 positions (`QW_MAXCTX`), several sequences or context shifting (cell index != position), embeddings output requested, LoRA/control vectors, a different model shape, `GGML_CPU_REPACK` weights. The log line says which check failed.

## Known risks and what I could not verify

- HLS synthesis, timing at 4 ns, and resource fit on the ZU3EG (the design uses about 4 x 16 DSP for the engines plus the attention lanes, and all large buffers are BRAM).
- The numerics tolerance in the tb/test is loose by design; the first real accuracy data will come from `QWEN_VALIDATE=1` on a prompt.
- OCM reachability and ownership: other firmware may use the top of OCM (BL31 usually sits at 0xFFFEA000 and up). The mailbox is 20 KiB at 0xFFFC0000. The driver self-tests CPU access and falls back to DDR.
- AXI write ordering: the IP relies on HLS waiting for write responses before it finishes (KV rows, status word).
- `dma_alloc_pages` (cached logits buffer) needs Linux 5.8 or newer; the driver falls back to coherent memory if it fails.
- Sampling on the CPU (top-k/top-p over 151936 logits) is not accelerated and can cost milliseconds per token at 300 MHz; greedy sampling is cheapest.
