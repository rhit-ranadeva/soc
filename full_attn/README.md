# Qwen2.5-0.5B decode attention on Ultra96

This package adds a second bus-mastering FPGA IP alongside the working Q8_0 GEMV. One hardware launch computes one layer's attention for one decoded token and one sequence, across all 14 query heads. The integration point is `ggml_compute_forward_flash_attn_ext_f16()` in `ggml/src/ggml-cpu/ops.cpp`. The patch runs before ggml selects its regular and split-KV paths. The existing GEMV hook lives in a different file, `ggml-cpu.c`.

## What the hardware computes

For query head `h`, the KV head is `g = h / 7` using integer division. Each vector has 64 elements. For each visible cache row `t`, the score is `dot(Q[h], K[t,g]) * scale + bias[t]`. The output is the softmax-weighted sum of `V[t,g]`. The IP computes a running maximum, exponential sum and weighted value vector for each head, then normalizes. It reads each active K/V head vector once and reuses it across seven query heads. The dot product has four multiplier lanes and a fixed reduction tree. Resource utilization and achieved loop intervals are available after synthesis.

The provided CPU type table selects `ggml_vec_dot_f16_f32` for FP16 keys. Queries stay FP32 from ggml through the FPGA. K and V use IEEE binary16, and arithmetic and output use FP32. The GGUF filename's Q8_0 refers to model weights. The attention hook checks the actual cache types separately at runtime. The model geometry comes from Qwen's published configuration. [Qwen2.5-0.5B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)

| ggml input | Accepted shape in ggml dimension order | Handling |
| --- | --- | --- |
| Q | F32 `[64, 1, 14, 1]` | Honor the head stride, copy each query row |
| K, V | F16 `[64, cache_rows, 2, 1]` | Honor separate row and head strides for K and V |
| Mask | Absent or F16, one shared head, enough columns | Drop negative infinity and preserve finite additive biases |
| KV row map | Absent or I32, contiguous along columns | Gather in logical order, skip negative indices, preserve repeated indices |
| Output | F32 `[64, 14, 1, 1]`, contiguous head rows | Commit after a successful job and any selected validation |

The limit is **4,096 visible logical KV rows** after masking and row mapping. Larger padded caches can qualify. A job with every row masked produces zero. Prefill, multi-sequence batches, other head sizes or cache types, per-head masks, sinks, nonzero ALiBi/softcap, explicit reference mode, and requests above capacity use the CPU. The kernel assumes finite Q/K/V and finite unmasked logits, as expected in normal model inference.

## Files

| Purpose | Files |
| --- | --- |
| HLS design, testbench, IP export | `attn_decode.cpp`, `attn_decode.h`, `attn_layout.h`, `tb_attn_decode.cpp`, `run_hls.tcl` |
| Linux polling driver and board build | `attn_drv.c`, `attn_abi.h`, `Makefile` |
| Board application and numerical reference | `attn_test.c`, `test_vectors.h` |
| Shared userspace HAL and ggml adapter | `attn_fpga_hal.h`, `attn_ggml.hpp` |
| llama.cpp installer and overlay loading/address lookup | `apply_attn_patch.py`, `attn_base.py` |
| Host-only integration and installer tests | `tests/test_hook.cpp`, `tests/test_patch.py` |

## 1. Run the host checks

From the extracted directory on Linux, use a C compiler, a C++11 compiler and Python 3.

```sh
make check
```

The C++ testbench checks every one of the 896 output elements against an independent FP64 two-pass reference. Cases cover zero and one token, GQA head sharing, a uniform average, an FP32 query sensitive to half rounding, finite bias, masked holes containing NaNs, fully masked rows, large logits, 512, 513 and 4,096 rows. It also checks over-capacity rejection. The four-worker harness exercises row gathering, different K/V strides, CPU fallback, retry, timeout and a deliberately corrupted hardware result. Simulated errors in this harness are expected.

## 2. Synthesize and export the IP

Use Vitis HLS 2022.2 with the Vivado IP flow. The default part is `xczu3eg-sbva484-1-e` and the clock target is 10 ns. Compare these to the **PART** and PL clock in your working GEMV project. Set `ATTN_PART` and `ATTN_PERIOD_NS` to override them when needed.

```sh
vitis_hls -f run_hls.tcl
```

To include RTL co-simulation of the short numerical cases in that run:

```sh
ATTN_COSIM=1 vitis_hls -f run_hls.tcl
```

The script resets its generated `build/attn_hls` project on each run. It runs C simulation, synthesizes `attn_decode`, optionally co-simulates, and exports the IP to `build/attn_hls/solution1/impl/ip/`. It copies the **generated** `xattn_decode_hw.h` into this package directory. The Linux driver includes that exact file. Carry it to the board with the sources when synthesizing on another machine. Inspect `build/attn_hls/solution1/syn/report/attn_decode_csynth.rpt` for area, timing and achieved loop intervals before adding the IP to the combined design. The two IPs must fit together on the ZU3EG.

## 3. Extend the Vivado block design

Add the exported directory to the IP repository and instantiate `attn_decode` in your existing GEMV design.

| New interface | Connection in the combined design |
| --- | --- |
| `s_axi_CTRL` | A separate output of the PS-to-PL control interconnect. Assign attention `0xA001_0000` with a 64 KiB range and keep GEMV at `0xA000_0000` as specified by its DTBO. |
| `m_axi_gmem0` | First PL-to-DDR path, shared with GEMV master 0. This attention port reads Q, K and mask biases. |
| `m_axi_gmem1` | Second PL-to-DDR path, shared with GEMV master 1. This attention port reads V and writes the normalized output. |
| `ap_clk`, `ap_rst_n` | The working PL clock and its synchronized active-low peripheral reset. Connect SmartConnect and PS AXI clocks as in the working design. |
| `interrupt`, if exposed by HLS | Leave unconnected. The driver sets GIE and IER to zero and polls `ap_done`. |

With your two existing SmartConnect blocks, each currently 1 SI / 1 MI, a straightforward combined design is **2 SI / 1 MI on each data SmartConnect**. Connect that port's GEMV master to S00, the new attention master to S01, and M00 to the existing PS HP port. A SmartConnect SI accepts an incoming AXI master. The attention design shares computation across heads and exposes two data ports. The two data ports do not imply two copies of its attention computation.

In Address Editor, assign a DDR segment reachable by **both new bus masters** as well as the PS control range for the IP. The driver uses the Ultra96's direct low-DDR PL DMA configuration, with a 32-bit DMA mask and 64-bit HLS base-address registers. The manual platform-device setup assumes a flat PL DMA address space without an IOMMU or bus address translation. A different memory topology requires a DMA-configured platform device for that hardware.

Validate the block design, generate the bitstream, and export the matching HWH. Give the new `.bit` and `.hwh` the same stem. Place your existing GEMV `.dtbo` alongside them with that stem. The attention driver uses its fixed MMIO window at `0xA001_0000`–`0xA001_FFFF`; use this exact assignment in Vivado. The old DT node continues to identify GEMV. This package uses the existing overlay file, including its existing GIC symbol dependency.

## 4. Build and test on Ultra96, without llama.cpp

On the board, the running kernel needs its matching configured build tree and module symbol versions. Use the same setup that builds your GEMV driver.

```sh
make
# If the kernel tree is elsewhere:
# make KDIR=/absolute/path/to/the/matching/kernel/build
```

`make` builds both `attn_drv.ko` and `attn_test`. `make app` builds only the standalone application. Before programming the combined design, stop FPGA clients and unload any currently loaded attention and GEMV modules. Program the combined overlay with your existing PYNQ loader before loading the module. Then run these commands from a root shell.

```sh
insmod ./attn_drv.ko
./attn_test
./attn_test --reps 10
```

The module takes no required arguments. `attn_base.py` is optional for inspecting the HWH or loading the overlay during development. MMIO access to an unclocked or unprogrammed PL slave can stall the PS interconnect.

The application opens `/dev/fpga_attn` and uses the same HAL and ioctl as llama.cpp. A missing device or failed transaction exits with failure. Each numerical case reports its worst absolute error and the average end-to-end ioctl time, including copying inputs into coherent DMA buffers, polling and copying the output. It also tests rejection of an invalid ABI version and excessive row count. The standalone test runs independently of the GEMV driver. To run both accelerators in llama.cpp, load your existing `gemv_drv.ko` using your working procedure as well. If its large CMA arena competes for space, load attention first.

### Where polling and data movement happen

In `attn_ioctl()`, the driver serializes each job, checks idle, copies the user buffers, programs their **DMA** addresses and the scalar registers, issues `dma_wmb()`, and writes `CTRL_START`. The completion poll is this call in `attn_drv.c`:

```c
ret = readl_poll_timeout(base + REG(AP_CTRL), ctrl, ctrl & CTRL_DONE,
                         5, (u64)timeout_ms * 1000);
```

The read captures the clear-on-read `ap_done` bit. After completion the driver checks the IP's status word, applies `dma_rmb()`, and copies the FP32 output. The default timeout is 2,000 ms. After a timeout the driver rejects new work and pins its DMA allocations and module because the device could still complete a write. Reboot the board before reprogramming in that state. Under normal operation stop clients and unload both modules before reprogramming.

The device never receives a userspace or ggml pointer. For a packed contiguous run of physical KV rows the integration passes the original span to the driver. For indirect or strided views it gathers the visible rows first. The driver still copies both spans to coherent buffers on every call. KV contents can change at the same tensor address across tokens and layers.

## 5. Install the integration and check live outputs

On the machine where you build llama.cpp, apply the script to the **same source revision** used for the profile. The installer recognizes the dispatch structure in the supplied excerpt.

```sh
python3 apply_attn_patch.py /path/to/llama.cpp
cmake --build /path/to/llama.cpp/build -j4
```

Use your existing Ultra96-configured build directory in the second command, and deploy that build as you did for GEMV. The patch installs four headers under `ggml/src/ggml-cpu/attn_fpga/` and inserts two marked blocks in `ops.cpp`. It accepts a direct `ops.cpp` path too. Running it twice is safe. To remove the hook while preserving edits elsewhere in the file, run:

```sh
python3 apply_attn_patch.py /path/to/llama.cpp --revert
```

The integration compiles on Linux AArch64. Use the C++ definition `GGML_FPGA_ATTN_DISABLE` to compile it out. At runtime, use your existing command line with CPU flash attention enabled and FP16 K and V caches. The character device defaults to root-only, as used by the standalone test. Run the validation command with the same device access for both accelerators.

```sh
MODEL=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf
GGML_ATTN_FPGA=1 GGML_ATTN_TRACE=1 GGML_ATTN_VALIDATE=1 \
    ./build/bin/llama-bench -m "$MODEL" -ngl 0 -fa 1 -ctk f16 -ctv f16 \
    -p 0 -n 8 -t 4 -r 1
```

`GGML_ATTN_VALIDATE=1` compares every completed FPGA output against the actual `ggml_compute_forward_flash_attn_ext_f16_one_chunk()` from your build. `N>1` checks the first result and every Nth result thereafter. The elementwise tolerance is `2e-4 + 3e-4 * abs(cpu)`. A mismatch reports the head, dimension and values, falls back for that operation, and disables new hardware submissions for that process. Short contexts, long contexts and your normal prompts are all worth including in this first run.

Look for **jobs > 0, checked > 0, mismatches = 0, device_errors = 0**. A prompt-only run can legitimately give zero jobs. The trace prints the first shape-skip reason and first job's logical column count and visible row count. Its summary includes shape skips, packing declines, device errors, and cumulative packing and ioctl time. A successful standalone test proves the device path; a nonzero job count proves the deployed llama.cpp actually used it.

### Measure the change

Use `GGML_ATTN_VALIDATE=0` for timing. Compare otherwise identical runs with `GGML_ATTN_FPGA=0` and `GGML_ATTN_FPGA=1`, keeping GEMV enabled for both. The `GGML_ATTN_*` variables affect attention only. For example, from your deployed llama.cpp directory, in a shell with access to both devices:

```sh
MODEL=/path/to/qwen2.5-0.5b-instruct-q8_0.gguf
for mode in 0 1; do
    GGML_ATTN_FPGA=$mode GGML_ATTN_VALIDATE=0 GGML_ATTN_TRACE=1 \
        ./build/bin/llama-bench -m "$MODEL" -ngl 0 -fa 1 -ctk f16 -ctv f16 \
        -p 0 -n 32 -d 0,512 -t 4 -r 5
done
```

This example measures token generation at two context depths. If your checkout's `llama-bench --help` has different flags, use your current inference command with a fixed prompt, generation length and thread count. Record generation tokens/s and compare prompt evaluation separately. The profiler's 10.43% is self time across the whole sampled run and includes both prompt and decode calls to the named function. It cannot establish the benefit of accelerating its decode subset. At 512 visible rows the driver copies 256 KiB of K and V per layer per token, plus Q, bias and output. Those transfers and the polling round trip count toward the measured latency.

## Verification status

The native HLS-source testbench passed all ten numerical cases and invalid-length rejection. The maximum absolute error across those ten cases was below `7e-7` using the native math path. The board application compiled on the host. The real ggml adapter and HAL passed a four-thread simulated-device test, including failed submissions and detection of an injected incorrect result. The installer applied to the supplied `snippet_ops.cpp` twice and reverted it byte-for-byte. In an additional host harness the patched excerpt's actual dispatcher, scalar loop and split-KV reduction ran at 23 and 513 slots with scalar stand-ins for missing ggml primitives. Hardware-success, device-busy fallback and reference-mode outputs matched the FP64 comparison in all six runs.

Vitis HLS synthesis and RTL co-simulation, the matching PYNQ kernel-module build, Vivado timing/resource closure, a full llama.cpp build for the board, and physical FPGA accuracy/latency still need verification in your toolchain. Generate the register header, bitstream and HWH from your implemented design.

[AMD Vitis HLS 2022.2 IP interfaces](https://docs.amd.com/r/2022.2-English/ug1399-vitis-hls/Interfaces-for-Vivado-IP-Flow) · [Linux DMA API guide](https://www.kernel.org/doc/html/latest/core-api/dma-api-howto.html) · [llama-bench options](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)
