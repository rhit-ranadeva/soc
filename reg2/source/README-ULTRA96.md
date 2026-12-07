# Reproduce and profile the Granite 4.1 3B run on Ultra96-V2

The board replay scored **89.3/100 at 0.56 decode tok/s** on 50 public items. It used one Cortex-A53 core at **299.999 MHz**, one thread for both prompt processing and generation, and PL0 at **249.9975 MHz**. The exact model is `q3-q4-calibrated-control.gguf` with SHA-256 `a906456064cc4eb077b7300bdcfaec4f6b4a803e4040b734ff31b1ace4eff50e`. [Board report](reports/granite41-89.3-public.json)

## Source files

| File | Role in the run |
| --- | --- |
| [gemv_q4k_pair.cpp](source/hls/gemv_q4k_pair.cpp) and [header](source/hls/gemv_q4k_pair.h) | Dual-engine scatter-gather GEMV, packed Q3_K/Q4_K weights, Q8_K activations and AXI bus-master DMA. HLS top is `gemv_q4k_sg_pair`. |
| [gemv_mixed_tb.cpp](source/hls/gemv_mixed_tb.cpp), [run_mixed_hls.tcl](source/hls/run_mixed_hls.tcl), [build_overlay.tcl](source/hls/build_overlay.tcl) and [board design](source/hls/Ultra96_Design_bd.tcl) | HLS testbench and hardware build inputs. Use the supplied bitstream and matching HWH to replay the measured hardware. |
| [ggml-cpu.c](ggml/src/ggml-cpu/ggml-cpu.c) | Quantizes the GEMV input, dispatches eligible matmuls to the FPGA and recomputes failed operations on the CPU. It also contains the graph timing hook. |
| [gemv_q4k_hal.c](ggml/src/ggml-cpu/gemv_q4k_hal.c) and [UAPI](ggml/src/ggml-cpu/gemv_q4k_uapi.h) | Compiled HAL, including DMA-BUF weight imports, GEMV submission and counters. |
| [ops.cpp](ggml/src/ggml-cpu/ops.cpp) | Grouped CPU attention for Granite's 64-wide heads and five query heads per KV head. Keys and values use an FP16 cache. Query, accumulation and output are FP32. |
| [fpga_drv.c](source/runtime/driver/fpga_drv.c) and [driver Makefile](source/runtime/driver/Makefile) | Kernel module source for DMA registration, page-table setup, AXI-Lite programming and FPGA timing. |
| [overlay.py](source/runtime/overlay.py), [DTS](Ultra96_Design_wrapper.dts) and [server.cpp](tools/server/server.cpp) | Board overlay loader, device-tree source and Linux ARM64 server defaults. Set the runtime environment explicitly for both binaries. |

The run used separate CPU attention and FPGA projection jobs. The FPGA attention IP in the bitstream expects four query heads per KV head and 128-wide heads. The replay kept that IP disabled.

## Build and set up the board

Build the binaries with the ARM64 CMake command in [README.md](README.md). The paths below assume `build/bin/llama-cli` and `build/bin/llama-server` are available on the board. Run from the package root on an idle board. Use a root shell for overlay and clock setup, and for the tests if the DMA heaps and device node are root-only. The setup expects the running kernel to match the supplied `gemv_q4k_drv.ko`.

Verify the model and hardware first.

```bash
model=/absolute/path/to/q3-q4-calibrated-control.gguf
python3 verify_submission.py --model-file "$model"
```

If the board is already configured for this exact overlay and driver at the clocks below, reuse that setup. For a fresh setup, check for competing workloads and overlays before loading anything.

```bash
pgrep -af '(^|/)(llama-server|llama-cli|llama-bench)[^[:space:]]*([[:space:]]|$)|(^|/)benchmark[.]py[[:space:]]' || true
find /sys/kernel/config/device-tree/overlays -mindepth 1 -maxdepth 1 -type d
lsmod | grep -E 'gemv|gqa' || true
```

Proceed with a free board and an empty overlay list. This example assumes the `userspace` CPU governor is already selected. Save the current online cores and frequency before changing them so you can restore them at the end of the test.

```bash
cpu=/sys/devices/system/cpu
clock="$cpu/cpu0/cpufreq"
slot=/sys/kernel/config/device-tree/overlays/granite41-replay
test "$(cat "$clock/scaling_governor")" = userspace || exit 1
test -z "$(find /sys/kernel/config/device-tree/overlays -mindepth 1 -maxdepth 1 -print -quit)" || exit 1
test -c /dev/dma_heap/reserved && test -c /dev/dma_heap/system || exit 1
saved_khz=$(cat "$clock/scaling_setspeed")
saved_cores=$(cat "$cpu"/cpu[123]/online)

(
    set +eu
    if [[ -r /etc/environment ]]; then set -a; source /etc/environment; set +a; fi
    for f in /etc/profile.d/*.sh; do [[ ! -r "$f" ]] || source "$f"; done
    /usr/local/share/pynq-venv/bin/python3 source/runtime/overlay.py \
        Ultra96_Design_wrapper.bit --clock 250 --layout sg
)
mkdir "$slot"
cat Ultra96_Design_wrapper.dtbo > "$slot/dtbo"
test "$(cat "$slot/status")" = applied
insmod ./gemv_q4k_drv.ko profile_dma=1 stage_mib=896 page_stage_mib=832 reserve_mib=64
test -c /dev/gemv_q4k
for i in 1 2 3; do printf '0\n' > "$cpu/cpu$i/online"; done
printf '299999\n' > "$clock/scaling_setspeed"
cat "$cpu/online" "$clock/scaling_cur_freq"
free -m
```

The expected clock output is CPU `0` online and `299999` kHz. The overlay loader checks PL0. The replay ran headless with the PYNQ desktop and Jupyter stopped. Other running processes can change available RAM and DMA residency.

## llama-cli smoke test and profiling

Set the replay's execution and profiling flags in the shell launching llama.cpp.

```bash
export GGML_ULTRA96_DMA_HEAPS=1
export GGML_ULTRA96_GQA64_CPU=1
export GGML_ULTRA96_GQA_FPGA=0
export LLAMA_ULTRA96_DIRECT_KV=0
export GGML_ULTRA96_Q4K_TILE_MIB=8
unset GGML_ULTRA96_FUSE_SWIGLU GGML_ULTRA96_Q4K_COMPARE

export GGML_ULTRA96_Q4K_PROFILE=1
export GGML_ULTRA96_DECODE_PROFILE=1
export GGML_ULTRA96_RESIDENCY_AUDIT=1
```

Run a fixed-length diagnostic with one prompt thread and one decode thread. Use the same prompt and flags when comparing changes. This CLI test forces Flash Attention and explicitly selects the FP16 KV types. The benchmark replay uses the server defaults for those arguments.

```bash
set -o pipefail
./build/bin/llama-cli \
    -m "$model" -t 1 -tb 1 -c 256 -b 64 -ub 16 \
    -fa on -ctk f16 -ctv f16 -n 128 --ignore-eos --no-warmup \
    --temp 0 --seed 42 --single-turn -p 'The largest planet in the solar system is' \
    2>&1 | tee granite41-cli-profile.log

grep -E 'u96_graph_us|u96_gemv|u96_residency|u96_dmabuf|^q4k:|^q4k_hal:|eval time' \
    granite41-cli-profile.log
```

Wait for normal process exit to collect the final audit lines. Read CLI eval time for the prompt's decode rate. The prompt and context lengths affect the rate.

| Setting or log field | What it measures |
| --- | --- |
| `profile_dma=1` with `GGML_ULTRA96_Q4K_PROFILE=1` | Kernel and HAL timing in `u96_gemv` and the exit summary. `device_ns`, `dispatch_ns`, `submit_ns` and weight bytes are cumulative. Use differences between decode samples. For FPGA payload bandwidth in GB/s, divide the weight-byte difference by the device-nanosecond difference. |
| `GGML_ULTRA96_DECODE_PROFILE=1` | `u96_graph_us` logs per-graph operation times in microseconds, including `MUL_MAT` and `FLASH_ATTN_EXT`. Keep the thread count at one for this hook. |
| `GGML_ULTRA96_RESIDENCY_AUDIT=1` | `u96_residency` logs registration failures, submission failures, and the CPU and FPGA weight matvec counts. Its counts include single-column startup graphs. `u96_dmabuf` shows the imported bytes. |
| `GGML_ULTRA96_Q4K_COMPARE=1` | Optional numerical debugging against CPU dot products. Unset it for performance runs because the hook tests for the variable's presence. |

The measured run imported **1,475,870,720 bytes** and reported **zero staged bytes**, **one registration failure**, and **639 CPU weight matvecs**. The failing tensor was the 144,506,880-byte tied vocabulary projection and embedding. A CLI smoke run can produce different counts because it uses one short prompt.

## Replay the 50 public items

Use the Lab 1 server harness for the comparable score and tok/s. On the board, while the overlay and clocks above are active, keep the same environment and run the following from the repository root. The instrumentation script writes changes to a private harness copy and retains the server log when requested.

```bash
export KEEP_SERVER_LOG=1
course=/home/lab1/llama-bench
out=$(mktemp -d "$PWD/granite41-public50.XXXXXX")
cp -a "$course" "$out/course-benchmark"
python3 source/runtime/instrument_benchmark.py "$out/course-benchmark"

timeout --signal=INT --kill-after=45s 3600s \
    python3 -u "$out/course-benchmark/benchmark.py" \
    --llama-server "$PWD/build/bin/llama-server" --model "$model" \
    --threads 1 --team group-15-granite --split public --seed 42 \
    --n-hellaswag 20 --n-arc 20 --n-ifeval 10 --item-timeout 160 \
    --out "$out/public.json" --report
```

Use `quality.score_100` and `performance.decode_tok_s` from `public.json`. The measured replay completed 50 items with zero errors in 3,121.96 seconds. A single CLI prompt does not produce the benchmark score.

After stopping llama.cpp, unload the module, remove the overlay registration created above, and restore the CPU settings.

```bash
rmmod gemv_q4k_drv && rmdir "$slot"
i=1
while read -r state; do
    printf '%s\n' "$state" > "$cpu/cpu$i/online"
    i=$((i + 1))
done <<< "$saved_cores"
printf '%s\n' "$saved_khz" > "$clock/scaling_setspeed"
```

Restart any PYNQ services you paused for the test.
