# Test the split vocabulary projection on Ultra96

The vocabulary projection calculates one score per vocabulary entry. This test gives the FPGA a fixed slice capped at 32 MiB and leaves the other rows on the CPU. The slice may be smaller because one FPGA job can cover at most 16,384 rows. The HAL uses a single DMA heap import for that slice with the existing 96 MiB free-memory guard.

## 1. Build and install

Rebuild llama-cli on the LRC using the ARM64 build flags in the repository README. Copy it to the board as /home/trash/soc/reg/llama-cli-split. Copy the updated source/runtime/driver directory as well. The bitstream and DTBO already loaded for the Granite 4.1 replay support these jobs.

On the idle board, build and replace the driver. Stop inference before unloading the module. Keep the existing overlay in place.

```bash
cd /home/trash/soc/reg
make -C source/runtime/driver -j2
modinfo -F vermagic source/runtime/driver/gemv_q4k_drv.ko
uname -r
```

After the build succeeds and vermagic matches, run:

```bash
rmmod gemv_q4k_drv &&
    insmod source/runtime/driver/gemv_q4k_drv.ko profile_dma=1 stage_mib=896 page_stage_mib=832 reserve_mib=64 &&
    ls -l /dev/gemv_q4k
```

## 2. Compare the three modes

Use one online core at 299999 kHz and the same verified GGUF as before. Substitute its actual path below. This block requires a fresh /home/trash/soc/reg/vocab-split-test directory. Expected run time is several minutes per mode.

```bash
(
set -euo pipefail
cd /home/trash/soc/reg
model=/absolute/path/to/your-verified-model.gguf
test -r "$model"
test -x ./llama-cli-split
test -c /dev/gemv_q4k
logs=/home/trash/soc/reg/vocab-split-test
mkdir "$logs"

export GGML_ULTRA96_DMA_HEAPS=1 GGML_ULTRA96_Q4K=1 GGML_ULTRA96_Q4K_TILE_MIB=8
export GGML_ULTRA96_GQA64_CPU=1 GGML_ULTRA96_GQA_FPGA=0 LLAMA_ULTRA96_DIRECT_KV=0
export GGML_ULTRA96_Q4K_PROFILE=1 GGML_ULTRA96_DECODE_PROFILE=1 GGML_ULTRA96_RESIDENCY_AUDIT=1
unset GGML_ULTRA96_PIN_Q4_FALLBACK GGML_ULTRA96_Q4K_COMPARE GGML_ULTRA96_FUSE_SWIGLU

for mode in 0 2 1; do
    echo "Starting mode $mode. Log at $logs/mode-$mode.log"
    cat /proc/vmstat > "$logs/mode-$mode.before.vmstat"
    GGML_ULTRA96_VOCAB_SPLIT=$mode ./llama-cli-split -m "$model" \
        -t 1 -tb 1 -c 256 -b 64 -ub 16 -fa on -ctk f16 -ctv f16 \
        -n 16 --ignore-eos --no-warmup --temp 0 --seed 42 --single-turn \
        -p 'The largest planet in the solar system is' > "$logs/mode-$mode.log" 2>&1
    cat /proc/vmstat > "$logs/mode-$mode.after.vmstat"
    grep -E 'Generation:|u96_vocab_register|u96_residency' "$logs/mode-$mode.log" || true
done
)
```

Mode 0 uses the original HAL behavior. Confirm that the full vocabulary import fails as in the original baseline. Mode 2 waits for the FPGA slice before computing the CPU rows. Mode 1 starts the FPGA slice and computes the CPU rows before collecting the FPGA result. The split modes use the CPU for vocabulary operations with multiple input columns. The rest of the model continues to use the usual GEMV dispatch.

## 3. Read the results

```bash
cd /home/trash/soc/reg
grep -h 'u96_vocab_split' vocab-split-test/mode-1.log | tail -8
tar -czf vocab-split-test.tar.gz vocab-split-test
```

A successful split logs ok=1. In mode 1, ready=1 and wait_ns=0 mean the FPGA had completed when the driver checked after CPU compute. copy_ns is the separate result collection cost. cpu_us measures the CPU rows and total_us covers the split projection. The first start_us can include the one-time registration. The aggregate FPGA busy_ns counter covers legacy synchronous jobs. Use the per-projection timings for split jobs.

Compare the generated text and generation rate across the three runs. Check pgscan_direct and pgmajfault before and after each run. A separate diagnostic run with GGML_ULTRA96_Q4K_COMPARE=1 checks sample logits on both sides of the split against CPU results and logs u96_vocab_numeric. Leave it unset for speed measurements.

Bring back /home/trash/soc/reg/vocab-split-test.tar.gz.
