# Next board test: measure why head pinning slowed decode

Run this on the already configured board in a root Bash shell. Keep the current overlay, driver, single online CPU and 299999 kHz setting. Use the same llama-cli binary that printed u96_pin_q4 in the previous test.

This test runs baseline, pinning, then baseline again while recording Linux memory pressure and process faults. It should take approximately 8-15 minutes based on your previous two runs. Each run generates 16 tokens. The third run checks whether run order affects performance.

## 1. Check the board

```bash
cd /home/trash/soc/reg
ls -l ./llama-cli /dev/gemv_q4k
cat /sys/devices/system/cpu/online
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
pgrep -af 'llama-cli|llama-server|benchmark[.]py' || true
```

Expected CPU output is 0 and 299999. Stop any existing inference workload before continuing. Leave the loaded driver and overlay in place.

## 2. Set the model and log directory

Copy this whole block. If the model check fails, use the actual path from your previous successful CLI command in the model assignment.

```bash
cd /home/trash/soc/reg
model=/home/granite-round10/granite41-probe/classroom-replay/granite41-calibrated-88.1.gguf
test -r "$model" && echo "Model found" || echo "STOP: correct the model path"
logs=/home/trash/soc/reg/memory-check
mkdir -p "$logs"
echo "Logs will be in $logs"
```

The next block requires a readable model and refuses to overwrite an existing test log. For another attempt, change logs to /home/trash/soc/reg/memory-check-2 and create that directory.

## 3. Run the measurement

Copy the entire block, including the final closing parenthesis. It prints progress immediately. Normal CLI output goes to the named log files.

```bash
(
set -euo pipefail
test -r "$model"
test -x ./llama-cli
test -d "$logs"
for label in baseline-before pinned baseline-after; do
    test ! -e "$logs/$label.log" || {
        echo "STOP: $logs/$label.log exists. Choose a new logs directory."
        exit 1
    }
done

export GGML_ULTRA96_DMA_HEAPS=1 GGML_ULTRA96_Q4K=1
export GGML_ULTRA96_GQA64_CPU=1 GGML_ULTRA96_GQA_FPGA=0
export LLAMA_ULTRA96_DIRECT_KV=0 GGML_ULTRA96_Q4K_TILE_MIB=8
export GGML_ULTRA96_Q4K_PROFILE=1 GGML_ULTRA96_DECODE_PROFILE=1
export GGML_ULTRA96_RESIDENCY_AUDIT=1
unset GGML_ULTRA96_Q4K_COMPARE GGML_ULTRA96_FUSE_SWIGLU GGML_ULTRA96_TRACE
monitor=
client=
cleanup() {
    if [[ -n "$client" ]] && kill -0 "$client" 2>/dev/null; then
        kill -INT "$client" 2>/dev/null || true
        wait "$client" || true
    fi
    if [[ -n "$monitor" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for label in baseline-before pinned baseline-after; do
    pin=0
    if [[ "$label" == pinned ]]; then pin=1; fi
    echo "Starting $label. Log: $logs/$label.log"
    cat /proc/meminfo > "$logs/$label.before.meminfo"
    cat /proc/vmstat > "$logs/$label.before.vmstat"
    GGML_ULTRA96_PIN_Q4_FALLBACK=$pin ./llama-cli         -m "$model" -t 1 -tb 1 -c 256 -b 64 -ub 16         -fa on -ctk f16 -ctv f16 -n 16 --ignore-eos --no-warmup         --temp 0 --seed 42 --single-turn         -p 'The largest planet in the solar system is'         > "$logs/$label.log" 2>&1 &
    client=$!
    (
        while kill -0 "$client" 2>/dev/null; do
            date +%s
            cat /proc/meminfo
            cat /proc/vmstat
            cat "/proc/$client/stat" 2>/dev/null || true
            cat "/proc/$client/io" 2>/dev/null || true
            for kind in memory io cpu; do
                if [[ -r "/proc/pressure/$kind" ]]; then
                    echo "pressure-$kind"
                    cat "/proc/pressure/$kind"
                fi
            done
            sleep 2
        done
    ) > "$logs/$label.memory.log" 2>&1 &
    monitor=$!
    rc=0
    wait "$client" || rc=$?
    client=
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    monitor=
    cat /proc/meminfo > "$logs/$label.after.meminfo"
    cat /proc/vmstat > "$logs/$label.after.vmstat"
    echo "$label exited with status $rc"
    grep -E 'Generation:|eval time|u96_pin_q4|u96_residency|u96_dmabuf|^q4k:' "$logs/$label.log" || true
    if [[ "$rc" != 0 ]]; then
        echo "Stopped after a failed run. Send the logs already collected."
        exit "$rc"
    fi
done
echo "All three runs finished. Logs: $logs"
)
```

For progress from another board terminal, use:

```bash
tail -f /home/trash/soc/reg/memory-check/baseline-before.log
```

Change the filename to pinned.log or baseline-after.log as each run starts. Ctrl+C exits tail.

## 4. Package the results

After the test completes, run:

```bash
cd /home/trash/soc/reg
tar -czf "$logs.tar.gz" -C "$logs" .
ls -lh "$logs.tar.gz"
```

Bring back /home/trash/soc/reg/memory-check.tar.gz. It contains the three complete inference logs and memory samples. If attaching a tarball is inconvenient, bring back the three *.log inference files, the three *.memory.log files, and the before/after *.vmstat files.

The measurements will show whether pinning increases page faults, reclaim, storage reads or CPU contention. A rise in FPGA device time alone cannot explain the previous jump in CPU RMS normalization time from about 5 ms to 1.3 seconds per decode graph. The final baseline checks whether that regression persists after the pinned process exits.

## 5. Leave subsequent runs on the measured faster configuration

```bash
unset GGML_ULTRA96_PIN_Q4_FALLBACK
```

The pin retry remains an experiment. Use the baseline for the full score run until a candidate beats it in end-to-end decode timing.
