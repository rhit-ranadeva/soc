#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
here=$PWD
label=${1:?run label required}
model=${2:-"$here/granite-h-1b-pure-q4k.gguf"}
hardware=${3:-"$here"}
threads=${THREADS:-4}
item_timeout=${ITEM_TIMEOUT:-60}
layout=${LAYOUT:-contiguous}
dma_only=${DMA_ONLY:-0}
basename=${OVERLAY_BASENAME:-granite_round7}
binary=${SERVER_BINARY:-"$here/llama-server-granite-ssm"}
module=${DRIVER_MODULE:-"$here/driver/gemv_q4k_drv.ko"}
overlay_dts=${DRIVER_DTS:-"$here/driver/$layout.dts"}
hellaswag=${N_HELLASWAG:-20}
arc=${N_ARC:-20}
ifeval=${N_IFEVAL:-10}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ && "$basename" =~ ^granite_round7[a-zA-Z0-9_-]*$ ]]
[[ "$(id -u)" = 0 && -r "$model" && -x "$binary" ]]
[[ "$hellaswag" =~ ^[0-9]+$ && "$arc" =~ ^[0-9]+$ && "$ifeval" =~ ^[0-9]+$ ]]
exec 9>"$here/run.lock"
flock -n 9
test ! -e "$here/$label"
mkdir "$here/$label"
out="$here/$label"

cpu=/sys/devices/system/cpu
clock="$cpu/cpu0/cpufreq"
overlays=/sys/kernel/config/device-tree/overlays
prior="$overlays/Ultra96_Design_wrapper"
test_slot="$overlays/granite-round7"
manager=/sys/class/fpga_manager/fpga0
firmware=Ultra96_Design_wrapper.bin
pynq=/usr/local/share/pynq-venv/bin/python3
test "$(cat "$prior/status")" = applied
test ! -e "$test_slot"
test -s "/lib/firmware/$firmware"
test -z "$(ps -C llama-server,llama-cli,llama-server-gr -o stat= | grep -v '^Z' || true)"
test ! -d /sys/module/gemv_q4k_drv
test ! -d /sys/module/tiled_gemv_drv
test ! -L /sys/bus/platform/devices/a0000000.fabric/driver
test "$(cat "$clock/scaling_governor")" = userspace
cat "$prior/dtbo" > "$out/original.dtbo"
test -s "$out/original.dtbo"
sha256sum "/lib/firmware/$firmware" > "$out/original-firmware.sha256"
flags=$(cat "$manager/flags")
old_frequency=$(cat "$clock/scaling_setspeed")
for i in 1 2 3; do cat "$cpu/cpu$i/online"; done > "$out/original-online"

with_pynq() (
    set +eu
    if [[ -r /etc/environment ]]; then set -a; source /etc/environment; set +a; fi
    for f in /etc/profile.d/*.sh; do [[ ! -r "$f" ]] || source "$f"; done
    "$pynq" "$@"
)

with_pynq -c 'from pynq import Clocks; print(" ".join(str(getattr(Clocks, f"fclk{i}_mhz")) for i in range(4)))' > "$out/original-fclks"
python3 -c 'import sys; assert len([float(x) for x in open(sys.argv[1]).read().split()]) == 4' "$out/original-fclks"

restore() {
    local rc=$? i state
    trap - EXIT
    set +e
    if [[ -d /sys/module/gemv_q4k_drv ]] && ! rmmod gemv_q4k_drv; then
        echo 'Q4_K module still in use; leaving the test overlay loaded.'
        rc=1
    else
        if [[ -d "$test_slot" ]]; then rmdir "$test_slot" || rc=1; fi
        if [[ ! -d "$prior" ]]; then
            if sha256sum -c "$out/original-firmware.sha256"; then
                printf '%s\n' "$flags" > "$manager/flags" || rc=1
                printf '%s\n' "$firmware" > "$manager/firmware" || rc=1
                with_pynq -c 'from pynq import Clocks; import sys; [setattr(Clocks, f"fclk{i}_mhz", x) for i,x in enumerate(map(float, open(sys.argv[1]).read().split()))]' "$out/original-fclks" || rc=1
                mkdir "$prior" && cat "$out/original.dtbo" > "$prior/dtbo" || rc=1
            else
                rc=1
            fi
        fi
        test "$(cat "$prior/status")" = applied && cmp "$out/original.dtbo" "$prior/dtbo" || rc=1
    fi
    printf '%s\n' "$old_frequency" > "$clock/scaling_setspeed" || rc=1
    i=1
    while read -r state; do
        printf '%s\n' "$state" > "$cpu/cpu$i/online" || rc=1
        i=$((i + 1))
    done < "$out/original-online"
    cat "$cpu/online" "$clock/scaling_cur_freq" > "$out/restored-cpu"
    printf '%s\n' "$rc" > "$out/exit"
    exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$dma_only" != 1 ]]; then
    cp -a /home/lab1/llama-bench "$out/course-benchmark"
    python3 "$here/instrument_benchmark.py" "$out/course-benchmark"
    sha256sum "$model" > "$out/inputs.sha256"
fi
sha256sum "$hardware/$basename.bit" "$hardware/$basename.hwh" >> "$out/inputs.sha256"
dtc -@ -I dts -O dtb -o "$out/driver.dtbo" "$overlay_dts"
rmdir "$prior"
with_pynq "$here/overlay.py" "$hardware/$basename.bit" --clock 250 --layout "$layout"
mkdir "$test_slot"
cat "$out/driver.dtbo" > "$test_slot/dtbo"
test "$(cat "$test_slot/status")" = applied
driver_args=(profile_dma=1 stage_mib="${STAGE_MIB:-832}")
if [[ -n "${PAGE_STAGE_MIB:-}" ]]; then
    driver_args+=(page_stage_mib="$PAGE_STAGE_MIB")
fi
insmod "$module" "${driver_args[@]}"

if [[ "$threads" = 4 ]]; then
    for i in 1 2 3; do printf '1\n' > "$cpu/cpu$i/online"; done
    test "$(cat "$cpu/online")" = '0-3'
else
    [[ "$threads" = 1 ]]
    for i in 1 2 3; do printf '0\n' > "$cpu/cpu$i/online"; done
    test "$(cat "$cpu/online")" = '0'
fi
printf '299999\n' > "$clock/scaling_setspeed"
cat "$cpu/online" "$clock/scaling_setspeed" "$clock/scaling_cur_freq" > "$out/benchmark-cpu"
python3 "$here/probe_dma.py" > "$out/dma-probe.json"
if [[ "$dma_only" = 1 ]]; then
    exit 0
fi
export GGML_ULTRA96_Q4K=1 GGML_ULTRA96_Q4K_PROFILE=1 GEMV_Q2K_DISABLE=1
export LLAMA_ULTRA96_SSM_DIRECT=1 KEEP_SERVER_LOG=1
extra=${SERVER_EXTRA:-}
timeout --signal=INT --kill-after=45s 3600s \
    python3 "$out/course-benchmark/benchmark.py" \
    --llama-server "$binary" --model "$model" \
    --threads "$threads" --team group-15-granite --split public --seed 42 \
    --n-hellaswag "$hellaswag" --n-arc "$arc" --n-ifeval "$ifeval" \
    --server-args="-c 1024 -np 1 -ub 32 $extra" \
    --item-timeout "$item_timeout" --out "$out/public.json" --report
python3 -c 'import json,sys; q=json.load(open(sys.argv[1]))["quality"]; sys.exit(q["items"] != int(sys.argv[2]) or q["errors"] != 0)' "$out/public.json" "$((hellaswag + arc + ifeval))"
