#!/usr/bin/env bash
set -euo pipefail
export PATH=/sbin:/usr/sbin:$PATH
here=$(cd "$(dirname "$0")" && pwd)
model=$1
mhz=$2
layout=${3:-sg}
if [[ "$layout" == contiguous ]]; then
    dtbo=q4k-contiguous.dtbo
elif [[ "$layout" == sg ]]; then
    dtbo=q4k-overlay.dtbo
else
    exit 2
fi
cpu=/sys/devices/system/cpu
clock="$cpu/cpu0/cpufreq"
overlays=/sys/kernel/config/device-tree/overlays
prior="$overlays/tiled_gemv"
ours="$overlays/gemv-q4k-probe"
pynq=/usr/local/share/pynq-venv/bin/python3
stock=/opt/llama-fpga-accelerator

test "$(id -u)" = 0
test -r "$model" && test -x "$here/llama-server-granite"
test -c /dev/tiled_gemv && test "$(cat "$prior/status")" = applied
test "$(cat /sys/module/tiled_gemv_drv/refcnt)" = 0
test ! -d "$ours"
test -z "$(pgrep -af '^/[^ ]*/llama-(server|cli)([- ]|$)' || :)"
test "$(cat "$clock/scaling_governor")" = userspace
arena=$(cat /sys/module/tiled_gemv_drv/parameters/arena_mb)
engines=$(cat /sys/module/tiled_gemv_drv/parameters/engines)
frequency=$(cat "$clock/scaling_setspeed")
declare -A online
for f in "$cpu"/cpu[1-9]*/online; do online["$f"]=$(cat "$f"); done
cat "$prior/dtbo" > "$here/prior.dtbo"
test -s "$here/prior.dtbo"

with_pynq() (
    set +eu
    if test -r /etc/environment; then set -a; source /etc/environment; set +a; fi
    for f in /etc/profile.d/*.sh; do test ! -r "$f" || source "$f"; done
    "$pynq" "$@"
)

restore() {
    rc=$?
    trap - EXIT
    set +e
    printf '%s\n' "$frequency" > "$clock/scaling_setspeed" || rc=1
    for f in "${!online[@]}"; do printf '%s\n' "${online[$f]}" > "$f" || rc=1; done
    if test -d /sys/module/gemv_q4k_drv && ! rmmod gemv_q4k_drv; then
        echo "Q4_K driver still owns DMA mappings. Leaving its overlay in place." >&2
        printf '1\n' > "$here/runtime.exit"
        exit 1
    fi
    if test -d "$ours"; then rmdir "$ours" || rc=1; fi
    if ! test -c /dev/tiled_gemv; then
        with_pynq "$stock/hal/tiled-gemv/load.py" --arena-mb "$arena" --engines "$engines" || rc=1
    fi
    test -c /dev/tiled_gemv && cat "$prior/dtbo" | cmp -s - "$here/prior.dtbo" || rc=1
    printf '%s\n' "$rc" > "$here/runtime.exit"
    exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

rmmod tiled_gemv_drv
rmdir "$prior"
with_pynq "$here/overlay.py" "$here/Ultra96_Design_wrapper.bit" --clock "$mhz" --layout "$layout"
mkdir "$ours"
cat "$here/driver/$dtbo" > "$ours/dtbo"
test "$(cat "$ours/status")" = applied
for f in "${!online[@]}"; do printf '0\n' > "$f"; done
printf '299999\n' > "$clock/scaling_setspeed"
test "$(cat "$cpu/online")" = 0 && test "$(cat "$clock/scaling_cur_freq")" = 299999

if [[ "$layout" == sg && "${TEST_PINNED:-0}" == 1 ]]; then
    insmod "$here/driver/gemv_q4k_drv.ko" profile_dma=1 stage_mib=0
    test -c /dev/gemv_q4k
    if ! python3 "$here/probe_dma.py" > "$here/dma-pinned.json" 2> "$here/dma-pinned.log"; then
        echo "Pinned-page probe failed. See dma-pinned.log." >&2
    fi
    rmmod gemv_q4k_drv
fi
insmod "$here/driver/gemv_q4k_drv.ko" profile_dma=1
test -c /dev/gemv_q4k
python3 "$here/probe_dma.py" > "$here/dma-staged.json"
if [[ "${TEST_DMA_ONLY:-0}" != 1 ]]; then
    python3 "$here/profile_granite.py" "$here/llama-server-granite" "$model" "$here/benchmark" \
        --mode fpga --n-predict 16 --repeat 3 --ubatch 32 --timeout 180
fi
