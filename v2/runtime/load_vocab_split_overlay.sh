#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
die() { echo "$*" >&2; exit 1; }
[[ $EUID == 0 ]] || die "Use the root shell on the board."
base=Ultra96_Design_wrapper
ko=runtime/driver/gemv_q4k_drv.ko
py=/usr/local/share/pynq-venv/bin/python3
overlays=/sys/kernel/config/device-tree/overlays
for f in "$base".{bit,hwh,dtbo} runtime/overlay.py; do
    [[ -s "$f" ]] || die "Missing $PWD/$f"
done
[[ -x "$py" ]] || die "Missing PYNQ interpreter $py"
for dev in /dev/dma_heap/{reserved,system}; do
    [[ -c "$dev" ]] || die "Missing $dev"
done
make -C runtime/driver -j2
release=$(modinfo -F vermagic "$ko")
[[ ${release%% *} == "$(uname -r)" ]] || die "Module kernel mismatch: $release"

mountpoint -q /sys/kernel/config || mount -t configfs none /sys/kernel/config
[[ -d "$overlays" ]] || die "Missing $overlays"
if pgrep -a -x 'llama-cli|llama-cli-split|llama-server' || pgrep -af '[b]enchmark[.]py'; then
    die "Stop the listed inference process and rerun."
fi
for entry in "$overlays"/*; do
    [[ -d "$entry" ]] || continue
    case ${entry##*/} in
        granite41-reg|Ultra96_Design_wrapper) ;;
        *) die "Unrecognized active overlay $entry. Resolve it before reprogramming." ;;
    esac
done
for mod in gemv_q4k_drv gqa_decode_drv; do
    if [[ -d /sys/module/$mod ]]; then rmmod "$mod"; fi
done
# If two overlays are stacked, Linux may require removing the newer one first.
for pass in 1 2; do
    for entry in "$overlays/granite41-reg" "$overlays/$base"; do
        if [[ -d "$entry" ]]; then rmdir "$entry" || true; fi
    done
done
[[ ! -d "$overlays/granite41-reg" && ! -d "$overlays/$base" ]] || die "Project overlay still busy. Check dmesg | tail -40."

# Give PYNQ only the bitstream and HWH. Apply the DTBO exactly once below.
images=$(mktemp -d "$PWD/.overlay-images.XXXXXX")
trap 'rm -f "$images/$base.bit" "$images/$base.hwh"; rmdir "$images"' EXIT
ln "$base.bit" "$images/$base.bit"
ln "$base.hwh" "$images/$base.hwh"
(
    set +eu
    if [[ -r /etc/environment ]]; then set -a; source /etc/environment; set +a; fi
    for f in /etc/profile.d/*.sh; do [[ ! -r "$f" ]] || source "$f"; done
    "$py" runtime/overlay.py "$images/$base.bit" --clock 250 --layout sg
)
slot="$overlays/granite41-reg"
mkdir "$slot"
cat "$base.dtbo" > "$slot/dtbo"
[[ $(cat "$slot/status") == applied ]] || die "DTBO failed. Check dmesg | tail -40."
insmod "$ko" profile_dma=0 stage_mib=896 page_stage_mib=832 reserve_mib=64
for attempt in {1..10}; do [[ -c /dev/gemv_q4k ]] && break; sleep 0.2; done
[[ -c /dev/gemv_q4k ]] || die "Driver probe failed. Check dmesg | tail -40."
echo "Ready: granite41-reg applied, gemv_q4k_drv loaded, /dev/gemv_q4k present."
