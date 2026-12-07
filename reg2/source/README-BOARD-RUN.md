# Run Granite 4.1 on Ultra96 from /home/trash/soc/reg

Use a root Bash shell on the board. These steps assume the two ARM64 binaries, the three Ultra96_Design_wrapper files, and source/ are in the current package. The other input you need is the tested model. The first test compares the original DMA registration path with the optional output-head pin retry. The last test reproduces the public benchmark.

## 1. Check the package and locate the model

Run the blocks in order in the same shell. Check the output of each block before proceeding.

```bash
cd /home/trash/soc/reg
pwd
uname -m -r
chmod +x ./llama-cli ./llama-server
file ./llama-cli ./llama-server
model=/home/granite-round10/granite41-probe/classroom-replay/granite41-calibrated-88.1.gguf
test -r "$model" || find /home -type f \( -name '*calibrated*.gguf' -o -name 'q3-q4*.gguf' \)
```

The model path above comes from the recorded replay hashes. If your board stores it elsewhere, set `model` to that file. Verify all three lines report OK. The digest identifies the model even if someone renamed it.

```bash
printf '%s  %s\n' a906456064cc4eb077b7300bdcfaec4f6b4a803e4040b734ff31b1ace4eff50e "$model" | sha256sum -c -
sha256sum -c <<'HASHES'
38bd5e9d5c37e6ff6a1a739b91a23b27a7aa8f88802c4c9b9e9c42e19fbd918a  Ultra96_Design_wrapper.bit
c2fca5d732ae00d38b1f637ec6052875cbe663e9ff55fb166775c40838561cc1  Ultra96_Design_wrapper.hwh
HASHES
```

## 2. Build the kernel module

```bash
drv="$PWD/source/runtime/driver"
kdir="/lib/modules/$(uname -r)/build"
ls -l "$kdir/Makefile"
make -C "$drv" KDIR="$kdir" -j2
ko="$drv/gemv_q4k_drv.ko"
modinfo -F vermagic "$ko"
uname -r
```

The Makefile links the GEMV and attention drivers into one `gemv_q4k_drv.ko`. The first field of vermagic should match the running kernel release. If the build directory is missing, use a prepared Xilinx kernel build tree matching this board's release, configuration and symbol versions, and set `kdir` accordingly. Alternatively, the measured board run recorded an already-built module at the path below. If you use it, verify the hash and vermagic before loading it.

```bash
# Alternative to building, only if this file exists on your board
ko=/home/granite-round10/granite41-probe/heap-driver/gemv_q4k_drv.ko
printf '%s  %s\n' 45b69d398915ecacbd9e8ca749ab0ece08333c41b64ba0f7fc677cfcad6a523f "$ko" | sha256sum -c -
modinfo -F vermagic "$ko"
```

## 3. Select the device tree overlay

Use the supplied DTBO. Keep the .bit and .hwh together with the existing matching basename so PYNQ can discover the hardware metadata.

```bash
dtbo="$PWD/Ultra96_Design_wrapper.dtbo"
printf '%s  %s\n' 76f5ef7c9dd4216ffd498275336ec46bcd68a855e6056e84865758cc563dc602 "$dtbo" | sha256sum -c -
```

If you are missing the DTBO, compile the packaged source instead. This produces a separate file so the supplied one is preserved.

```bash
# Only for regenerating the DTBO
dtbo="$PWD/granite41-local.dtbo"
dtc -@ -I dts -O dtb -o "$dtbo" source/runtime/driver/q4k-overlay.dts
```

## 4. Load the FPGA design and bind the driver

Inspect the board first. The replay uses both DMA heaps. A running server must release the driver before changing the overlay.

```bash
overlays=/sys/kernel/config/device-tree/overlays
mountpoint -q /sys/kernel/config || mount -t configfs none /sys/kernel/config
ls -ld "$overlays"
ls -l /dev/dma_heap/{reserved,system}
ls -1 "$overlays"
lsmod | grep -E 'gemv|gqa' || true
pgrep -af 'llama-server|llama-cli|benchmark[.]py' || true
```

If the exact replay design and driver are already loaded and working, reuse them and go to step 5. For a different active overlay, use the board owner's unload/restore procedure first. Removing its configfs directory alone does not restore its FPGA image. The following fresh-load block expects an idle board with no active overlays or conflicting FPGA driver. It downloads the bitstream, checks PL0 near 250 MHz, applies the DTBO, then loads the module.

```bash
slot="$overlays/granite41-reg"
(
    set -e
    test -d "$overlays"
    test -z "$(ls -A "$overlays")"
    test -r "$dtbo" && test -r "$ko" || exit 1
    test ! -d /sys/module/gemv_q4k_drv
    (
        set +eu
        if [[ -r /etc/environment ]]; then set -a; source /etc/environment; set +a; fi
        for f in /etc/profile.d/*.sh; do [[ ! -r "$f" ]] || source "$f"; done
        /usr/local/share/pynq-venv/bin/python3 source/runtime/overlay.py \
            Ultra96_Design_wrapper.bit --clock 250 --layout sg
    )
    mkdir "$slot"
    cat "$dtbo" > "$slot/dtbo"
    test "$(cat "$slot/status")" = applied
    insmod "$ko" profile_dma=1 stage_mib=896 page_stage_mib=832 reserve_mib=64
    ls -l /dev/gemv_q4k
)
```

Continue only if the driver bound and /dev/gemv_q4k exists. For a load or probe error run `dmesg | tail -80`. The attention IP is present, but the measured run uses CPU attention for this model.

## 5. Set replay clocks and run the short test

Save the board state in a directory printed below. Use one online A53 at approximately 300 MHz. Run on an idle board with enough free memory for the 1.6 GB GGUF and weight mappings.

```bash
cpu=/sys/devices/system/cpu
clock="$cpu/cpu0/cpufreq"
# Keep all six literal X characters. Run this line before the next block.
state=$(mktemp -d "$PWD/replay-state.XXXXXX") && printf '%s\n' "$state"
```

If mktemp fails, stop here. The next block checks the directory and saves the original CPU settings before writing any new settings.

```bash
(
set -e
test -n "${state:-}" && test -d "$state" || exit 1
cat "$clock/scaling_governor" > "$state/governor"
cat "$clock/scaling_cur_freq" > "$state/khz"
if [[ $(cat "$state/governor") == userspace ]]; then cat "$clock/scaling_setspeed" > "$state/khz"; fi
for i in 1 2 3; do cat "$cpu/cpu$i/online" > "$state/core$i"; done
echo userspace > "$clock/scaling_governor"
echo 299999 > "$clock/scaling_setspeed"
for i in 1 2 3; do echo 0 > "$cpu/cpu$i/online"; done
cat "$cpu/online" "$clock/scaling_cur_freq"
free -m
)
```

Expect CPU 0 online and 299999 kHz. Run the 16-token comparison. Both binaries and scripts can be used directly from the package.

```bash
# Run from /home/trash/soc/reg. This only creates a log directory.
out=$(mktemp -d "$PWD/head-pin.XXXXXX") &&
    bash source/runtime/compare_head_pin.sh ./llama-cli "$model" "$out/head-pin-ab"
out="${out:+$out/head-pin-ab}"
grep -hE 'u96_pin_q4|u96_residency|u96_dmabuf|registration of|^q4k:' "$out"/run-*.log
```

Run 0 uses baseline registration. Run 1 enables the retry. For the 144506880-byte head, a run-1 line with pin_errno=0 and a nonzero handle means the driver registered the pages. Compare CPU and FPGA matvec counts, submit failures, generated text and decode speed. If both runs already import the head, the retry is never needed. If compare_head_pin.sh is missing, copy it from the updated SoC-Run/source/runtime directory. The pin experiment also requires binaries rebuilt with the HAL change.

## 6. Reproduce the 50-item score (optional)

The CLI smoke test exercises the hardware. The 89.3/100 and 0.56 decode tok/s figures came from the course server harness, installed separately at /home/lab1/llama-bench. The reference run took about 52 minutes. Stop any manually launched llama-server before starting. The harness launches its own server.

```bash
export GGML_ULTRA96_DMA_HEAPS=1 GGML_ULTRA96_Q4K=1 GGML_ULTRA96_Q4K_TILE_MIB=8
export GGML_ULTRA96_GQA64_CPU=1 GGML_ULTRA96_GQA_FPGA=0 LLAMA_ULTRA96_DIRECT_KV=0
export GGML_ULTRA96_Q4K_PROFILE=1 GGML_ULTRA96_DECODE_PROFILE=1 GGML_ULTRA96_RESIDENCY_AUDIT=1
unset GGML_ULTRA96_PIN_Q4_FALLBACK GGML_ULTRA96_Q4K_COMPARE GGML_ULTRA96_FUSE_SWIGLU
export KEEP_SERVER_LOG=1
public=$(mktemp -d "$PWD/public50.XXXXXX")
cp -a /home/lab1/llama-bench "$public/course-benchmark"
python3 source/runtime/instrument_benchmark.py "$public/course-benchmark"
timeout --signal=INT --kill-after=45s 3600s python3 -u "$public/course-benchmark/benchmark.py" \
    --llama-server "$PWD/llama-server" --model "$model" --threads 1 --team group-15-granite \
    --split public --seed 42 --n-hellaswag 20 --n-arc 20 --n-ifeval 10 --item-timeout 160 \
    --out "$public/public.json" --report
```

Read quality.score_100, quality.errors, and performance.decode_tok_s in public.json. To benchmark the pin change, repeat with a fresh output directory and set GGML_ULTRA96_PIN_Q4_FALLBACK=1 after the unset command.

## 7. Restore the board

Wait for the CLI or benchmark server to exit. Run the next block **only if you loaded this module and created this slot in step 4**. If the module is busy, identify and stop its client before retrying. Removing the DTBO unregisters the devices. If the board needs a previous FPGA design, reload it using its normal board procedure.

```bash
rmmod gemv_q4k_drv && rmdir "$slot"
```

Restore the CPU state saved in step 5. If mktemp failed and the clocks were already changed, use the board owner's original settings. A snapshot taken after the change only records the replay settings.

```bash
for i in 1 2 3; do cat "$state/core$i" > "$cpu/cpu$i/online"; done
if [[ $(cat "$state/governor") == userspace ]]; then cat "$state/khz" > "$clock/scaling_setspeed"; fi
cat "$state/governor" > "$clock/scaling_governor"
cat "$cpu/online" "$clock/scaling_governor"
```
