# qwen_fast - Qwen2.5-0.5B Q8_0 whole-token accelerator, speed edition (Ultra96-V2)

Successor of `../qwen_accel` (which is verified on the board: validate ok, 3.28 GB/s, ~6 tok/s at 150 MHz).
Same architecture, same mailbox and weight format, same llama.cpp hook; everything below is about speed.
**Nothing in this folder has been synthesized or run yet.** Keep `qwen_accel` as the known-good fallback.

## What changed compared with qwen_accel

| | qwen_accel (working) | qwen_fast |
| --- | --- | --- |
| weight engines | 2 (HP0, HP1) | **4** (HP0..HP3), one AXI master each |
| AXI read burst | 64 beats | **256 beats** (4 KiB, the AXI maximum, streams are 4 KiB aligned) |
| clock | 150 MHz | **target 250 MHz** (IOPLL 1500 / 6), fallback ladder below |
| attention | 4 lanes, 1024 positions | **8 lanes, 2048 positions** |
| K/V row writes | on the engine-0 master | K on gmem2, V on gmem3 (overlap) |
| fp16 scale conversion | inside the MAC stage | moved to the block assembler (shorter critical path), scale beat uses a shift register instead of a barrel shifter |
| IP pointer registers | mem0, mem1, io, ctl | mem0..mem3, io, ctl (0x10 .. 0x60) |
| mailbox | DDR default, OCM optional | same: **DDR default**, OCM fully supported (see OCM section) |

Peak weight bandwidth: 4 engines x 16 B x 250 MHz = 16 GB/s of port capacity. The LPDDR4 interface (about 8.5 GB/s peak,
less in practice) becomes the limit, so expect somewhere around 5-6 GB/s sustained, i.e. roughly 9-11 tok/s, if timing
closes. That estimate is a guess; `qwen_test --bw` gives the real number.

## Files

| File | Purpose |
| --- | --- |
| `qwen_accel.cpp/.h`, `tb_qwen_accel.cpp`, `run_hls.tcl` | HLS kernel, testbench, flow script |
| `qwen_layout.h` / `qwen_pack.h` / `qwen_ref.h` | shared constants, weight repack, float reference |
| `qwen_drv.c`, `qwen_abi.h`, `qwen_regs.h` | polling driver (`/dev/fpga_qwen`) |
| `qwen_hal.h`, `qwen_test.c`, `Makefile` | user-space HAL, board test, build (`make submit` -> `fpga_drv.ko`) |
| `ggml_qwen_fpga.h`, `apply_llama_patch.py` (+ `.tmpl.py`, `build_patch.py`) | llama.cpp hook and the single patch script |
| `qwen_overlay.dts`, `qwen_overlay_ocm.dts` | device-tree overlays: default / with the OCM window |
| `tools/ocm_scan.py`, `tools/hwh_ranges.py` | read-only OCM scan, hwh address-range check |
| `vivado/apply_settings.tcl` | PL clock, HP ports, strategies |

## 1. HLS

```sh
vitis_hls -f run_hls.tcl                         # csim + csynth + export, 4 ns, 15% uncertainty
STEPS="csynth export" vitis_hls -f run_hls.tcl   # skip csim
CLOCK_NS=5 vitis_hls -f run_hls.tcl              # relaxed target
```

Then read the per-module clock estimates (this is how to find what limits the frequency):

```sh
grep -H "ap_clk" qwen_proj/solution1/syn/report/*_csynth.rpt | sort -t'|' -k4 -n | tail -15
```

Anything above about 3.4 ns (4 ns minus uncertainty) is a candidate critical path. Send me that list and the totals
(LUT/DSP/BRAM) and I will tune the kernel again before any Vivado run; an HLS-only iteration takes about 10 minutes.

Expected area (guess from the 2-engine build, which synthesized at about 36k LUT in Vivado): 45-55k LUT, 50-70% BRAM,
about 40% DSP. If it does not fit, the first things to cut are `QW_MAXCTX` (score buffer) and `QW_NENG` back to 2 in
`qwen_layout.h` + the engine array in `qwen_accel.cpp`.

## 2. Vivado (2022.2) - step by step

**Zynq PS (double click the block, or `source vivado/apply_settings.tcl`)**
1. Block automation with the Ultra96-V2 preset if not done.
2. PS-PL Configuration > PS-PL Interfaces: Master: tick **AXI HPM0 FPD**. Slave, AXI HP: tick **HP0, HP1, HP2, HP3 FPD**, all 128 bit.
3. Clock Configuration > Output Clocks > Low Power Domain: **PL0 = IOPLL, divisor0 = 6, divisor1 = 1** (250 MHz).
   Fallback ladder if timing fails: 7 (214 MHz), 8 (187.5 MHz), 10 (150 MHz).

**Wiring** (IP: `qwen_accel`, add `qwen_proj/solution1/impl/export.zip` extracted as IP repository)

| IP port | connect to |
| --- | --- |
| `s_axi_CTRL` | `M_AXI_HPM0_FPD` through the AXI interconnect, **0xA000_0000, 64K** |
| `m_axi_gmem0` and `m_axi_gmem4` | one SmartConnect (2 slaves, 1 master) -> `S_AXI_HP0_FPD` |
| `m_axi_gmem1` | SmartConnect (1 x 1) -> `S_AXI_HP1_FPD` |
| `m_axi_gmem2` | SmartConnect (1 x 1) -> `S_AXI_HP2_FPD` |
| `m_axi_gmem3` | SmartConnect (1 x 1) -> `S_AXI_HP3_FPD` (also carries the logits writes) |
| `ap_clk` | `pl_clk0`; the same clock on every SmartConnect and every `*_aclk` of the Zynq |
| `ap_rst_n` | `peripheral_aresetn` of a Processor System Reset block clocked by `pl_clk0` |
| `interrupt` | leave open |

Address Editor: right click > Assign All. `s_axi_CTRL` must be at 0xA000_0000 (64K). Every `Data_m_axi_gmemN` gets
**`DDR_LOW`** (0x0 - 0x7FFF_FFFF). `DDR_HIGH` can stay excluded. (For OCM see below.)

Tips for the 250 MHz run: use the strategies set by `apply_settings.tcl` (`Flow_PerfOptimized_high`,
`Performance_ExplorePostRoutePhysOpt`); check **WNS >= 0** after implementation. If WNS is negative by less than
about 0.3 ns, rerun implementation with strategy `Performance_NetDelay_high` or `Performance_Explore` first; if it
is worse, step down the clock ladder. Keep every bitstream that works (`.bit`, `.hwh`, `.dtbo` with the same stem).

## 3. Board

```sh
make                    # qwen_drv.ko + qwen_test (needs xqwen_accel_hw.h exported from THIS project)
make submit             # also copies qwen_drv.ko -> fpga_drv.ko
# load bitstream + overlay (your loader), reboot first if CMA is fragmented, then:
sudo insmod qwen_drv.ko
dmesg | tail            # expect: arena 700 MiB, mailbox DDR, polling ... ready
sudo ./qwen_test
sudo ./qwen_test --skip-layers --bw
python3 -c "from pynq import Clocks; print(Clocks.fclk0_mhz)"   # should match the bitstream clock
```

Lessons from the first board bring-up (all handled in the code, kept here for diagnosis):
- CMA must be 1 GiB (`cma=1024M` in the U-Boot boot script, same as the grader). `grep -i cma /proc/meminfo` before `insmod`.
  A long-running board gets fragmented: reboot, load the overlay, `insmod` first.
- The CPU weight repack must be off (the patch does that automatically when `/dev/fpga_qwen` exists).
- `make` warns if `xqwen_accel_hw.h` is missing; an old one from `qwen_accel` is rejected with a compile error on purpose.

## 4. llama.cpp (same as before)

```sh
python3 apply_llama_patch.py /path/to/llama.cpp --check
python3 apply_llama_patch.py /path/to/llama.cpp          # idempotent; re-run after any header change
# rebuild, then
QWEN_TRACE=1 QWEN_VALIDATE=1 ./llama-cli -m qwen2.5-0.5b-instruct-q8_0.gguf -c 2048 -t 1 --temp 0 -n 16 -p "The capital of France is"
./llama-cli -m ... -c 2048 -t 1 --temp 0 -n 128 -p "Write a short story about a robot."
```

The hook now accepts up to **2048 positions** (`QW_MAXCTX`). Larger contexts or several sequences fall back to the CPU.
With 2048 positions the KV cache needs 24 MiB of the 96 MiB KV area.

## 5. OCM mailbox (optional, default OFF)

Default behaviour is `use_ocm=0`: the mailbox is a coherent DDR buffer. Reasons to leave it: OCM on the stock image is
mostly firmware, the mailbox is only a few KiB per launch, and the speed difference is negligible.
If you want it anyway:

1. **Find a free range.** `sudo python3 tools/ocm_scan.py` dumps all 64 pages. On the tested board `0xFFFDD000-0xFFFE8FFF`
   (48 KiB) was untouched `0xdeadbeef` fill, between firmware data below and BL31 (from `0xFFFEA000`) above; the mailbox
   defaults to `0xFFFE0000` (20 KiB). Re-check on YOUR board after normal activity: `sudo python3 tools/ocm_scan.py --check-mailbox`
   must say "all scanned pages are untouched fill".
2. **Vivado: give `m_axi_gmem4` access to OCM.** In the Address Editor expand `qwen_accel_0 > Data_m_axi_gmem4`, add/assign
   the **`LPS_OCM`** segment (0xFFFC0000, 256K), make sure it is not excluded, and that gmem4's SmartConnect leads to an HP
   port (HP0 in the table above). Rebuild the bitstream.
3. **Verify the bitstream before loading anything:** `python3 tools/hwh_ranges.py yourdesign.hwh` must print
   `m_axi_gmem4 (mailbox) can reach OCM: YES`. If it says NO, do not use OCM: the IP would hang on its first launch.
4. **Device tree (optional but recommended):** compile `qwen_overlay_ocm.dts` instead of `qwen_overlay.dts`; it adds a second
   `reg` window so the driver claims the range (`/proc/iomem` shows it, the probe fails cleanly if it is taken).
   Without it you can pass `ocm_base=` to the driver and nothing is claimed.
5. **Load and test with a short timeout:**
   ```sh
   sudo rmmod qwen_drv
   sudo insmod qwen_drv.ko use_ocm=1            # add ocm_base=0x... if you chose another address
   dmesg | tail                                 # "OCM window ... claimed" or "mailbox OCM @0x..."
   QWEN_TIMEOUT_S=5 sudo ./qwen_test --skip-layers
   ```
   Stage 1 only proves the CPU side. **Stage 2 (empty launch) proves the PL can reach OCM.** A timeout there means the IP
   cannot reach it: reboot and go back to the default.
6. Afterwards re-run `tools/ocm_scan.py`; only the 5 mailbox pages should have changed.

## 6. What to send back after each step

- HLS: the `ap_clk` list from section 1, the totals (LUT/DSP/BRAM/FF).
- Vivado: utilization, WNS, the clock you used.
- Board: `dmesg | tail`, the whole `qwen_test --bw` output, `QWEN_VALIDATE=1` line `validate: ok=N bad=0`, then the llama-cli t/s.
