# BUILD GUIDE - from the sources to the final product (GEMV + attention)

Everything below is for the folder `high_acc_v2` (a copy of her `high_acc` plus my changes). Nothing here has been run on Vitis, Vivado
or the board by me; the steps and scripts are written against her scripts (which did run) and need a first real run. When a step fails, the
message tells you which step it was: send it to me.

## 0. What you end up with

| product | made by | needed where |
|---|---|---|
| `Ultra96_Design_wrapper.bit` + `Ultra96_Design_wrapper.hwh` | Step A (LRC machine, Vitis + Vivado) | board / grader |
| `gemv_q4k_drv.ko` (ONE module, both drivers) | Step B (board, kernel tree) | board / grader |
| `q4k-attn-overlay.dtbo` (ONE overlay, both IPs) | Step B (board, `dtc`) | board / grader |
| `llama-server` / `llama-cli` with both hooks | Step C (LRC machine, your normal llama.cpp build) | board / grader |
| the model `granite-h-1b-pure-q4k.gguf` | download (her README has the URL and SHA-256) | board / grader |

## 1. File map (what is where, and which of it is new)

```
high_acc_v2/
├── README.md                     her original README (unchanged)
├── V2_NOTES.md                   my notes on the zero-ioctl GEMV driver/HAL v2
├── hls/                          GEMV IP sources: HER files, unchanged
│   ├── gemv_q4k_pair.cpp/.h        the GEMV kernel (top function gemv_q4k_sg_pair)  <- HLS input #1
│   ├── gemv_q4k_pair_tb.cpp        its C testbench
│   ├── xgemv_q4k_sg_pair_hw.h      the register map the driver was written for (used by build_all.sh as a check)
│   ├── run_q4k_sg_hls.tcl          her HLS script (kept; I use build/run_gemv_hls.tcl instead)
│   └── build_overlay.tcl, Ultra96_Design_bd.tcl   her Vivado script / exported block design (kept for reference)
├── runtime/                      GEMV driver, HAL and llama.cpp patches (v2 = mine, rest hers)
│   ├── driver/fpga_drv.c           GEMV kernel driver (v2; has a WITH_ATTN switch for the combined module)
│   ├── driver/gemv_q4k_uapi.h, Makefile, q4k-overlay.dts   (GEMV-only overlay; NOT used for the final product)
│   ├── hal/gemv_q4k_hal.c/.h       user-space GEMV HAL (v2)
│   ├── apply_v2.py                 llama.cpp patch #1: GEMV hook + v2 HAL + op profiler
│   ├── run_granite.sh, overlay.py, probe_dma.py, ...   her board scripts, unchanged
│   └── tools/                      host tests (test_v2.sh ...)
└── attn/                         THE ATTENTION OFFLOAD (all new)
    ├── BUILD_GUIDE.md              this file
    ├── ATTN_NOTES.md               design notes, what is verified, what can go wrong
    ├── hls/                        attention IP sources                                  <- HLS input #2
    │   ├── attn_q.cpp/.h             the kernel (top function attn_q)
    │   ├── attn_q_tb.cpp             C testbench
    │   └── run_attn_hls.tcl          Vitis HLS script for the attention IP
    ├── build/                      THE BUILD SCRIPTS FOR STEP A
    │   ├── build_all.sh              ONE command: HLS (GEMV) + HLS (attention) + Vivado
    │   ├── run_gemv_hls.tcl          Vitis HLS script for the GEMV IP
    │   └── build_vivado.tcl          Vivado: block design with BOTH IPs, implementation, bitstream
    ├── driver/                     STEP B (on the board)
    │   ├── attn_drv.c, attn_uapi.h   attention driver
    │   ├── build_combined.sh         builds the ONE module (GEMV + attention)
    │   ├── q4k-attn-overlay.dts      the ONE device-tree overlay (both IPs)
    │   └── Makefile, attn-overlay.dts   standalone attention module/overlay (experiments only)
    ├── hal/                        attn_hal.c/.h, attn_hook.h (copied into llama.cpp by apply_attn.py)
    ├── apply_attn.py               llama.cpp patch #2: attention hook + KV cache placement
    └── tools/                      host tests (test_attn.sh ...)
```

## 2. What exactly is run through HLS (nothing was built before: you build both IPs)

| IP | source (top function) | script | output you need | block-design name |
|---|---|---|---|---|
| GEMV | `hls/gemv_q4k_pair.cpp` (`gemv_q4k_sg_pair`), with `-DQ4K_PREFETCH_PAGE_ADDRESSES` | `attn/build/run_gemv_hls.tcl` | `q4k_sg_pair/solution1/impl/ip` | `hls_ip_0`, registers at `0xA0000000` |
| Attention | `attn/hls/attn_q.cpp` (`attn_q`) | `attn/hls/run_attn_hls.tcl` | `attn_q_proj/solution1/impl/ip` | `attn_ip_0`, registers at `0xA0010000` |

Both target part `xczu3eg-sbva484-1-i` (Ultra96-V2). The GEMV IP is the one her submitted design used (prefetch on, 5 ns HLS target, 4 ns after
implementation). You do not run these by hand: `build_all.sh` does, in a scratch directory.

## 3. Step A - bitstream (on the LRC machine) - ONE command

Prerequisites: the `ex.sh` environment (`module load xilinx/2022` works, Vivado can reach the board store like in `ex.sh`), about 15 GB of scratch.

```
cd <wherever>/high_acc_v2/attn/build
./build_all.sh
```
It runs, in order (each prints a `===` header):
1. `vitis_hls -f run_gemv_hls.tcl`  : C simulation (`csim`) of her testbench, synthesis (`csynth`), IP export. Cosim is skipped (very slow); to add it:
   `STEPS="csim csynth cosim export" vitis_hls -f run_gemv_hls.tcl` by hand.
2. `vitis_hls -f ../hls/run_attn_hls.tcl`  : same for the attention IP (C simulation must print `TEST PASSED`).
3. `vivado -mode batch -source build_vivado.tcl` : creates the Ultra96-V2 project, the block design (PS + GEMV IP on HP0/HP1/HP3 via her
   SmartConnects + attention IP **directly on HP2** + AXI-Lite interconnect), implements at 250 MHz, checks setup/hold timing (it **errors out if timing fails**), writes the bitstream.

Defaults: `WORK_DIR=/misc/scratch/$USER/high_acc_v2_build`, `OUT_DIR=/misc/scratch/$USER/high_acc_v2_out`. Options: `WITHOUT_ATTN=1` (GEMV only, to
reproduce her design with this flow), `SKIP_GEMV_HLS=1` / `SKIP_ATTN_HLS=1` (reuse an IP from an earlier run), `ATT_QH=1` (smaller attention IP), `CLK_MHZ=...`.
Expect it to take a while (my guess: 1 to 2 hours in total, mostly Vivado).

**Result in `OUT_DIR`:** `Ultra96_Design_wrapper.bit`, `Ultra96_Design_wrapper.hwh` (the two files for the board), `.xsa`, `Ultra96_Design_bd.tcl` (exported
block design), `timing_summary.rpt`, `utilization.rpt`, `*_csynth.rpt`, the generated register headers.

**What to look at before going on:**
* `grep -i "WARNING: the generated GEMV register map" ` in the log must find nothing (the driver hard-codes the GEMV register offsets).
* `xattn_q_hw.h` in `OUT_DIR`: the offsets must be `k 0x10, v 0x20, q 0x30, out 0x40, n_pos 0x50, scale_bits 0x60, status 0x70` (they are pinned in `attn_q.cpp`).
* `utilization.rpt`: DSPs, LUTs and BRAM totals must fit; `attn_csynth.rpt`: the loops of `score_stage` / `value_stage` should be II=1.
* If Vivado stops with *"Routed design failed the setup check"*: rebuild with a lower clock using a divider your PS PLL supports, e.g.
  `SKIP_GEMV_HLS=1 SKIP_ATTN_HLS=1 CLK_MHZ=214.285 ./build_all.sh` (her script finds the divider itself and errors if none exists), or `ATT_QH=1`.
* If Vivado stops with a board-part message (*"No Ultra96-V2 board preset matching ..."*): set `U96_BOARD_REPO` to a board-files folder, as in her script's error text.

## 4. Step B - driver and overlay (on the board)

Copy `high_acc_v2/` to the board (it needs `gcc`, `dtc`, the kernel build tree, as for her `make`).
```
cd high_acc_v2/attn/driver
./build_combined.sh                                           # -> combined/gemv_q4k_drv.ko  (ONE module, both drivers)
dtc -@ -I dts -O dtb -o q4k-attn-overlay.dtbo q4k-attn-overlay.dts      # ONE overlay, both IPs
```
Put the products where her run scripts look for them, **under her names** (this is the whole point of the combined files: no script change):
```
cp combined/gemv_q4k_drv.ko        <her board folder>/driver/gemv_q4k_drv.ko
cp q4k-attn-overlay.dtbo           <her board folder>/driver/q4k-overlay.dtbo
cp <OUT_DIR>/Ultra96_Design_wrapper.bit  <OUT_DIR>/Ultra96_Design_wrapper.hwh   <her board folder>/
```
Her `run_granite.sh` (`overlay.py` loads the bit, the dtbo goes in through configfs, `insmod` loads the module) then works unchanged.
After loading: `dmesg | grep -E "gemv_q4k|gemv_attn"` must show **both** devices, and `ls /dev/gemv_q4k /dev/gemv_attn` both exist.
If `/dev/gemv_attn` is missing: the dtbo does not contain the attention node, or the bitstream is the old one (nothing answers at `0xA0010000`).

## 5. Step C - llama.cpp (on the LRC machine, your usual aarch64 build)

```
python3 high_acc_v2/runtime/apply_v2.py   <llama.cpp>          # GEMV hook, v2 HAL, op profiler  (add --ssm only if you want it; this model has no SSM)
python3 high_acc_v2/attn/apply_attn.py    <llama.cpp>          # attention hook + KV cache placement
# then your normal cmake/build of llama-cli / llama-server (flags as in her README)
```
Both scripts are safe to run twice. Run order matters (apply_v2 first).

## 6. First test on the board

```
sudo env GGML_ULTRA96_Q4K=1 GGML_ULTRA96_Q4K_PROFILE=1 GGML_ATTN_FPGA_PROFILE=1 GGML_PROFILE_OPS=1 GEMV_Q2K_DISABLE=1 \
  ./llama-cli -m ./granite-h-1b-pure-q4k.gguf -f p.txt -n 32 -t 1 -tb 1 -c 1024 -np 1 -ub 32 --no-warmup --temp 0
```
(`p.txt` = the longer prompt from before.) Expected at start: `q4k: path=mmap ...`, `attn: attention IP ready, context up to 1024`,
`attn: KV cache placed in a ... MiB window`. At the end: the `attn_hal:` line (job count, microseconds per job) and the `ggml_profile` table where
`FLASH_ATTN_EXT` should be far below the 282 ms you measured. The answer text must still be sensible.
Switches: `GGML_ATTN_FPGA=0` (attention back on the CPU), `GGML_ULTRA96_Q4K_IOCTL=1` (old GEMV path), `GGML_ATTN_FPGA_PROFILE=1` also explains why a node stays on the CPU.

## 7. Submitting

The submission contents are the same kinds of files as her last successful one: `Ultra96_Design_wrapper.bit/.hwh`, the model, **one** kernel module
(`gemv_q4k_drv.ko`, now the combined one - name it as in her last submission) and **one** dtbo (`q4k-attn-overlay.dtbo`, named as she named hers),
plus the llama.cpp tree with both patches. Re-check her README's manifest section: only the kernel module and overlay file contents change.

## 8. If you want to run a tool by hand (what build_all.sh does)

```
mkdir -p $WORK && cd $WORK
vitis_hls -f <repo>/attn/build/run_gemv_hls.tcl                      # creates ./q4k_sg_pair
vitis_hls -f <repo>/attn/hls/run_attn_hls.tcl                        # creates ./attn_q_proj
export PT5_HW_OUT=$OUT U96_PART=xczu3eg-sbva484-1-i U96_PL_MHZ=250 U96_TOP=gemv_q4k_sg_pair \
       U96_IP_REPO=$WORK/q4k_sg_pair/solution1/impl/ip U96_ATTN_IP_REPO=$WORK/attn_q_proj/solution1/impl/ip
vivado -mode batch -source <repo>/attn/build/build_vivado.tcl        # creates ./gemv2k_pt5_vivado; unset U96_ATTN_IP_REPO for GEMV only
```
In the Vivado GUI you only need to open `gemv2k_pt5_vivado/gemv2k_pt5_vivado.xpr` to look; the whole block design is made by the Tcl, no clicking.

## 9. Quick troubleshooting

| symptom | meaning / action |
|---|---|
| HLS csim fails | send me the first error; the attention csim passes on my PC, the GEMV csim is her unchanged testbench |
| Vivado: attn_q IP not found | `U96_ATTN_IP_REPO` wrong or the attention HLS export did not finish |
| timing check fails | lower clock or `ATT_QH=1` (step A) |
| board: only `/dev/gemv_q4k`, no `/dev/gemv_attn` | old bitstream or old dtbo, or you loaded the GEMV-only overlay |
| llama says nothing about `attn:` | `GGML_ATTN_FPGA_PROFILE=1` not set, or patch #2 not applied before the build |
| `attn: KV window ... not available` | CMA exhausted: lower `stage_mib` of the GEMV module (see ATTN_NOTES.md) |
