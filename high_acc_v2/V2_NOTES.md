# high_acc_v2 - zero system calls per job (driver + HAL), op profiler

`high_acc_v2` is a copy of `high_acc` with these changes. **The bitstream, `.hwh`, overlay and HLS sources are untouched**:
this is a software-only change, so it runs on her existing hardware.

## What changed

| | before | now |
|---|---|---|
| per job | 1 `GEMV_Q4K_SUBMIT` ioctl: copy activation in, 8 register writes, spin in the kernel, convert results row by row in the kernel, `copy_to_user` | **no system call**: the HAL writes the job registers through a mapping, sets `ap_start`, polls `ap_done` |
| activation | copied once per job (per 8 MB chunk) | copied **once per column pair**, straight into the DMA window |
| results | kernel loop converts the 64-bit pairs into two float planes, then `copy_to_user` | HAL reads the cached result window after `dc civac` and splits the pairs while copying into ggml's output |
| large matrices (lm_head: ~12 chunks) | each chunk: start, wait, convert, next | next chunk is **started before** the previous one is converted (two result buffers), weight registration of the next chunk also overlaps the running job |
| registers | all written every job | only the ones that changed (page table, output buffers, rows ...) |
| system calls left | one per job | `GEMV_Q4K_REGISTER` + `GEMV_Q4K_QUERY` once per weight range, the first time it is used |

Old behaviour is kept: the old `SUBMIT` ioctl still works in the new driver, and the HAL falls back to it if the driver is
the old one, or with `GGML_ULTRA96_Q4K_IOCTL=1` (A/B comparison on the same binary).

## Output products (all under `C:\SOC\soc\high_acc_v2\`)

| file | what |
|---|---|
| `runtime/driver/fpga_drv.c`, `gemv_q4k_uapi.h`, `Makefile` | the v2 kernel module (builds `gemv_q4k_drv.ko`, same name and device `/dev/gemv_q4k` as before) |
| `runtime/hal/gemv_q4k_hal.c`, `.h` | the v2 user-space HAL (same two functions as before: `gemv_q4k_run`, `gemv_q4k_supports_columns`) |
| `runtime/apply_v2.py` | **one command** that applies everything to a llama.cpp tree (her hook patches, v2 HAL, optional SSM experiment, op profiler) |
| `runtime/enable_threaded_offload.py` | her script, trimmed to the part that edits `ggml-cpu.c` (the HAL part now lives in the HAL itself) |
| `runtime/tools/` | `test_v2.sh`, `sim_device.c`, `hook_test.c`: host tests (see below) |
| everything else | unchanged copies of her files (`hls/`, run scripts, probes, overlay loader) |

## How to use

```
# 1. llama.cpp (your usual aarch64 build afterwards)
python3 runtime/apply_v2.py /path/to/llama.cpp            # add --ssm for her SSM experiment, --no-profile to skip the profiler
# 2. module: on the board (or wherever the kernel tree is)
cd runtime/driver && make          # -> gemv_q4k_drv.ko ; load it exactly as before (insmod ... profile_dma=1 ...)
```
Her `run_granite.sh` / `run_board_public.sh` keep working unchanged.

At run time:
* `GGML_ULTRA96_Q4K_PROFILE=1` : two lines at exit. `q4k:` keeps the old format (so old log parsers work), `q4k_hal:` says where the time of the
  offloaded products went: waiting for the FPGA / activation copy / result conversion / register+launch / weight registration, and
  the FPGA busy time as GB/s. **The first line of the log says which path is in use** (`path=mmap` or `path=ioctl`).
* `GGML_ULTRA96_Q4K_IOCTL=1` : old per-job ioctl path, same binary, for the A/B test.
* `GGML_ULTRA96_Q4K_SYNC=ioctl` : invalidate results with an ioctl instead of `dc civac` (only needed if user-space `dc civac` is refused;
  the HAL detects that by itself).
* `GGML_PROFILE_OPS=1` : time per ggml graph op at exit, separately for decode graphs (one token) and prompt graphs, e.g.
  `MUL_MAT (Q4_K weights)  ms/graph  share`, `SSM_SCAN`, `FLASH_ATTN_EXT`, `RMS_NORM` ... One decode graph is one generated token, so
  the ms/graph numbers add up to the token time. This is the profile that was missing: it separates matrix products (FPGA) from Mamba scan,
  attention and everything else on the CPU. Costs two clock reads per op; off unless the variable is set.

Suggested first experiment on the board (same binary, two runs, same prompt):
```
GGML_ULTRA96_Q4K_PROFILE=1 GGML_PROFILE_OPS=1 ./llama-server ...                       # new path
GGML_ULTRA96_Q4K_PROFILE=1 GGML_PROFILE_OPS=1 GGML_ULTRA96_Q4K_IOCTL=1 ./llama-server ...   # old path
```
and compare tokens/s and the `MUL_MAT (Q4_K weights)` ms/graph line.

## Verified here (PC) and not

Verified, `runtime/tools/test_v2.sh /path/to/llama.cpp` (needs cmake, gcc in WSL/Linux):
* the real ggml (x86 build) with `apply_v2.py` applied runs real `MUL_MAT` graphs (Q4_K weights in a WEIGHTS-usage buffer, K up to 4608, up to
  20,000 rows = 3 chunks, 1..5 columns, 1..4 threads) through the hook and the v2 HAL against a simulated device that models the registers, the page
  table, both engines, two vectors, the result pairs and double-buffered results; results equal ggml's own CPU dot products;
* the old ioctl path, the old-driver fallback, a job that reports an error (the CPU takes over, results still right) and a job that hangs (3 s timeout);
* the patch applies twice without harm; the op profiler prints per-op tables; the HAL has no compiler warnings (x86 and `-D__aarch64__` syntax check).

**Not verified (no board, no kernel tree here):** the driver was **not compiled** (no kernel headers); it is `high_acc`'s driver plus about 130 changed
lines. The `dc civac` from user space and the cached result mapping on the real board, DMA timing, and any speed-up. Treat the first run as a bring-up:
build the module, run `probe_dma.py` (old ioctl path, still supported) and then a short `llama-cli` with `GGML_ULTRA96_Q4K_PROFILE=1`.

## Safety notes

* The register page is mapped into the process, so the device node gives raw DMA ability, exactly as the old driver's `SUBMIT` did (root only).
* If a job times out the HAL stops using the FPGA for the rest of the process (the CPU computes everything); on `close` the driver checks the IP is idle,
  otherwise it keeps the DMA buffers and pins the module until reboot (as the old driver did after a timeout).
* A process that exits while a job runs is handled the same way.
