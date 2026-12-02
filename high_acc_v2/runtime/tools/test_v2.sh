#!/bin/bash
# Host test of the v2 offload (WSL / Linux with cmake, gcc, g++, python3).  About 4 minutes.
#   tools/test_v2.sh /path/to/llama.cpp
# 1. copies ggml of that checkout to a temp dir and applies apply_v2.py (her patches + v2 HAL + profiler)
# 2. builds the real ggml for x86 with the hook forced on (-DGGML_Q4K_FORCE=ON, -DQ4K_SIM)
# 3. runs real MUL_MAT graphs through hook + HAL against tools/sim_device.c and compares with ggml's CPU dot
#    products: fast path, old ioctl path, old driver (fallback), failing job, hanging job.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$HERE/.."
SRC="$(cd "$1" && pwd)"
W="$(mktemp -d /tmp/q4k_v2.XXXXXX)"
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/lc"
for d in ggml include; do cp -r "$SRC/$d" "$W/lc/$d"; done
echo "== apply_v2.py on a temporary copy"
python3 "$RT/apply_v2.py" "$W/lc"
python3 "$RT/apply_v2.py" "$W/lc" | tail -3      # twice: must be harmless
grep -c gemv_q4k_hal "$W/lc/ggml/src/ggml-cpu/CMakeLists.txt" | sed 's/^/CMake entries: /'
[ -f "$W/lc/ggml/ggml.pc.in" ] || touch "$W/lc/ggml/ggml.pc.in"
echo "== build ggml (x86, static)"
cmake -S "$W/lc/ggml" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
      -DGGML_OPENMP=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
      -DGGML_Q4K_FORCE=ON -DCMAKE_C_FLAGS="-DQ4K_SIM" > "$W/cmake.log" 2>&1 || { tail -30 "$W/cmake.log"; exit 1; }
cmake --build "$W/build" -j"$(nproc)" > "$W/build.log" 2>&1 || { grep -E "error|Error" "$W/build.log" | head -20; exit 1; }
echo "warnings from the HAL / patch code: $(grep -c 'gemv_q4k_hal\|q4k_prof' "$W/build.log" || true)"
grep -A6 'gemv_q4k_hal\|q4k_prof' "$W/build.log" | head -40 || true
echo "== build the test"
INC="-I$W/lc/ggml/include -I$W/lc/ggml/src/ggml-cpu"
gcc -std=gnu11 -O2 -Wall $INC -c "$HERE/sim_device.c" -o "$W/sim_device.o"
gcc -std=gnu11 -O2 -Wall $INC -c "$HERE/hook_test.c" -o "$W/hook_test.o"
LIBS=$(find "$W/build" -name 'libggml*.a' | tr '\n' ' ')
g++ "$W/hook_test.o" "$W/sim_device.o" -Wl,--start-group $LIBS -Wl,--end-group \
    -Wl,--wrap=open -Wl,--wrap=ioctl -Wl,--wrap=mmap -lpthread -lm -ldl -o "$W/hook_test"
export GGML_ULTRA96_Q4K_PROFILE=1 GGML_PROFILE_OPS=1
echo; echo "######## fast path (mmap, no ioctl per job)";           "$W/hook_test" 2>&1 | grep -E "^ok|^FAIL|MISMATCH|PASSED|FAILED|q4k|ggml_profile|MUL_MAT|SSM|sim:"
echo; echo "######## old ioctl path (GGML_ULTRA96_Q4K_IOCTL=1)";    GGML_ULTRA96_Q4K_IOCTL=1 "$W/hook_test" 2>&1 | grep -E "FAIL|MISMATCH|PASSED|FAILED|q4k"
echo; echo "######## old driver (no INFO ioctl): must fall back";    SIM_OLD_DRIVER=1 "$W/hook_test" 2>&1 | grep -E "FAIL|MISMATCH|PASSED|FAILED|q4k"
echo; echo "######## a job reports an error: CPU must take over, results still right"; SIM_FAIL_JOB=5 "$W/hook_test" 2>&1 | grep -E "FAIL|MISMATCH|PASSED|FAILED|q4k|CPU takes"
echo; echo "######## a job hangs (3 s timeout)";                      SIM_HANG_JOB=4 "$W/hook_test" 2>&1 | grep -E "FAIL|MISMATCH|PASSED|FAILED|CPU takes"
echo; echo "ALL V2 HOST TESTS DONE"
