#!/bin/bash
# Host test of the attention offload (WSL / Linux with cmake, gcc, g++, python3).  About 4 minutes.
#   tools/test_attn.sh /path/to/llama.cpp
# Applies runtime/apply_v2.py (GEMV side, so both patches are known to coexist) and apply_attn.py to a temp copy,
# builds the real ggml for x86 with the attention hook forced on, runs real flash-attention graphs through
# hook + HAL + simulated IP and compares with ggml's CPU kernel; also failure / limit cases.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
AT="$HERE/.."
SRC="$(cd "$1" && pwd)"
W="$(mktemp -d /tmp/attn_test.XXXXXX)"
[ -n "$KEEP" ] || trap 'rm -rf "$W"' EXIT
mkdir -p "$W/lc/src"
for d in ggml include; do cp -r "$SRC/$d" "$W/lc/$d"; done
cp "$SRC/src/llama-kv-cache.cpp" "$W/lc/src/"
echo "== apply_v2.py then apply_attn.py on a temporary copy"
python3 "$AT/../runtime/apply_v2.py" "$W/lc" --no-profile | tail -2
python3 "$AT/apply_attn.py" "$W/lc"
python3 "$AT/apply_attn.py" "$W/lc" | tail -4        # twice: harmless
[ -f "$W/lc/ggml/ggml.pc.in" ] || touch "$W/lc/ggml/ggml.pc.in"
echo "== build ggml (x86, static)"
cmake -S "$W/lc/ggml" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
      -DGGML_OPENMP=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_ATTN_FORCE=ON \
      -DCMAKE_C_FLAGS="-DATTN_SIM" > "$W/cmake.log" 2>&1 || { tail -30 "$W/cmake.log"; exit 1; }
cmake --build "$W/build" -j"$(nproc)" > "$W/build.log" 2>&1 || { grep -E "error|Error" "$W/build.log" | head -20; exit 1; }
echo "compiler messages mentioning attn_: $(grep -c 'attn_h\|attn_hook\|attn_hal' "$W/build.log" || true) (the 'Building' lines count)"
grep -B1 -A6 'warning' "$W/build.log" | grep -A6 'attn_' | head -30 || true
echo "== build the test"
INC="-I$W/lc/ggml/include -I$W/lc/ggml/src/ggml-cpu"
gcc -std=gnu11 -O2 -Wall $INC -c "$HERE/sim_attn_device.c" -o "$W/sim.o"
gcc -std=gnu11 -O2 -Wall $INC -c "$HERE/attn_test.c" -o "$W/test.o"
LIBS=$(find "$W/build" -name 'libggml*.a' | tr '\n' ' ')
g++ "$W/test.o" "$W/sim.o" -Wl,--start-group $LIBS -Wl,--end-group \
    -Wl,--wrap=open -Wl,--wrap=ioctl -Wl,--wrap=mmap -lpthread -lm -ldl -o "$W/attn_test"
export GGML_ATTN_FPGA_PROFILE=1
echo; echo "######## normal"
"$W/attn_test" 2>&1 | grep -E "^ok|^FAIL|PASSED|FAILED|attn|sim:"
echo; echo "######## context limit 200 (longer contexts must go to the CPU)"
SIM_ATTN_MAXCTX=200 "$W/attn_test" 2>&1 | grep -E "^FAIL|PASSED|FAILED|attn:"
echo; echo "######## a job reports an error (CPU must take over, still correct)"
SIM_ATTN_FAIL_JOB=4 "$W/attn_test" 2>&1 | grep -E "^FAIL|PASSED|FAILED|attn:"
echo; echo "######## a job hangs (2 s timeout)"
SIM_ATTN_HANG_JOB=3 "$W/attn_test" 2>&1 | grep -E "^FAIL|PASSED|FAILED|attn:"
echo; echo "######## offload disabled (GGML_ATTN_FPGA=0)"
GGML_ATTN_FPGA=0 "$W/attn_test" 2>&1 | grep -E "^FAIL|PASSED|FAILED|attn"
echo; echo "ALL ATTENTION HOST TESTS DONE"
