#!/bin/bash
# Host C simulation of the attention kernel with the stand-in headers in hls_shim/ (WSL / Linux).
#   tools/csim_wsl.sh [extra g++ flags, e.g. -DATT_QH=4]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
W="$(mktemp -d /tmp/attn_csim.XXXXXX)"
trap 'rm -rf "$W"' EXIT
cp "$HERE"/../hls/* "$W"/
cd "$W"
g++ -std=c++14 -O2 -Wall -Wno-unknown-pragmas -I"$HERE/hls_shim" "$@" attn_q_tb.cpp attn_q.cpp -o csim
time ./csim
