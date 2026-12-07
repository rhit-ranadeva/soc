#!/usr/bin/env bash
# Run on the already configured replay board. Arguments: llama-cli, GGUF, new output directory.
set -euo pipefail
cli=${1:?path to rebuilt llama-cli}
model=${2:?path to replay GGUF}
out=${3:?new directory for logs}
mkdir -- "$out"
export GGML_ULTRA96_DMA_HEAPS=1 GGML_ULTRA96_GQA64_CPU=1 GGML_ULTRA96_GQA_FPGA=0
export LLAMA_ULTRA96_DIRECT_KV=0 GGML_ULTRA96_Q4K=1 GGML_ULTRA96_Q4K_TILE_MIB=8
export GGML_ULTRA96_Q4K_PROFILE=1 GGML_ULTRA96_DECODE_PROFILE=1 GGML_ULTRA96_RESIDENCY_AUDIT=1
unset GGML_ULTRA96_FUSE_SWIGLU GGML_ULTRA96_Q4K_COMPARE
for pin in 0 1; do
    cat /proc/meminfo > "$out/before-$pin.meminfo"
    GGML_ULTRA96_PIN_Q4_FALLBACK=$pin "$cli" -m "$model" -t 1 -tb 1 -c 256 -b 64 -ub 16 \
        -fa on -ctk f16 -ctv f16 -n 16 --ignore-eos --no-warmup --temp 0 --seed 42 \
        --single-turn -p 'The largest planet in the solar system is' \
        > "$out/run-$pin.stdout" 2> "$out/run-$pin.log"
    grep -hE 'u96_pin_q4|u96_residency|u96_dmabuf|^q4k:|registration of|eval time' \
        "$out/run-$pin.log" "$out/run-$pin.stdout" || true
done
