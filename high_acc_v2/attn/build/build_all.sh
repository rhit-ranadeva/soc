#!/bin/bash -l
# One command from the sources to the FPGA files: Vitis HLS for BOTH IPs, then Vivado (block design with both IPs,
# bitstream, .hwh, .xsa).  Modelled on the course's ex.sh (same module name, scratch layout).  Run it on the LRC machine.
#
#   cd <...>/high_acc_v2/attn/build
#   ./build_all.sh                      GEMV + attention, 250 MHz            (the full design)
#   WITHOUT_ATTN=1 ./build_all.sh       GEMV only (reproduces her design with the same flow)
#   SKIP_GEMV_HLS=1 ./build_all.sh      reuse an existing GEMV IP in $WORK_DIR (after a first full run)
#   SKIP_ATTN_HLS=1 ./build_all.sh      reuse an existing attention IP
#   CLK_MHZ=214.285 ./build_all.sh      other PL clock if timing fails at 250 (the PS divider must exist; see README)
#   ATT_QH=1 ./build_all.sh             smaller attention IP (1 query head per cycle instead of 2)
#
# Environment: WORK_DIR (default /misc/scratch/$USER/high_acc_v2_build), OUT_DIR (default /misc/scratch/$USER/high_acc_v2_out)
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"                       # .../high_acc_v2
export WORK_DIR="${WORK_DIR:-/misc/scratch/$USER/high_acc_v2_build}"
export OUT_DIR="${OUT_DIR:-/misc/scratch/$USER/high_acc_v2_out}"
CLK_MHZ="${CLK_MHZ:-250}"
export ATT_QH="${ATT_QH:-2}"
export ATT_MAXCTX="${ATT_MAXCTX:-1024}"

[ -f "$REPO/hls/gemv_q4k_pair.cpp" ] || { echo "cannot find $REPO/hls/gemv_q4k_pair.cpp: run this from high_acc_v2/attn/build"; exit 1; }
mkdir -p "${WORK_DIR:?}" "${OUT_DIR:?}"
cd "${WORK_DIR:?}"
module load xilinx/2022 2>/dev/null || true
command -v vitis_hls >/dev/null || { echo "vitis_hls not found: 'module load xilinx/2022' failed?"; exit 1; }

if [ -z "$SKIP_GEMV_HLS" ]; then
    echo "=== [1/3] Vitis HLS: GEMV IP (gemv_q4k_sg_pair)"
    vitis_hls -f "$HERE/run_gemv_hls.tcl"
    cp -f q4k_sg_pair/solution1/syn/report/*_csynth.rpt "$OUT_DIR/gemv_csynth.rpt" 2>/dev/null || true
fi
[ -f q4k_sg_pair/solution1/impl/ip/component.xml ] || { echo "no GEMV IP in $WORK_DIR/q4k_sg_pair (HLS failed?)"; exit 1; }
# register map sanity check: the driver hard-codes these offsets
GEMV_HW="$(find q4k_sg_pair -name xgemv_q4k_sg_pair_hw.h | head -1)"
if [ -n "$GEMV_HW" ]; then
    cp -f "$GEMV_HW" "$OUT_DIR/"
    if ! diff -q <(grep -E "define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR" "$GEMV_HW") \
                 <(grep -E "define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR" "$REPO/hls/xgemv_q4k_sg_pair_hw.h") >/dev/null; then
        echo "WARNING: the generated GEMV register map differs from hls/xgemv_q4k_sg_pair_hw.h: do NOT use the driver as is"
    fi
fi

if [ -z "$WITHOUT_ATTN" ]; then
    if [ -z "$SKIP_ATTN_HLS" ]; then
        echo "=== [2/3] Vitis HLS: attention IP (attn_q, ATT_QH=$ATT_QH, ATT_MAXCTX=$ATT_MAXCTX)"
        vitis_hls -f "$REPO/attn/hls/run_attn_hls.tcl"
        cp -f attn_q_proj/solution1/syn/report/*_csynth.rpt "$OUT_DIR/attn_csynth.rpt" 2>/dev/null || true
    fi
    [ -f attn_q_proj/solution1/impl/ip/component.xml ] || { echo "no attention IP in $WORK_DIR/attn_q_proj (HLS failed?)"; exit 1; }
    ATTN_HW="$(find attn_q_proj -name xattn_q_hw.h | head -1)"
    [ -n "$ATTN_HW" ] && cp -f "$ATTN_HW" "$OUT_DIR/"
    export U96_ATTN_IP_REPO="$WORK_DIR/attn_q_proj/solution1/impl/ip"
else
    echo "=== [2/3] attention IP skipped (WITHOUT_ATTN=1)"
    unset U96_ATTN_IP_REPO
fi

echo "=== [3/3] Vivado: block design, implementation at $CLK_MHZ MHz, bitstream"
export PT5_HW_OUT="$OUT_DIR"
export U96_PART="xczu3eg-sbva484-1-i"
export U96_PL_MHZ="$CLK_MHZ"
export U96_TOP="gemv_q4k_sg_pair"
export U96_IP_REPO="$WORK_DIR/q4k_sg_pair/solution1/impl/ip"
if [ -d "${WORK_DIR:?}/gemv2k_pt5_vivado" ]; then
    rm -r "${WORK_DIR:?}/gemv2k_pt5_vivado"       # always a fresh Vivado project
fi
vivado -mode batch -source "$HERE/build_vivado.tcl"

echo "=================================================================="
echo "DONE. Files in $OUT_DIR :"
ls -lh "$OUT_DIR"
echo
echo "The three files the board needs:  Ultra96_Design_wrapper.bit  Ultra96_Design_wrapper.hwh  (and the dtbo/ko built on the board)"
grep -E "^\| *(CLB LUTs|DSPs|Block RAM Tile) " "$OUT_DIR/utilization.rpt" | head -3 || true
echo "=================================================================="
