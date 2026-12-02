#!/bin/bash
# Builds ONE kernel module (gemv_q4k_drv.ko) that contains both drivers (GEMV + attention), because the grader
# accepts a single .ko and a single .dtbo.   Run on the board (kernel tree) from this directory:
#   ./build_combined.sh            -> combined/gemv_q4k_drv.ko
#   dtc -@ -I dts -O dtb -o q4k-attn-overlay.dtbo q4k-attn-overlay.dts      (the single overlay with both IPs)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/combined"
mkdir -p "$B"
cp "$HERE/../../runtime/driver/fpga_drv.c" "$HERE/../../runtime/driver/gemv_q4k_uapi.h" "$HERE/attn_drv.c" "$HERE/attn_uapi.h" "$B/"
cat > "$B/Makefile" <<'MK'
obj-m := gemv_q4k_drv.o
gemv_q4k_drv-y := fpga_drv.o attn_drv.o
ccflags-y := -DWITH_ATTN
KDIR ?= /lib/modules/$(shell uname -r)/build
all:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules
clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean
MK
make -C "$B"
ls -l "$B/gemv_q4k_drv.ko"
