obj-m := gemv_q4k_drv.o
gemv_q4k_drv-y := fpga_drv.o

KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules

clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean

.PHONY: overlays
overlays:
	dtc -@ -I dts -O dtb -o q4k-overlay.dtbo q4k-overlay.dts
	sed 's/ultra96,gemv-q4k-sg-pair/ultra96,gemv-q4k-pair/' q4k-overlay.dts | \
		dtc -@ -I dts -O dtb -o q4k-contiguous.dtbo -
