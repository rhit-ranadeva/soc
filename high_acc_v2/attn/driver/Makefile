obj-m := gemv_attn_drv.o
gemv_attn_drv-y := attn_drv.o

KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules

clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean

.PHONY: overlay
overlay:
	dtc -@ -I dts -O dtb -o attn-overlay.dtbo attn-overlay.dts
