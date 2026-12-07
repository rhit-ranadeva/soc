obj-m := gemv_q4k_drv.o
gemv_q4k_drv-y := ultra96_module.o fpga_drv.o gqa_decode_drv.o
KDIR ?= /lib/modules/$(shell uname -r)/build

.PHONY: all clean
all:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules

clean:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean
