ifneq ($(KERNELRELEASE),)
obj-m := lfm_drv.o
else
KDIR ?= /lib/modules/$(shell uname -r)/build
all: module gemv_test
module:
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules
gemv_test: gemv_test.c pack.h lfm_abi.h lfm_io.h
	$(CC) -O2 -Wall $< -lm -o $@
endif
