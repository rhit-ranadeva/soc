# Combined Qwen accelerator: kernel module + board test.
#   make            build qwen_drv.ko and qwen_test (on the Ultra96, needs kernel build tree)
#   make driver     only the module   (KDIR=/path/to/kernel/build to override)
#   make test       only the test program
# Copy the HLS generated xqwen_accel_hw.h next to qwen_regs.h before building the
# module (qwen_proj/solution1/impl/ip/drivers/qwen_accel_v1_0/src/xqwen_accel_hw.h).
ifneq ($(KERNELRELEASE),)
obj-m := qwen_drv.o
ccflags-y := -I$(src)
else
KDIR   ?= /lib/modules/$(shell uname -r)/build
CC     ?= cc
CFLAGS ?= -O2 -Wall -Wextra
.PHONY: all driver test submit clean
all: driver test

driver:
	@test -f xqwen_accel_hw.h || echo "note: xqwen_accel_hw.h not found, using the default register offsets"
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)" modules

test: qwen_test

# the autograder expects the module file to be called fpga_drv.ko
submit: driver
	cp qwen_drv.ko fpga_drv.ko

qwen_test: qwen_test.c qwen_hal.h qwen_abi.h qwen_layout.h qwen_pack.h qwen_ref.h
	$(CC) $(CFLAGS) -std=gnu11 $< -o $@ -lm

clean:
	$(RM) qwen_test fpga_drv.ko
	@if [ -d "$(KDIR)" ]; then $(MAKE) -C "$(KDIR)" M="$(CURDIR)" clean; fi
endif
