/*
 * qwen_abi.h - user space <-> kernel ABI of /dev/fpga_qwen (combined GEMV +
 * attention + whole-token accelerator driver).  Included by qwen_drv.c,
 * qwen_hal.h and qwen_test.c.
 *
 * Three buffers are exposed with mmap(fd, ..., sel * page_size):
 *   ARENA  weights (repacked), norm/bias vectors, KV cache.  Physically
 *          contiguous, non-cached (write combining).
 *   IO     logits written by the accelerator.  Cached; call QWEN_IOC_SYNC_IO
 *          after a launch before reading it (cache invalidate).
 *   MBOX   mailbox (descriptor, activations, status).  In OCM by default,
 *          otherwise a DDR buffer; non-cached either way.
 * A launch is: write the mailbox, QWEN_IOC_START, poll the status word in the
 * mailbox (no syscalls, no interrupts).  QWEN_IOC_WAIT polls ap_done in the
 * kernel and is only needed for diagnostics.
 */
#ifndef QWEN_ABI_H
#define QWEN_ABI_H

#include <linux/types.h>
#include <linux/ioctl.h>

#define QWEN_DEVICE        "/dev/fpga_qwen"
#define QWEN_DRV_VERSION   1u

#define QWEN_MMAP_ARENA    0
#define QWEN_MMAP_IO       1
#define QWEN_MMAP_MBOX     2

struct qwen_info {
	__u64 arena_size;
	__u64 io_size;
	__u64 mbox_size;
	__u32 version;
	__u32 io_cached;      /* 1: call QWEN_IOC_SYNC_IO before reading IO       */
	__u32 mbox_in_ocm;    /* 1: mailbox is OCM                                */
	__u32 reserved;
	__u64 arena_dma;      /* bus addresses programmed into the IP             */
	__u64 io_dma;
	__u64 mbox_dma;
	__u64 jobs;
};

struct qwen_regs {
	__u32 ap_ctrl, gie, ier, isr;
	__u64 mem0, mem1, mem2, mem3, io, ctl;
};

struct qwen_sync {
	__u64 offset;
	__u64 len;
};

#define QWEN_IOC_MAGIC   'Q'
#define QWEN_IOC_INFO    _IOR (QWEN_IOC_MAGIC, 1, struct qwen_info)
#define QWEN_IOC_START   _IO  (QWEN_IOC_MAGIC, 2)
#define QWEN_IOC_WAIT    _IOW (QWEN_IOC_MAGIC, 3, __u32)
#define QWEN_IOC_SYNC_IO _IOW (QWEN_IOC_MAGIC, 4, struct qwen_sync)
#define QWEN_IOC_REGS    _IOR (QWEN_IOC_MAGIC, 5, struct qwen_regs)

#endif /* QWEN_ABI_H */
