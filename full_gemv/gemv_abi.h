/*
 * gemv_abi.h -- userspace <-> kernel ABI of the whole-GEMV Q8_0 accelerator
 *               driver (/dev/fpga_gemv).  Included by gemv_drv.c (kernel),
 *               gemv_fpga_hal.h (llama.cpp) and gemv_test.c.
 *
 * Memory model (all three buffers are physically contiguous, DMA-coherent,
 * i.e. non-cached, so the CPU needs NO cache maintenance and the accelerator
 * sees exactly what the CPU wrote):
 *
 *   mmap(fd, page 0)  ARENA   weights (Q8_0 rows back-to-back), written once
 *   mmap(fd, page 1)  Y       the Q8_0-quantized activation (one vector)
 *   mmap(fd, page 2)  OUT     float32 row results
 *
 * One GEMV = one GEMV_IOC_RUN: the driver programs the accelerator with the
 * DMA addresses, splits the rows between the two engines, starts it, sleeps
 * until the completion interrupt and returns.
 */
#ifndef GEMV_ABI_H
#define GEMV_ABI_H

#include <linux/types.h>
#include <linux/ioctl.h>

#define GEMV_QK            32u
#define GEMV_BLOCK_BYTES   34u      /* fp16 scale + 32 x int8                */
#define GEMV_MAX_BLOCKS    1024u    /* nb limit of the hardware (n <= 32768) */

#define GEMV_ST_DONE       2u       /* same encoding as the HLS status reg   */
#define GEMV_ST_ERROR      4u

/* mmap page-offset selectors: mmap(..., fd, GEMV_MMAP_xxx * page_size) */
#define GEMV_MMAP_ARENA    0
#define GEMV_MMAP_Y        1
#define GEMV_MMAP_OUT      2

struct gemv_info {
	__u64 arena_size;   /* bytes actually obtained (CMA may force < request) */
	__u64 y_size;
	__u64 out_size;
	__u32 engines;      /* 1 or 2                                            */
	__u32 version;
	__u64 jobs;         /* completed GEMV calls                              */
	__u64 irqs;         /* interrupts handled                                */
	__u64 arena_dma;    /* bus address the accelerator uses for the arena    */
	__u64 y_dma;
	__u64 out_dma;      /* (== physical address: no IOMMU in this design)    */
};

struct gemv_job {
	__u64 w_off;        /* in : byte offset of row 0 inside ARENA (16-aligned) */
	__u32 nb;           /* in : blocks per row = ne00/32, 1..1024              */
	__u32 rows;         /* in : number of weight rows (= ne01)                 */
	__u32 y_off;        /* in : byte offset inside Y   (16-aligned)            */
	__u32 out_off;      /* in : byte offset inside OUT (16-aligned)            */
	__u32 timeout_ms;   /* in : 0 = driver default                             */
	__u32 status;       /* out: hardware status register (2 = done)            */
	__u32 rows0;        /* out: rows given to engine 0 (rest -> engine 1)      */
	__u32 reserved;
};

/* Debug view of the accelerator registers (read back from the IP). */
struct gemv_regs {
	__u32 ap_ctrl, gie, ier, isr, nb, rows0, rows1, status;
	__u64 w0, y0, out0, w1, y1, out1;
};

#define GEMV_IOC_MAGIC 'G'
#define GEMV_IOC_INFO  _IOR (GEMV_IOC_MAGIC, 1, struct gemv_info)
#define GEMV_IOC_RUN   _IOWR(GEMV_IOC_MAGIC, 2, struct gemv_job)
#define GEMV_IOC_REGS  _IOR (GEMV_IOC_MAGIC, 3, struct gemv_regs)

#endif /* GEMV_ABI_H */
