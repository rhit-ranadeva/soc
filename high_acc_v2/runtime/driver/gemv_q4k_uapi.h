#ifndef GEMV_Q4K_UAPI_H
#define GEMV_Q4K_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define GEMV_Q4K_MAX_BLOCKS 128
#define GEMV_Q4K_ENGINE_ROWS 8192
#define GEMV_Q4K_MAX_REG 512
#define GEMV_Q4K_WEIGHT_BYTES 144
#define GEMV_Q4K_ACT_BYTES 292
#define GEMV_Q4K_ENGINE_OUTPUT_BYTES (GEMV_Q4K_ENGINE_ROWS * 8)
#define GEMV_Q4K_UAPI_VERSION 2

/* --- unchanged from the original driver (kept so probe_dma.py and the old HAL path still work) --- */
struct gemv_q4k_register {
    __u64 address, bytes;
    __u32 handle, reserved;
};

struct gemv_q4k_submit {
    __u64 activation, output0, output1;
    __u32 handle, first_row, blocks, rows, vectors, reserved;
};

struct gemv_q4k_stats {
    __u64 one_vector_jobs, two_vector_jobs, weight_bytes, busy_ns;
    __u64 dispatch_ns, pinned_pages, staged_bytes;
};

#define GEMV_Q4K_REGISTER _IOWR('L', 1, struct gemv_q4k_register)
#define GEMV_Q4K_SUBMIT _IOW('L', 2, struct gemv_q4k_submit)
#define GEMV_Q4K_STATS _IOR('L', 3, struct gemv_q4k_stats)

/* --- new: direct (zero system call per job) interface ---------------------------------------------
 * mmap(fd, ..., sel * page_size):
 *   GEMV_Q4K_MMAP_REGS  the AXI-Lite register page of the IP (device memory)
 *   GEMV_Q4K_MMAP_ACT   activation window (the IP reads it; write combining)
 *   GEMV_Q4K_MMAP_RES   two result buffers (the IP writes them; CACHED: invalidate before reading)
 * A job is: write the registers described by GEMV_Q4K_INFO, set ap_start, poll ap_done.
 */
#define GEMV_Q4K_MMAP_REGS 0
#define GEMV_Q4K_MMAP_ACT 1
#define GEMV_Q4K_MMAP_RES 2

struct gemv_q4k_info {
    __u64 act_dma, res_dma;           /* bus addresses of the windows (already programmed at probe) */
    __u32 act_size, res_size;         /* bytes; res_size holds two buffers of res_size / 2 */
    __u32 regs_size, version;
    __u32 paged;                      /* 1: scatter-gather IP (page table + offsets), 0: contiguous IP */
    __u32 engine_output_bytes;
    /* register offsets in the register page */
    __u32 r_weights0, r_weights1, r_pages0, r_pages1, r_offset0, r_offset1;
    __u32 r_activation, r_output0, r_output1, r_blocks, r_rows0, r_rows1, r_vectors, r_status;
};

struct gemv_q4k_query {               /* what a registered weight range looks like to the IP */
    __u32 handle, reserved;
    __u64 dma;                        /* paged: bus address of the page table; contiguous: of the weights */
    __u64 bytes;
    __u32 offset, reserved2;          /* paged: byte offset of the range in the page table */
};

struct gemv_q4k_sync {                /* invalidate [offset, offset+len) of the result window for the CPU */
    __u64 offset, len;
};

#define GEMV_Q4K_INFO _IOR('L', 4, struct gemv_q4k_info)
#define GEMV_Q4K_QUERY _IOWR('L', 5, struct gemv_q4k_query)
#define GEMV_Q4K_SYNC _IOW('L', 6, struct gemv_q4k_sync)

#endif
