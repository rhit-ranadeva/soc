#ifndef GEMV_Q4K_UAPI_H
#define GEMV_Q4K_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define GEMV_Q4K_MAX_BLOCKS 128
#define GEMV_Q4K_ENGINE_ROWS 40960
#define GEMV_Q4K_MAX_REG 1024
#define GEMV_Q4K_WEIGHT_BYTES 144
#define GEMV_Q3K_WEIGHT_BYTES 110
#define GEMV_Q3K_PADDED_BYTES 112
#define GEMV_REGISTER_Q3_K 1u
/* Direct registrations use the existing scatter-gather page table. */
#define GEMV_REGISTER_Q3_K_PADDED_DIRECT 2u
#define GEMV_REGISTER_Q4_K_DIRECT 3u
#define GEMV_Q4K_ACT_BYTES 292

struct gemv_q4k_register {
    __u64 address, bytes;
    __u32 handle, reserved;
};

struct gemv_q4k_submit {
    __u64 activation, output0, output1;
    __u32 handle, first_row, blocks, rows, vectors, reserved;
};

/* Import read-only weight data from a DMA heap. Fill and sync it before importing. */
struct gemv_q4k_import {
    __u64 bytes, offset;
    __s32 fd;
    __u32 handle, format, reserved;
};

struct gemv_q4k_stats {
    __u64 one_vector_jobs, two_vector_jobs, weight_bytes, busy_ns;
    __u64 dispatch_ns, pinned_pages, staged_bytes;
};

struct gemv_q4k_finish {
    __u64 wait_ns, copy_ns;
    __u32 ready, reserved;
};

#define GEMV_Q4K_START _IOW('L', 6, struct gemv_q4k_submit)
#define GEMV_Q4K_FINISH _IOR('L', 7, struct gemv_q4k_finish)

#define GEMV_Q4K_REGISTER _IOWR('L', 1, struct gemv_q4k_register)
#define GEMV_Q4K_SUBMIT _IOW('L', 2, struct gemv_q4k_submit)
#define GEMV_Q4K_STATS _IOR('L', 3, struct gemv_q4k_stats)

#define GEMV_Q4K_IMPORT _IOWR('L', 4, struct gemv_q4k_import)
#define GEMV_Q4K_IMPORTED_BYTES _IOR('L', 5, __u64)

#endif
