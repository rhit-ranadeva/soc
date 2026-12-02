#ifndef GEMV_Q4K_UAPI_H
#define GEMV_Q4K_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define GEMV_Q4K_MAX_BLOCKS 128
#define GEMV_Q4K_ENGINE_ROWS 8192
#define GEMV_Q4K_MAX_REG 512
#define GEMV_Q4K_WEIGHT_BYTES 144
#define GEMV_Q4K_ACT_BYTES 292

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

#endif
