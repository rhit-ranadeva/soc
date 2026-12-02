#ifndef ATTN_UAPI_H
#define ATTN_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define ATTN_DEVICE "/dev/gemv_attn"
#define ATTN_UAPI_VERSION 1

/* mmap(fd, ..., sel * page_size) */
#define ATTN_MMAP_REGS 0       /* the IP's register page (device memory) */
#define ATTN_MMAP_Q    1       /* query window: the CPU writes, the IP reads (write combining) */
#define ATTN_MMAP_OUT  2       /* result window: the IP writes, the CPU reads (CACHED: invalidate first) */
#define ATTN_MMAP_KV0  16      /* KV windows: 16 + index (write combining, contiguous) */
#define ATTN_MAX_KV_WINDOWS 16

/* register offsets of the HLS block attn_q (pinned in attn_q.cpp) */
#define ATTN_R_CTRL   0x00
#define ATTN_R_K      0x10
#define ATTN_R_V      0x20
#define ATTN_R_Q      0x30
#define ATTN_R_OUT    0x40
#define ATTN_R_NPOS   0x50
#define ATTN_R_SCALE  0x60
#define ATTN_R_STATUS 0x70

#define ATTN_Q_BYTES   4096    /* 16 heads x 128 halves */
#define ATTN_OUT_BYTES 8192    /* 16 heads x 128 floats */

struct attn_info {
    __u64 q_dma, out_dma;
    __u32 q_size, out_size, regs_size, version;
    __u32 out_cached, reserved;
};

struct attn_kv_alloc {          /* in: size (bytes); out: index, dma */
    __u64 size, dma;
    __u32 index, reserved;
};

struct attn_sync { __u64 offset, len; };

#define ATTN_IOC_INFO     _IOR('A', 1, struct attn_info)
#define ATTN_IOC_KV_ALLOC _IOWR('A', 2, struct attn_kv_alloc)
#define ATTN_IOC_SYNC_OUT _IOW('A', 3, struct attn_sync)

#endif
