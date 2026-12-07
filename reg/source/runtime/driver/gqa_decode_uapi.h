#ifndef ULTRA96_GQA_DECODE_UAPI_H
#define ULTRA96_GQA_DECODE_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define GQA_GROUP_HEADS 4u
#define GQA_DIMENSIONS 128u
#define GQA_CONTEXT_MAX 256u
#define GQA_GROUPS_MAX 4u

struct ultra96_gqa_request {
    __aligned_u64 query;
    __aligned_u64 key;
    __aligned_u64 value;
    __aligned_u64 output;
    __u32 query_head_bytes;
    __u32 key_token_bytes;
    __u32 value_token_bytes;
    __u32 key_group_bytes;
    __u32 value_group_bytes;
    __u32 tokens;
    __u32 groups;
    __u32 scale_bits;
};

struct ultra96_gqa_stats {
    __aligned_u64 layers;
    __aligned_u64 fpga_ns;
    __aligned_u64 ioctl_ns;
    __aligned_u64 kv_bytes;
};

#define ULTRA96_GQA_RUN _IOW('G', 1, struct ultra96_gqa_request)
#define ULTRA96_GQA_STATS _IOR('G', 2, struct ultra96_gqa_stats)

#endif
