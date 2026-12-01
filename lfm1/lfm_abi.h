#ifndef LFM_ABI_H
#define LFM_ABI_H
#include <linux/ioctl.h>
#include <linux/types.h>
#define LFM_VERSION 1
#define LFM_STRIDE (32u*292u)
#define LFM_SLOT (8u*LFM_STRIDE)
#define LFM_ACT_BYTES (2u*LFM_SLOT)
#define LFM_OUT_BYTES (131072u*8u*4u)
struct lfm_info { __u32 version,arena_bytes,cached,reserved; __aligned_u64 w,a,y; };
struct lfm_copy { __aligned_u64 dst,stride; __u32 rows,cols; };
#define LFM_INFO _IOR('L',0x30,struct lfm_info)
#define LFM_COPY _IOW('L',0x31,struct lfm_copy)
#endif
