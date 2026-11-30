#ifndef ATTN_DECODE_H
#define ATTN_DECODE_H
#include <stdint.h>
#include "attn_layout.h"

/* q[h][d] is FP32. k[t][g][d], v[t][g][d] have four binary16s per word.
 * bias[t] is FP32 and shared over heads. out[h][d] is FP32.
 * 0 <= tokens <= ATTN_MAX_TOKENS. Zero tokens / all -inf => zero output.
 * The pointers must address separate, suitably aligned DDR buffers.
 */
extern "C" void attn_decode(const float *q, const uint64_t *k, const uint64_t *v,
                            const float *bias, float *out, uint32_t tokens,
                            float scale, uint32_t *status);
#endif
