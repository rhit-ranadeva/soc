#ifndef ATTN_HAL_H
#define ATTN_HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* model constants: must equal the attn_q build (attn_q.h) */
#define ATTN_HQ 16
#define ATTN_HKV 4
#define ATTN_DK 128

/* true if the attention IP is present and enabled (decided once, when the KV cache is allocated) */
bool attn_hal_available(void);

/* GGML_ATTN_FPGA_PROFILE is set (diagnostic messages) */
bool attn_hal_profile(void);
void attn_hal_describe(const void *p, size_t bytes);

/* KV cache placement hook (called by the patched ggml CPU buffer allocation): a window the IP can read, or NULL */
void *attn_kv_alloc(size_t size);

/* translate an address inside a KV window to the bus address; false if the range is not inside a window */
bool attn_bus(const void *p, size_t bytes, uint64_t *bus);

/* longest context the IP handles (from its identification word) */
uint32_t attn_max_ctx(void);

/* one layer, one query token: q16 = ATTN_HQ * ATTN_DK halves (rounded as ggml's CPU kernel rounds them);
 * out = ATTN_HQ * ATTN_DK floats, head major */
bool attn_job(uint64_t k_bus, uint64_t v_bus, const uint16_t *q16, uint32_t n_pos, float scale, float *out);

#endif
