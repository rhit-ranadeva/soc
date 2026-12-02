/*
 * attn_q.h - single-token attention for one layer (decode, or one prompt token at a time).
 *
 * out[h][d] = sum_p softmax_p(scale * q[h] . K[p][g(h)]) * V[p][g(h)][d]        h < HQ heads, g(h) = h / (HQ/HKV)
 *
 * Model constants (this build: Granite 4.0 1B dense = 16 query heads, 4 KV heads, head dim 128):
 *   ATT_HQ, ATT_HKV, ATT_DK (must be 128), ATT_MAXCTX (longest context handled), ATT_QH (query heads of one
 *   KV group processed per cycle: 1, 2 or 4; trades DSPs for speed).
 *
 * Memory formats (all through ONE 128-bit AXI master):
 *   K, V   the layer's KV cache exactly as ggml stores it: row p (one per position) = HKV * DK IEEE half
 *          values, KV head g at byte offset g * DK * 2 of the row  (64 beats of 16 B per row)
 *   q      HQ * DK halves (the CPU rounds q to half exactly as ggml's CPU kernel does before its dot product)
 *   out    HQ * DK floats, head major
 */
#ifndef ATTN_Q_H
#define ATTN_Q_H

#include <ap_int.h>
#include <stdint.h>

#ifndef ATT_HQ
#define ATT_HQ 16
#endif
#ifndef ATT_HKV
#define ATT_HKV 4
#endif
#ifndef ATT_DK
#define ATT_DK 128
#endif
#ifndef ATT_MAXCTX
#define ATT_MAXCTX 1024
#endif
#ifndef ATT_QH
#define ATT_QH 2
#endif

#define ATT_GS      (ATT_HQ / ATT_HKV)          /* query heads per KV head */
#define ATT_BPH     (ATT_DK / 8)                /* beats per head row (8 halves per beat) */
#define ATT_ROW_BEATS (ATT_HKV * ATT_BPH)       /* beats per cache row */
#define ATT_JC      (ATT_GS / ATT_QH)

#define ATT_ABI 1u
#define ATT_ID  ((0x4154u << 16) | (ATT_MAXCTX & 0xffffu))  /* returned in status for n_pos == 0: "AT" + max context */
#define ATT_ST_OK       1u
#define ATT_ST_BAD_N    0x80000001u

typedef ap_uint<128> att_beat_t;

/* k, v, q, out: bus addresses (registers); n_pos: valid positions 1..ATT_MAXCTX (0: probe); scale_bits: float bits */
extern "C" void attn_q(const att_beat_t *k, const att_beat_t *v, const att_beat_t *q, att_beat_t *out,
                       unsigned n_pos, unsigned scale_bits, unsigned *status);

#endif
