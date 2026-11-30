/*
 * qwen_layout.h - constants and mailbox layout shared by the HLS kernel, the
 * kernel driver, the user-space HAL and the tests.  Plain C, ASCII only.
 *
 * Model geometry is fixed to Qwen2.5-0.5B-Instruct:
 *   hidden 896 (28 Q8_0 blocks), 14 query heads, 2 KV heads, head dim 64,
 *   FFN 4864 (152 blocks), 24 layers, vocab 151936.
 */
#ifndef QWEN_LAYOUT_H
#define QWEN_LAYOUT_H

#define QW_NENG        2      /* weight-streaming engines = AXI masters gmem0, gmem1 */
#define QW_BMAX        2      /* max token columns per launch (1 or 2)               */
#define QW_D           896
#define QW_NBD         28
#define QW_FF          4864
#define QW_NBF         152
#define QW_NH          14
#define QW_NKV         2
#define QW_HD          64
#define QW_KVDIM       128    /* NKV * HD, halfs per KV cache row                    */
#define QW_QKV_ROWS    1152   /* 896 Q + 128 K + 128 V                               */
#define QW_MAXCTX      1024   /* max visible KV rows (score buffer is on chip)       */
#define QW_MAXLAYERS   32

#define QW_MAGIC       0x51574e31u   /* "QWN1" */
#define QW_ABI_VERSION 1u

/* Mailbox, in 32-bit words.  Written by the CPU, read by the IP, except STATUS. */
#define QW_W_MAGIC     0
#define QW_W_SEQ       1
#define QW_W_NTOK      2      /* valid tokens in this launch, 1..B                   */
#define QW_W_B         3      /* compute columns: 1 or 2                             */
#define QW_W_POS0      4      /* KV cell / position of token 0                       */
#define QW_W_NOUT      5      /* number of logit columns wanted, 0..B                */
#define QW_W_OUTIDX    6      /* 4 words: token column of each wanted logit          */
#define QW_W_NLAYERS   10
#define QW_W_VROWS     11     /* lm_head rows, multiple of 4 (and of 32)             */
#define QW_W_EPS       12     /* float bits, RMSNorm epsilon                         */
#define QW_W_FLAGS     13     /* bit0: copy residual x back to the X area at the end */
#define QW_W_FNORM     14     /* output_norm weight vector, 16-byte index in arena   */
#define QW_W_WLM       16     /* 4 words: lm_head engine stream bases (16B index)    */
#define QW_W_ROPE      32     /* [4][64] floats per token: cos[32], sin[32]          */
#define QW_W_X         320    /* [4][896] floats, token embeddings in / residual out */
#define QW_W_TABLE     4096   /* [QW_MAXLAYERS][QW_TAB_STRIDE] words                 */
#define QW_TAB_STRIDE  32
#define QW_W_STATUS    5120   /* word0: QW_MAGIC ok / 0xE000000n error, word1: seq   */
#define QW_MBOX_WORDS  5124
#define QW_MBOX_BYTES  (QW_MBOX_WORDS * 4)

/* per-layer table entries (word offsets inside a layer's table row) */
#define QW_T_WQKV      0      /* 4 words: engine stream bases (16B index)            */
#define QW_T_WO        4
#define QW_T_WGU       8
#define QW_T_WD        12
#define QW_T_ANW       16     /* attn_norm weight (fp32[896])                        */
#define QW_T_QKVB      17     /* fused QKV bias (fp32[1152])                         */
#define QW_T_FNW       18     /* ffn_norm weight (fp32[896])                         */
#define QW_T_KC        19     /* K cache base, fp16 [cells][128]                     */
#define QW_T_VC        20     /* V cache base, fp16 [cells][128]                     */

#define QW_ST_OK       QW_MAGIC
#define QW_ST_BADDESC  0xE0000001u

#define QW_BLK_BYTES   34     /* ggml block_q8_0 */
#define QW_GROUP_BYTES 272    /* 8 blocks: 16 B scales + 8 x 32 B quants */

#endif /* QWEN_LAYOUT_H */
