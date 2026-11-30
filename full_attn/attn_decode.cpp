#include "attn_decode.h"
#include <math.h>
#include <string.h>
#if defined(__SYNTHESIS__) || defined(ATTN_VITIS)
#include <hls_math.h>
#endif

static float unpack_half(uint16_t bits) {
#pragma HLS INLINE
    const uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 31u;
    const uint32_t fraction = bits & 1023u;
    if (exponent == 0) {
        const float subnormal = (float)fraction * 5.9604644775390625e-8f;
        return sign ? -subnormal : subnormal;
    }
    const uint32_t encoded = sign | ((exponent == 31 ? 255u : exponent + 112u) << 23)
                                  | (fraction << 13);
    float result;
    memcpy(&result, &encoded, sizeof(result));
    return result;
}

static float weight_exp(float x) {
#pragma HLS INLINE
#if defined(__SYNTHESIS__) || defined(ATTN_VITIS)
    return hls::expf(x);
#else
    return expf(x);
#endif
}

static float dot64(const float q[ATTN_DIM], const float k[ATTN_DIM]) {
#pragma HLS INLINE
    float partial[16];
#pragma HLS ARRAY_PARTITION variable=partial complete
    for (int i = 0; i < 16; ++i) {
#pragma HLS PIPELINE II=1
        const int j = 4*i;
        partial[i] = (q[j]*k[j] + q[j+1]*k[j+1]) + (q[j+2]*k[j+2] + q[j+3]*k[j+3]);
    }
    // Fixed balanced tree over 16 four-lane dot products.
    float a[8], b[4];
#pragma HLS ARRAY_PARTITION variable=a complete
#pragma HLS ARRAY_PARTITION variable=b complete
    for (int i = 0; i < 8; ++i) {
#pragma HLS UNROLL
        a[i] = partial[2*i] + partial[2*i+1];
    }
    for (int i = 0; i < 4; ++i) {
#pragma HLS UNROLL
        b[i] = a[2*i] + a[2*i+1];
    }
    return (b[0]+b[1]) + (b[2]+b[3]);
}

extern "C" void attn_decode(const float *q, const uint64_t *k, const uint64_t *v,
                            const float *bias, float *out, uint32_t tokens,
                            float scale, uint32_t *status) {
#pragma HLS INTERFACE m_axi port=q offset=slave bundle=gmem0 depth=896
#pragma HLS INTERFACE m_axi port=k offset=slave bundle=gmem0 depth=131072 max_read_burst_length=32
#pragma HLS INTERFACE m_axi port=v offset=slave bundle=gmem1 depth=131072 max_read_burst_length=32
#pragma HLS INTERFACE m_axi port=bias offset=slave bundle=gmem0 depth=4096
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem1 depth=896
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE s_axilite port=q      bundle=CTRL offset=0x10
#pragma HLS INTERFACE s_axilite port=k      bundle=CTRL offset=0x20
#pragma HLS INTERFACE s_axilite port=v      bundle=CTRL offset=0x30
#pragma HLS INTERFACE s_axilite port=bias   bundle=CTRL offset=0x40
#pragma HLS INTERFACE s_axilite port=out    bundle=CTRL offset=0x50
#pragma HLS INTERFACE s_axilite port=tokens bundle=CTRL offset=0x60
#pragma HLS INTERFACE s_axilite port=scale  bundle=CTRL offset=0x70
#pragma HLS INTERFACE s_axilite port=status bundle=CTRL offset=0x80
    if (tokens > ATTN_MAX_TOKENS) {
        *status = 0;
        return;
    }
    float query[ATTN_Q_HEADS][ATTN_DIM], acc[ATTN_Q_HEADS][ATTN_DIM];
#pragma HLS ARRAY_PARTITION variable=query cyclic factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=acc cyclic factor=4 dim=2
    float max_score[ATTN_Q_HEADS], sum[ATTN_Q_HEADS];
    for (int h = 0; h < ATTN_Q_HEADS; ++h) {
        max_score[h] = -INFINITY;
        sum[h] = 0;
        for (int d = 0; d < ATTN_DIM; ++d) {
#pragma HLS PIPELINE II=1
            query[h][d] = q[h*ATTN_DIM + d];
            acc[h][d] = 0;
        }
    }

    for (uint32_t t = 0; t < tokens; ++t) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=4096 avg=128
        const float b = bias[t];
        if (b == -INFINITY) continue;
        for (int g = 0; g < ATTN_KV_HEADS; ++g) {
            float key[ATTN_DIM], value[ATTN_DIM];
#pragma HLS ARRAY_PARTITION variable=key cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=value cyclic factor=4
            const unsigned base = (t*ATTN_KV_HEADS + g)*(ATTN_DIM/4);
            for (int i = 0; i < ATTN_DIM/4; ++i) {
#pragma HLS PIPELINE II=1
                const uint64_t kw = k[base + i], vw = v[base + i];
                for (int lane = 0; lane < 4; ++lane) {
#pragma HLS UNROLL
                    key[4*i+lane] = unpack_half((uint16_t)(kw >> (16*lane)));
                    value[4*i+lane] = unpack_half((uint16_t)(vw >> (16*lane)));
                }
            }
            for (int member = 0; member < ATTN_GROUP; ++member) {
                const int h = g*ATTN_GROUP + member;
                const float score = dot64(query[h], key)*scale + b;
                const bool higher = score > max_score[h];
                const float ratio = sum[h] == 0.0f ? 0.0f :
                        weight_exp(higher ? max_score[h] - score : score - max_score[h]);
                const float old_weight = higher ? ratio : 1.0f;
                const float new_weight = higher ? 1.0f : ratio;
                if (higher) max_score[h] = score;
                sum[h] = sum[h]*old_weight + new_weight;
                for (int i = 0; i < ATTN_DIM; i += 4) {
#pragma HLS PIPELINE II=1
                    for (int lane = 0; lane < 4; ++lane) {
#pragma HLS UNROLL
                        const int d = i + lane;
                        acc[h][d] = acc[h][d]*old_weight + value[d]*new_weight;
                    }
                }
            }
        }
    }
    for (int h = 0; h < ATTN_Q_HEADS; ++h) {
        const float norm = sum[h] > 0 ? 1.0f/sum[h] : 0.0f;
        for (int d = 0; d < ATTN_DIM; ++d) {
#pragma HLS PIPELINE II=1
            out[h*ATTN_DIM + d] = acc[h][d]*norm;
        }
    }
    *status = ATTN_SUCCESS;
}
