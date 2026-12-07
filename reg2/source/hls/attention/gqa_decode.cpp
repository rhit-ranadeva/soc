#include "gqa_decode.h"
#include <cstring>
#include <hls_math.h>
#include <hls_stream.h>
#include <limits>

namespace {
float half_to_float(ap_uint<16> h) {
#pragma HLS INLINE
    const uint32_t bits = h.to_uint();
    const uint32_t exponent = (bits >> 10) & 31;
    uint32_t mantissa = bits & 1023;
    uint32_t fp32 = (bits & 0x8000) << 16;
    if (exponent != 0) {
        fp32 |= ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13);
    } else if (mantissa != 0) {
        unsigned leading = 0;
        for (unsigned i = 0; i < 10; ++i) {
#pragma HLS UNROLL
            if (mantissa & (1u << i)) {
                leading = i;
            }
        }
        fp32 |= ((leading + 103) << 23) | (((mantissa << (10 - leading)) & 1023) << 13);
    }
    float value;
    std::memcpy(&value, &fp32, sizeof(value));
    return value;
}

constexpr unsigned lanes = 4;
constexpr unsigned chunks = GQA_DIM / lanes;
constexpr unsigned half_chunks = chunks / 2;
constexpr unsigned cache_beats = GQA_MAX_CONTEXT * GQA_ROW_BEATS;

void cache_rows(const gqa_beat *source, gqa_beat cache[cache_beats],
                unsigned tokens, unsigned stride) {
    for (unsigned token = 0; token < tokens; ++token) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
        for (unsigned beat = 0; beat < GQA_ROW_BEATS; ++beat) {
#pragma HLS PIPELINE II=1
            cache[token * GQA_ROW_BEATS + beat] = source[token * stride + beat];
        }
    }
}

ap_uint<64> cache_chunk(const gqa_beat cache[cache_beats], unsigned index) {
#pragma HLS INLINE
    const gqa_beat word = cache[index / 2];
    const ap_uint<64> low = word.range(63, 0);
    const ap_uint<64> high = word.range(127, 64);
    return index % 2 ? high : low;
}

void dot_chunks(const float query[GQA_DIM], const gqa_beat keys[cache_beats],
                unsigned tokens, hls::stream<float> &partials) {
    for (unsigned i = 0; i < tokens * chunks; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=32 max=8192
#pragma HLS PIPELINE II=1
        const auto key = cache_chunk(keys, i);
        const unsigned dim = (i % chunks) * lanes;
        float products[lanes];
#pragma HLS ARRAY_PARTITION variable=products complete
        for (unsigned lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
            products[lane] = query[dim + lane] * half_to_float(key.range(16 * lane + 15, 16 * lane));
        }
        partials.write((products[0] + products[1]) + (products[2] + products[3]));
    }
}

void pair_chunks(hls::stream<float> &partials, hls::stream<float> &paired, unsigned tokens) {
    float first[half_chunks];
#pragma HLS BIND_STORAGE variable=first type=RAM_2P impl=LUTRAM
    for (unsigned i = 0; i < tokens * chunks; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=32 max=8192
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=first type=inter direction=RAW dependent=true distance=16
        const unsigned index = i % chunks;
        const float term = partials.read();
        if (index < half_chunks) {
            first[index] = term;
        } else {
            paired.write(first[index - half_chunks] + term);
        }
    }
}

void reduce_rows(hls::stream<float> &paired, float logits[GQA_MAX_CONTEXT],
                 unsigned tokens, float scale) {
    for (unsigned token = 0; token < tokens; ++token) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
        float terms[half_chunks];
#pragma HLS ARRAY_PARTITION variable=terms complete
        for (unsigned j = 0; j < half_chunks; ++j) {
#pragma HLS PIPELINE II=1
            terms[j] = paired.read();
        }
        for (unsigned width = half_chunks / 2; width > 0; width >>= 1) {
#pragma HLS UNROLL
            for (unsigned j = 0; j < half_chunks / 2; ++j) {
#pragma HLS UNROLL
                if (j < width) {
                    terms[j] += terms[j + width];
                }
            }
        }
        logits[token] = terms[0] * scale;
    }
}

void score_head(const float query[GQA_DIM], const gqa_beat keys[cache_beats],
                float logits[GQA_MAX_CONTEXT], unsigned tokens, float scale) {
#pragma HLS DATAFLOW
    hls::stream<float> partials("key_partials");
    hls::stream<float> paired("key_pairs");
#pragma HLS STREAM variable=partials depth=64
#pragma HLS STREAM variable=paired depth=32
    dot_chunks(query, keys, tokens, partials);
    pair_chunks(partials, paired, tokens);
    reduce_rows(paired, logits, tokens, scale);
}

float softmax_numerators(const float logits[GQA_MAX_CONTEXT], float numerators[GQA_MAX_CONTEXT],
                         unsigned tokens) {
    float maximum = -std::numeric_limits<float>::infinity();
    for (unsigned i = 0; i < tokens; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
#pragma HLS PIPELINE II=1
        const float score = logits[i];
        maximum = score > maximum ? score : maximum;
    }
    for (unsigned i = 0; i < tokens; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
#pragma HLS PIPELINE II=1
        numerators[i] = hls::expf(logits[i] - maximum);
    }
    float denominator = 0;
    for (unsigned i = 0; i < tokens; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
        denominator += numerators[i];
    }
    return denominator;
}

void reduce_values(const gqa_beat values[cache_beats], const float numerators[GQA_MAX_CONTEXT],
                   unsigned tokens, float accumulator[GQA_DIM]) {
    for (unsigned i = 0; i < tokens * chunks; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=32 max=8192
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=accumulator type=inter direction=RAW dependent=true distance=32
        const auto value = cache_chunk(values, i);
        const unsigned dim = (i % chunks) * lanes;
        const float probability = numerators[i / chunks];
        for (unsigned lane = 0; lane < lanes; ++lane) {
#pragma HLS UNROLL
            const float product = probability * half_to_float(value.range(16 * lane + 15, 16 * lane));
            const float previous = i < chunks ? 0.0f : accumulator[dim + lane];
            accumulator[dim + lane] = previous + product;
        }
    }
}
}

extern "C" void gqa_decode(const float *query, const gqa_beat *key, const gqa_beat *value,
                           float *output, unsigned kv_tokens, unsigned stride, float scale,
                           uint32_t &status) {
#pragma HLS INTERFACE m_axi port=query offset=slave bundle=query_ddr depth=512
#pragma HLS INTERFACE m_axi port=key offset=slave bundle=key_ddr depth=16384 max_read_burst_length=16 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=value offset=slave bundle=value_ddr depth=16384 max_read_burst_length=16 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=result_ddr depth=512
#pragma HLS INTERFACE s_axilite port=query bundle=control
#pragma HLS INTERFACE s_axilite port=key bundle=control
#pragma HLS INTERFACE s_axilite port=value bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=kv_tokens bundle=control
#pragma HLS INTERFACE s_axilite port=stride bundle=control
#pragma HLS INTERFACE s_axilite port=scale bundle=control
#pragma HLS INTERFACE s_axilite port=status bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (kv_tokens == 0 || kv_tokens > GQA_MAX_CONTEXT || stride < GQA_ROW_BEATS ||
        stride > GQA_MAX_STRIDE) {
        status = 6;
        return;
    }
    gqa_beat keys[cache_beats], values[cache_beats];
#pragma HLS BIND_STORAGE variable=keys type=RAM_1P impl=BRAM
#pragma HLS BIND_STORAGE variable=values type=RAM_1P impl=BRAM
    cache_rows(key, keys, kv_tokens, stride);
    cache_rows(value, values, kv_tokens, stride);
    for (unsigned h = 0; h < GQA_HEADS; ++h) {
        float q[GQA_DIM], accumulator[GQA_DIM];
        float logits[GQA_MAX_CONTEXT], numerators[GQA_MAX_CONTEXT];
#pragma HLS ARRAY_PARTITION variable=q cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=accumulator cyclic factor=4
        for (unsigned d = 0; d < GQA_DIM; ++d) {
#pragma HLS PIPELINE II=1
            q[d] = query[h * GQA_DIM + d];
        }
        score_head(q, keys, logits, kv_tokens, scale);
        const float inverse = 1.0f / softmax_numerators(logits, numerators, kv_tokens);
        reduce_values(values, numerators, kv_tokens, accumulator);
        for (unsigned d = 0; d < GQA_DIM; ++d) {
#pragma HLS PIPELINE II=1
            output[h * GQA_DIM + d] = accumulator[d] * inverse;
        }
    }
    status = 2;
}

