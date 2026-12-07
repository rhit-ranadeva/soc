#pragma once

#include <ap_int.h>
#include <stdint.h>

constexpr unsigned GQA_DIM = 128;
constexpr unsigned GQA_HEADS = 4;
constexpr unsigned GQA_MAX_CONTEXT = 256;
constexpr unsigned GQA_ROW_BEATS = GQA_DIM / 8;
constexpr unsigned GQA_MAX_STRIDE = 64;

using gqa_beat = ap_uint<128>;

extern "C" void gqa_decode(const float *query, const gqa_beat *key, const gqa_beat *value,
                           float *output, unsigned kv_tokens, unsigned stride, float scale,
                           uint32_t &status);
