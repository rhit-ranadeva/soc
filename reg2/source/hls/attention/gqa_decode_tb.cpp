#include "gqa_decode.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
constexpr unsigned elements = GQA_DIM * GQA_HEADS;
constexpr unsigned depth = GQA_MAX_CONTEXT * GQA_MAX_STRIDE;
float query[elements], output[elements];
float keys[GQA_MAX_CONTEXT][GQA_DIM], values[GQA_MAX_CONTEXT][GQA_DIM];
gqa_beat packed_keys[depth], packed_values[depth];

bool check(unsigned context, unsigned stride) {
    constexpr float scale = 1.0f / 128;
    constexpr uint16_t half_bits[] = {0, 0x0001, 0x3400, 0x3800, 0x3c00, 0x4400};
    constexpr float half_values[] = {0, 0x1p-24f, 0.25f, 0.5f, 1, 4};
    std::mt19937 random(context);
    for (float & item : query) {
        item = (int(random() % 257) - 128) / 32.0f;
    }
    for (unsigned i = 0; i < context; ++i) {
        for (unsigned j = 0; j < GQA_DIM; ++j) {
            const unsigned index = i * stride + j / 8;
            const unsigned bit = (j % 8) * 16;
            const unsigned a = random() % 6, b = random() % 6;
            const bool ka = (random() & 1) != 0, vb = (random() & 1) != 0;
            packed_keys[index].range(bit + 15, bit) = half_bits[a] | (ka ? 0x8000 : 0);
            packed_values[index].range(bit + 15, bit) = half_bits[b] | (vb ? 0x8000 : 0);
            keys[i][j] = ka ? -half_values[a] : half_values[a];
            values[i][j] = vb ? -half_values[b] : half_values[b];
        }
    }
    uint32_t status = 0;
    gqa_decode(query, packed_keys, packed_values, output, context, stride, scale, status);
    if (status != 2) {
        return false;
    }
    float max_error = 0;
    for (unsigned h = 0; h < GQA_HEADS; ++h) {
        double logits[GQA_MAX_CONTEXT] = {};
        for (unsigned i = 0; i < context; ++i) {
            for (unsigned j = 0; j < GQA_DIM; ++j) {
                logits[i] += double(query[h * GQA_DIM + j]) * keys[i][j] * scale;
            }
        }
        const double maximum = *std::max_element(logits, logits + context);
        double total = 0;
        for (unsigned i = 0; i < context; ++i) {
            logits[i] = std::exp(logits[i] - maximum);
            total += logits[i];
        }
        for (unsigned j = 0; j < GQA_DIM; ++j) {
            double reference = 0;
            for (unsigned i = 0; i < context; ++i) {
                reference += values[i][j] * logits[i] / total;
            }
            const float actual = output[h * GQA_DIM + j];
            if (!std::isfinite(actual) || std::abs(actual - reference) > 5e-5) {
                std::fprintf(stderr, "context=%u head=%u lane=%u actual=%g reference=%g\n",
                             context, h, j, actual, reference);
                return false;
            }
            max_error = std::max(max_error, float(std::abs(actual - reference)));
        }
    }
    std::printf("context=%u stride=%u max_abs_error=%g\n", context, stride, max_error);
    return true;
}
}

int main() {
    if (!check(1, 16) || !check(17, 32) || !check(164, 64) || !check(192, 16)) {
        return 1;
    }
    uint32_t status = 0;
    gqa_decode(query, packed_keys, packed_values, output, 257, 16, 0.125f, status);
    return status == 6 ? 0 : 1;
}
