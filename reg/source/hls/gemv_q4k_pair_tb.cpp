#include "gemv_q4k_pair.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

void put(q4k_beat *words, unsigned byte, uint8_t value) {
    const unsigned bit = 8 * (byte & 15);
    words[byte >> 4].range(bit + 7, bit) = value;
}

void put16(q4k_beat *words, unsigned byte, uint16_t value) {
    put(words, byte, value & 255);
    put(words, byte + 1, value >> 8);
}

void put32(q4k_beat *words, unsigned byte, float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    put16(words, byte, bits & 65535);
    put16(words, byte + 2, bits >> 16);
}

float unpack(q4k_result value, unsigned vector) {
    const ap_uint<32> packed = value.range(32 * vector + 31, 32 * vector);
    const uint32_t bits = packed.to_uint();
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool check(unsigned blocks, unsigned r0, unsigned r1, unsigned vectors, unsigned seed) {
    const unsigned rows[] = {r0, r1};
    q4k_beat weights[2][Q4K_TEST_WEIGHTS] = {};
    q4k_beat activation[Q4K_TEST_ACTIVATION] = {};
    q4k_result output[2][Q4K_TEST_ROWS] = {};
    int y[2][16][256] = {};
    float ys[2][16] = {};
    float expected[2][Q4K_TEST_ROWS][2] = {};
    std::mt19937 gen(seed);
    for (auto & engine : output) {
        for (auto & row : engine) {
            row = 0;
        }
    }
    for (unsigned v = 0; v < vectors; ++v) {
        for (unsigned b = 0; b < blocks; ++b) {
            const unsigned offset = Q4K_ACTIVATION_BYTES * (v * blocks + b);
            ys[v][b] = v == 0 ? 0.0625f : -0.125f;
            put32(activation, offset, ys[v][b]);
            for (unsigned group = 0; group < 16; ++group) {
                int sum = 0;
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const unsigned k = 16 * group + lane;
                    const int value = seed == 0 ? -128 : int(gen() % 256) - 128;
                    y[v][b][k] = value;
                    sum += value;
                    put(activation, offset + 4 + k, static_cast<uint8_t>(value));
                }
                put16(activation, offset + 260 + 2 * group, static_cast<uint16_t>(sum));
            }
        }
    }
    for (unsigned engine = 0; engine < 2; ++engine) {
        for (unsigned row = 0; row < rows[engine]; ++row) {
            for (unsigned b = 0; b < blocks; ++b) {
                const unsigned offset = Q4K_WEIGHT_BYTES * (row * blocks + b);
                const bool negative = (b & 1) != 0;
                const float d = negative ? -0.5f : 0.25f;
                const float min = 0.125f;
                put16(weights[engine], offset, negative ? 0xb800 : 0x3400);
                put16(weights[engine], offset + 2, 0x3000);
                unsigned s[8], m[8];
                for (unsigned g = 0; g < 8; ++g) {
                    s[g] = seed == 0 ? 63 : gen() % 64;
                    m[g] = seed == 0 ? 63 : gen() % 64;
                }
                for (unsigned i = 0; i < 4; ++i) {
                    put(weights[engine], offset + 4 + i, s[i] | ((s[i + 4] >> 4) << 6));
                    put(weights[engine], offset + 8 + i, m[i] | ((m[i + 4] >> 4) << 6));
                    put(weights[engine], offset + 12 + i, (s[i + 4] & 15) | ((m[i + 4] & 15) << 4));
                }
                for (unsigned pair = 0; pair < 4; ++pair) {
                    for (unsigned i = 0; i < 32; ++i) {
                        const unsigned value = seed == 0 ? 255 : gen() % 256;
                        put(weights[engine], offset + 16 + 32 * pair + i, value);
                        for (unsigned half = 0; half < 2; ++half) {
                            const unsigned g = 2 * pair + half;
                            const float w = d * s[g] * ((value >> (4 * half)) & 15) - min * m[g];
                            for (unsigned v = 0; v < vectors; ++v) {
                                expected[engine][row][v] += w * (ys[v][b] * y[v][b][32 * g + i]);
                            }
                        }
                    }
                }
            }
        }
    }
    uint32_t status = 0;
#ifdef Q4K_PAGED_TEST
    q4k_beat paged[2][Q4K_SG_TEST_WEIGHTS];
    ap_uint<64> pages[2][Q4K_SG_TEST_PAGES];
    const unsigned offsets[2] = {
        seed % 3 == 1 ? Q4K_LINEAR_WEIGHT_FLAG : (seed & 1 ? 4080u : 8208u),
        seed % 3 == 2 ? Q4K_LINEAR_WEIGHT_FLAG : (seed & 1 ? 8192u : 4064u),
    };
    for (unsigned engine = 0; engine < 2; ++engine) {
        for (unsigned page = 0; page < Q4K_SG_TEST_PAGES; ++page) {
            pages[engine][page] = ((page * 5 + engine + 3) % Q4K_SG_TEST_PAGES) * 4096;
        }
        for (unsigned i = 0; i < 9 * blocks * rows[engine]; ++i) {
            if (offsets[engine] == Q4K_LINEAR_WEIGHT_FLAG) {
                paged[engine][i] = weights[engine][i];
            } else {
                const unsigned logical = offsets[engine] / 16 + i;
                const unsigned base = pages[engine][logical / 256].to_uint() / 16;
                paged[engine][base + logical % 256] = weights[engine][i];
            }
        }
    }
    gemv_q4k_sg_pair(paged[0], paged[1], pages[0], pages[1], activation,
                     output[0], output[1], offsets[0], offsets[1], blocks,
                     r0, r1, vectors, status);
#else
    gemv_q4k_pair(weights[0], weights[1], activation, output[0], output[1],
                  blocks, r0, r1, vectors, status);
#endif
    if (status != 2) {
        return false;
    }
    for (unsigned e = 0; e < 2; ++e) {
        for (unsigned r = 0; r < Q4K_TEST_ROWS; ++r) {
            for (unsigned v = 0; v < 2; ++v) {
                const float want = expected[e][r][v], have = unpack(output[e][r], v);
                if (!std::isfinite(have) || std::fabs(have - want) > 0.125f + std::fabs(want) * 3e-6f) {
                    std::printf("seed=%u e=%u row=%u lane=%u got=%g want=%g\n",
                                seed, e, r, v, have, want);
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

int main() {
    bool ok = check(1, 1, 1, 2, 0);
#ifdef Q4K_PAGED_TEST
    static q4k_beat weights[Q4K_SG_TEST_WEIGHTS], activation[584];
    static ap_uint<64> pages[Q4K_SG_TEST_PAGES];
    static q4k_result out[16];
    uint32_t status = 0;
    gemv_q4k_sg_pair(weights, weights, pages, pages, activation,
                     out, out, 0, 0, 0, 0, 0, Q4K_LINEAR_QUERY, status);
    ok &= status == Q4K_LINEAR_QUERY;
#endif
    for (unsigned n = 1; n <= 12; ++n) {
        ok &= check(n, 16, 7, 2, n);
        ok &= check(n, 0, 9, 1, n + 100);
    }
    ok &= check(16, 7, 0, 2, 205);
    if (ok) {
        std::puts("Q4_K/Q8_K pair accepted all 26 transactions.");
    }
    return ok ? 0 : 1;
}
