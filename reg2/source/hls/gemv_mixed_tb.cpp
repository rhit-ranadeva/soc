#define main check_q4_cases
#include "gemv_q4k_pair_tb.cpp"
#undef main

static bool check_q3(bool linear, unsigned vectors) {
    constexpr unsigned blocks = 4, rows = 5, stride = 112;
    static q4k_beat weights[2][Q4K_SG_TEST_WEIGHTS], activation[584];
    static ap_uint<64> pages[2][Q4K_SG_TEST_PAGES];
    static q4k_result out[2][16];
    constexpr unsigned start = 4080;
    float expected[2][rows][2] = {};
    int activation_q[2][blocks][256];
    std::mt19937 rng(vectors + linear * 10);
    for (unsigned v = 0; v < vectors; ++v) {
        for (unsigned b = 0; b < blocks; ++b) {
            const unsigned base = Q4K_ACTIVATION_BYTES * (v * blocks + b);
            put32(activation, base, 0.0625f);
            for (unsigned g = 0; g < 16; ++g) {
                int sum = 0;
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const unsigned i = g * 16 + lane;
                    const int q = int(rng() % 256) - 128;
                    activation_q[v][b][i] = q;
                    put(activation, base + 4 + i, static_cast<uint8_t>(q));
                    sum += q;
                }
                put16(activation, base + 260 + 2 * g, static_cast<uint16_t>(sum));
            }
        }
    }

    for (unsigned engine = 0; engine < 2; ++engine) {
        for (unsigned i = 0; i < Q4K_SG_TEST_PAGES; ++i) {
            pages[engine][i] = ((i * 5 + 3 + engine) % Q4K_SG_TEST_PAGES) * 4096;
        }
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned b = 0; b < blocks; ++b) {
                uint8_t raw[stride] = {};
                for (unsigned j = 0; j < 108; ++j) {
                    raw[j] = rng() & 255;
                }
                raw[109] = 0x34;
                for (unsigned j = 0; j < stride; ++j) {
                    unsigned byte = stride * (row * blocks + b) + j;
                    if (!linear) {
                        byte += start;
                        byte = pages[engine][byte / 4096].to_uint() + byte % 4096;
                    }
                    put(weights[engine], byte, raw[j]);
                }
                for (unsigned i = 0; i < 256; ++i) {
                    const unsigned g = i / 16;
                    const unsigned section = i / 32;
                    const int scale_lo = (raw[96 + (g % 8)] >> (4 * (g / 8))) & 15;
                    const int scale_hi = (raw[104 + (g % 4)] >> (2 * (g / 4))) & 3;
                    const int scale = scale_lo + 16 * scale_hi - 32;
                    const int bit = (raw[i % 32] >> section) & 1;
                    const int packed = raw[32 + (i >= 128 ? 32 : 0) + i % 32];
                    const int q = ((packed >> (2 * (section % 4))) & 3) - (bit ? 0 : 4);
                    for (unsigned v = 0; v < vectors; ++v) {
                        expected[engine][row][v] += 0.25f * 0.0625f * scale * q * activation_q[v][b][i];
                    }
                }
            }
        }
    }
    const unsigned flags = Q4K_PACKED_Q3_FLAG | (linear ? Q4K_LINEAR_WEIGHT_FLAG : start);
    uint32_t status = 0;
    gemv_q4k_sg_pair(weights[0], weights[1], pages[0], pages[1], activation,
                     out[0], out[1], flags, flags, blocks, rows, rows, vectors, status);
    if (status != 2) {
        return false;
    }
    for (unsigned engine = 0; engine < 2; ++engine) {
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned v = 0; v < vectors; ++v) {
                const float actual = unpack(out[engine][row], v);
                if (actual != expected[engine][row][v]) {
                    std::fprintf(stderr, "Q3 linear=%d e=%u r=%u v=%u got=%g expected=%g\n",
                                 linear, engine, row, v, actual, expected[engine][row][v]);
                    return false;
                }
            }
        }
    }
    std::printf("Q3_K exact match with linear=%d vectors=%u\n", linear, vectors);
    return true;
}

int main() {
    static q4k_beat weights[Q4K_SG_TEST_WEIGHTS], activation[584];
    static ap_uint<64> pages[Q4K_SG_TEST_PAGES];
    static q4k_result out[16];
    uint32_t status = 0;
    gemv_q4k_sg_pair(weights, weights, pages, pages, activation,
                     out, out, 0, 0, 0, 0, 0, Q4K_MIXED_QUERY, status);
    if (status != Q4K_MIXED_QUERY) {
        return 1;
    }
    return check_q4_cases() == 0 && check_q3(false, 2) && check_q3(true, 1) &&
           check_q3(true, 2) ? 0 : 1;
}
