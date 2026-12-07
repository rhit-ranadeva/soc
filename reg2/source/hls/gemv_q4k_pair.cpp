#include "gemv_q4k_pair.h"

#include <cstring>
#include <hls_stream.h>

namespace {

using q8_values = ap_uint<256>;

struct q4_block {
    q4k_beat header;
    ap_uint<1024> quants;
};

struct Activation {
    q8_values quants;
    float scale;
    ap_int<17> sum;
};

struct Result {
    float a;
    float b;
};

float half_to_float(ap_uint<16> h) {
#pragma HLS INLINE
    const uint32_t half = h.to_uint();
    const uint32_t sign = (half & 0x8000) << 16;
    const uint32_t exponent = (half >> 10) & 31;
    uint32_t mantissa = half & 1023;
    uint32_t bits = sign;
    if (exponent != 0) {
        bits |= ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13);
    } else if (mantissa != 0) {
        uint32_t leading = 0;
        for (unsigned i = 0; i < 10; ++i) {
#pragma HLS UNROLL
            if (mantissa & (1U << i)) {
                leading = i;
            }
        }
        mantissa <<= 10 - leading;
        bits |= ((leading + 103) << 23) | ((mantissa & 1023) << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t float_bits(float value) {
#pragma HLS INLINE
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(ap_uint<32> raw) {
#pragma HLS INLINE
    const uint32_t bits = raw.to_uint();
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void load_activation(const q4k_beat *source, unsigned blocks, unsigned vectors,
                     Activation *a0, Activation *b0, Activation *a1, Activation *b1) {
    q4k_beat cache[(2 * Q4K_MAX_BLOCKS * Q4K_ACTIVATION_BYTES + 15) / 16];
#pragma HLS BIND_STORAGE variable=cache type=ram_2p impl=bram latency=2
    const unsigned beats = (vectors * blocks * Q4K_ACTIVATION_BYTES + 15) / 16;
    for (unsigned i = 0; i < beats; ++i) {
#pragma HLS PIPELINE II=1
        cache[i] = source[i];
    }
    for (unsigned vector = 0; vector < vectors; ++vector) {
        for (unsigned block = 0; block < blocks; ++block) {
            const unsigned offset = Q4K_ACTIVATION_BYTES * (vector * blocks + block);
            const auto scale_word = cache[offset >> 4];
            const ap_uint<32> scale_bits = scale_word >> ((offset & 15) * 8);
            const float scale = bits_float(scale_bits);
            for (unsigned group = 0; group < 8; ++group) {
                const unsigned q = offset + 4 + group * 32;
                ap_uint<384> window;
                window.range(127, 0) = cache[q >> 4];
                window.range(255, 128) = cache[(q >> 4) + 1];
                window.range(383, 256) = cache[(q >> 4) + 2];
                const ap_uint<256> quants = window >> ((q & 15) * 8);
                const unsigned s = offset + 260 + group * 4;
                const ap_uint<32> sums = cache[s >> 4] >> ((s & 15) * 8);
                const ap_int<16> u = sums.range(15, 0);
                const ap_int<16> v = sums.range(31, 16);
                const Activation value = {
                    quants, scale, ap_int<17>(u) + v
                };
                const unsigned index = 8 * block + group;
                if (vector == 0) {
                    a0[index] = value;
                    a1[index] = value;
                } else {
                    b0[index] = value;
                    b1[index] = value;
                }
            }
        }
    }
}

#ifdef Q4K_PREFETCH_PAGE_ADDRESSES
void fetch_page_addresses(const ap_uint<64> *pages, unsigned first, unsigned count,
                          hls::stream<uint64_t> &out) {
#pragma HLS INLINE off
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
        out.write(pages[first + i].to_uint64() >> 4);
    }
}

void read_page_bursts(const q4k_beat *weights, hls::stream<uint64_t> &addresses,
                      unsigned skip, unsigned remaining, hls::stream<q4k_beat> &out) {
#pragma HLS INLINE off
    while (remaining != 0) {
        const uint64_t base = addresses.read();
        const unsigned count = remaining < 256 - skip ? remaining : 256 - skip;
        for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
            out.write(weights[base + skip + i]);
        }
        remaining -= count;
        skip = 0;
    }
}

void prefetch_paged_weights(const q4k_beat *weights, const ap_uint<64> *pages,
                            unsigned offset, unsigned beats, hls::stream<q4k_beat> &out) {
#pragma HLS INLINE off
    const unsigned skip = (offset >> 4) & 255;
    const unsigned count = beats ? (skip + beats + 255) >> 8 : 0;
    hls::stream<uint64_t> addresses;
#pragma HLS STREAM variable=addresses depth=32
#pragma HLS DATAFLOW
    fetch_page_addresses(pages, offset >> 12, count, addresses);
    read_page_bursts(weights, addresses, skip, beats, out);
}
#endif

template<bool Paged>
void fetch_weights(const q4k_beat *weights, const ap_uint<64> *pages, unsigned offset,
                   unsigned beats, hls::stream<q4k_beat> &out) {
#pragma HLS INLINE off
    if (Paged && !(offset & Q4K_LINEAR_WEIGHT_FLAG)) {
        offset &= ~Q4K_PACKED_Q3_FLAG;
#ifdef Q4K_PREFETCH_PAGE_ADDRESSES
        prefetch_paged_weights(weights, pages, offset, beats, out);
#else
        unsigned remaining = beats;
        unsigned page = offset >> 12;
        unsigned skip = (offset >> 4) & 255;
        while (remaining != 0) {
            const uint64_t base = pages[page++].to_uint64() >> 4;
            const unsigned available = 256 - skip;
            const unsigned count = remaining < available ? remaining : available;
            for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
                out.write(weights[base + skip + i]);
            }
            remaining -= count;
            skip = 0;
        }
#endif
        return;
    }
    for (unsigned i = 0; i < beats; ++i) {
#pragma HLS PIPELINE II=1
        out.write(weights[i]);
    }
}

void frame_weights(hls::stream<q4k_beat> &in, unsigned beats, unsigned block_beats, hls::stream<q4_block> &out) {
#pragma HLS INLINE off
    q4_block block = {};
    unsigned phase = 0;
    for (unsigned i = 0; i < beats; ++i) {
#pragma HLS PIPELINE II=1
        const auto beat = in.read();
        if (phase == 0) {
            block.header = beat;
        } else {
            block.quants >>= 128;
            block.quants.range(1023, 896) = beat;
        }
        if (++phase == block_beats) {
            out.write(block);
            phase = 0;
        }
    }
}

struct ScaleMin {
    ap_uint<6> scale;
    ap_uint<6> minimum;
};

ScaleMin unpack_scale(ap_uint<96> packed, unsigned group) {
#pragma HLS INLINE
    const unsigned i = group & 3;
    const ap_uint<8> low = packed.range(8 * i + 7, 8 * i);
    const ap_uint<8> high = packed.range(8 * i + 39, 8 * i + 32);
    if (group < 4) {
        return {ap_uint<6>(low), ap_uint<6>(high)};
    }
    const ap_uint<8> extra = packed.range(8 * i + 71, 8 * i + 64);
    return {ap_uint<6>((extra & 15) | ((low >> 6) << 4)),
            ap_uint<6>((extra >> 4) | ((high >> 6) << 4))};
}

ap_uint<256> quant_group(q4_block block, unsigned group) {
#pragma HLS INLINE
    ap_uint<256> bytes;
    switch (group >> 1) {
        case 0: bytes = block.quants.range(255, 0); break;
        case 1: bytes = block.quants.range(511, 256); break;
        case 2: bytes = block.quants.range(767, 512); break;
        default: bytes = block.quants.range(1023, 768); break;
    }
    return (group & 1) ? bytes >> 4 : bytes;
}

struct DotPair {
    int lo, hi;
};

ap_uint<896> q3_bits(const q4_block & block) {
#pragma HLS INLINE
    ap_uint<896> packed;
    packed.range(127, 0) = block.header;
    packed.range(895, 128) = block.quants.range(1023, 256);
    return packed;
}

int q3_scale(const ap_uint<896> & packed, unsigned group) {
#pragma HLS INLINE
    const unsigned lo = 8 * (96 + (group & 7)) + 4 * (group >> 3);
    const unsigned hi = 8 * (104 + (group & 3)) + 2 * (group >> 2);
    return int(ap_uint<4>(packed.range(lo + 3, lo))) +
        16 * int(ap_uint<2>(packed.range(hi + 1, hi))) - 32;
}

ap_uint<256> q3_group(const ap_uint<896> & packed, unsigned group) {
#pragma HLS INLINE
    const ap_uint<256> low = ((group & 4) ? packed.range(767, 512) : packed.range(511, 256));
    const ap_uint<256> high = packed.range(255, 0);
    const ap_uint<256> quant = low >> ((group & 3) * 2);
    const ap_uint<256> mask = high >> group;
    ap_uint<256> result = 0;
    for (unsigned i = 0; i < 32; ++i) {
#pragma HLS UNROLL
        const ap_uint<2> q = quant.range(i * 8 + 1, i * 8);
        const ap_int<4> w = ap_int<4>(q) - (mask[i * 8] ? 0 : 4);
        result.range(i * 8 + 3, i * 8) = w;
    }
    return result;
}

DotPair integer_dot(ap_uint<256> weights, q8_values activations, bool signed_weights) {
#pragma HLS INLINE
    ap_int<16> sums[8];
#pragma HLS ARRAY_PARTITION variable=sums complete
    for (unsigned i = 0; i < 8; ++i) {
#pragma HLS UNROLL
        ap_int<13> products[4];
#pragma HLS ARRAY_PARTITION variable=products complete
        for (unsigned j = 0; j < 4; ++j) {
#pragma HLS UNROLL
            const unsigned lane = 4 * i + j;
            const ap_uint<4> nibble = weights.range(8 * lane + 3, 8 * lane);
            const ap_int<5> x = signed_weights ? ap_int<5>(ap_int<4>(nibble)) : ap_int<5>(nibble);
            const ap_int<8> y = activations.range(8 * lane + 7, 8 * lane);
            products[j] = x * y;
        }
        sums[i] = (ap_int<16>(products[0]) + products[1]) +
                  (ap_int<16>(products[2]) + products[3]);
    }
    const int p0 = sums[0].to_int() + sums[1].to_int();
    const int p1 = sums[2].to_int() + sums[3].to_int();
    const int p2 = sums[4].to_int() + sums[5].to_int();
    const int p3 = sums[6].to_int() + sums[7].to_int();
    return {p0 + p1, p2 + p3};
}

struct Terms {
    int dot_a, min_a, dot_b, min_b;
    float act_a, act_b;
    ap_uint<16> d, dmin;
};

void dot_blocks(hls::stream<q4_block> &weights, const Activation *a,
                const Activation *b, unsigned blocks, unsigned total, bool two, bool q3,
                hls::stream<Terms> &out) {
#pragma HLS INLINE off
    q4_block w = {};
    unsigned group = 0, block = 0;
    int dot_a = 0, min_a = 0, dot_b = 0, min_b = 0;
    for (unsigned i = 0; i < 8 * total; ++i) {
#pragma HLS PIPELINE II=1
        if (group == 0) {
            w = weights.read();
        }
        const unsigned index = 8 * block + group;
        const auto packed = q3_bits(w);
        const auto q = q3 ? q3_group(packed, group) : quant_group(w, group);
        const auto s = unpack_scale(w.header.range(127, 32), group);
        const int lo = q3 ? q3_scale(packed, group * 2) : s.scale.to_int();
        const int hi = q3 ? q3_scale(packed, group * 2 + 1) : s.scale.to_int();
        const int minimum = q3 ? 0 : s.minimum.to_int();
        const auto x = a[index];
        const DotPair ax = integer_dot(q, x.quants, q3);
        dot_a = (group == 0 ? 0 : dot_a) + lo * ax.lo + hi * ax.hi;
        min_a = (group == 0 ? 0 : min_a) + minimum * x.sum.to_int();
        float scale_b = 0;
        if (two) {
            const auto y = b[index];
            const DotPair by = integer_dot(q, y.quants, q3);
            dot_b = (group == 0 ? 0 : dot_b) + lo * by.lo + hi * by.hi;
            min_b = (group == 0 ? 0 : min_b) + minimum * y.sum.to_int();
            scale_b = y.scale;
        }
        if (group == 7) {
            out.write({dot_a, min_a, dot_b, min_b, x.scale, scale_b,
                       q3 ? ap_uint<16>(packed.range(879, 864)) : ap_uint<16>(w.header.range(15, 0)),
                       q3 ? ap_uint<16>(0) : ap_uint<16>(w.header.range(31, 16))});
            block = block + 1 == blocks ? 0 : block + 1;
        }
        group = (group + 1) & 7;
    }
}

void scale_blocks(hls::stream<Terms> &in, unsigned total, hls::stream<Result> &out) {
#pragma HLS INLINE off
    for (unsigned i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=1
        const Terms t = in.read();
        const float d = half_to_float(t.d);
        const float dmin = half_to_float(t.dmin);
        out.write({(d * t.act_a) * t.dot_a - (dmin * t.act_a) * t.min_a,
                   (d * t.act_b) * t.dot_b - (dmin * t.act_b) * t.min_b});
    }
}

void reduce_rows(hls::stream<Result> &in, unsigned blocks, unsigned total,
                 hls::stream<Result> &out) {
#pragma HLS INLINE off
    constexpr unsigned lanes = 8;
    float sum_a[lanes] = {};
    float sum_b[lanes] = {};
#pragma HLS ARRAY_PARTITION variable=sum_a complete
#pragma HLS ARRAY_PARTITION variable=sum_b complete
    unsigned block = 0;
    for (unsigned i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=1
        const Result value = in.read();
        const float next_a = value.a + (block < lanes ? 0.0f : sum_a[lanes - 1]);
        const float next_b = value.b + (block < lanes ? 0.0f : sum_b[lanes - 1]);
        for (unsigned j = lanes - 1; j > 0; --j) {
#pragma HLS UNROLL
            sum_a[j] = block == 0 ? 0.0f : sum_a[j - 1];
            sum_b[j] = block == 0 ? 0.0f : sum_b[j - 1];
        }
        sum_a[0] = next_a;
        sum_b[0] = next_b;
        if (++block == blocks) {
            out.write({((sum_a[0] + sum_a[1]) + (sum_a[2] + sum_a[3])) +
                       ((sum_a[4] + sum_a[5]) + (sum_a[6] + sum_a[7])),
                       ((sum_b[0] + sum_b[1]) + (sum_b[2] + sum_b[3])) +
                       ((sum_b[4] + sum_b[5]) + (sum_b[6] + sum_b[7]))});
            block = 0;
        }
    }
}

void store_rows(hls::stream<Result> &in, unsigned rows, q4k_result *output) {
#pragma HLS INLINE off
    for (unsigned i = 0; i < rows; ++i) {
#pragma HLS PIPELINE II=1
        const Result value = in.read();
        q4k_result packed;
        packed.range(31, 0) = float_bits(value.a);
        packed.range(63, 32) = float_bits(value.b);
        output[i] = packed;
    }
}

template<bool Paged>
void engine(const q4k_beat *weights, const ap_uint<64> *pages, unsigned offset,
            const Activation *a, const Activation *b, q4k_result *output,
            unsigned blocks, unsigned rows, bool two) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<q4k_beat> beats;
    hls::stream<q4_block> records;
    hls::stream<Terms> integer_terms;
    hls::stream<Result> contributions, sums;
#pragma HLS STREAM variable=beats depth=128
#pragma HLS BIND_STORAGE variable=beats type=fifo impl=bram
#pragma HLS STREAM variable=records depth=16
#pragma HLS STREAM variable=integer_terms depth=16
#pragma HLS STREAM variable=contributions depth=16
#pragma HLS STREAM variable=sums depth=16
    const unsigned total = blocks * rows;
    const bool q3 = Paged && (offset & Q4K_PACKED_Q3_FLAG);
    const unsigned block_beats = q3 ? 7 : 9;
    const unsigned count = total * block_beats;
    fetch_weights<Paged>(weights, pages, offset, count, beats);
    frame_weights(beats, count, block_beats, records);
    dot_blocks(records, a, b, blocks, total, two, q3, integer_terms);
    scale_blocks(integer_terms, total, contributions);
    reduce_rows(contributions, blocks, total, sums);
    store_rows(sums, rows, output);
}

template<bool Paged>
void run_engines(const q4k_beat *weights0, const q4k_beat *weights1,
                 const ap_uint<64> *pages0, const ap_uint<64> *pages1,
                 unsigned offset0, unsigned offset1,
                 const Activation *a0, const Activation *b0,
                 const Activation *a1, const Activation *b1, q4k_result *output0,
                 q4k_result *output1, unsigned blocks, unsigned rows0,
                 unsigned rows1, bool two) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    engine<Paged>(weights0, pages0, offset0, a0, b0, output0, blocks, rows0, two);
    engine<Paged>(weights1, pages1, offset1, a1, b1, output1, blocks, rows1, two);
}
template<bool Paged>
void launch(const q4k_beat *weights0, const q4k_beat *weights1,
            const ap_uint<64> *pages0, const ap_uint<64> *pages1,
            unsigned offset0, unsigned offset1, const q4k_beat *activation,
            q4k_result *output0, q4k_result *output1, unsigned blocks,
            unsigned rows0, unsigned rows1, unsigned vectors, uint32_t &status) {
#pragma HLS INLINE
    if (blocks == 0 || blocks > Q4K_MAX_BLOCKS || rows0 > Q4K_MAX_ROWS ||
        rows1 > Q4K_MAX_ROWS || (vectors != 1 && vectors != 2) || ((offset0 | offset1) & 15)) {
        status = 6;
        return;
    }
    if (rows0 != 0 || rows1 != 0) {
        Activation a0[Q4K_MAX_BLOCKS * 8], b0[Q4K_MAX_BLOCKS * 8];
        Activation a1[Q4K_MAX_BLOCKS * 8], b1[Q4K_MAX_BLOCKS * 8];
#pragma HLS BIND_STORAGE variable=a0 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=b0 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=a1 type=ram_2p impl=bram latency=2
#pragma HLS BIND_STORAGE variable=b1 type=ram_2p impl=bram latency=2
        load_activation(activation, blocks, vectors, a0, b0, a1, b1);
        run_engines<Paged>(weights0, weights1, pages0, pages1, offset0, offset1,
                           a0, b0, a1, b1, output0, output1, blocks, rows0,
                           rows1, vectors == 2);
    }
    status = 2;
}

} // namespace

extern "C" void gemv_q4k_pair(const q4k_beat *weights0, const q4k_beat *weights1,
                             const q4k_beat *activation, q4k_result *output0,
                             q4k_result *output1, uint32_t blocks, uint32_t rows0,
                             uint32_t rows1, uint32_t vectors, uint32_t &status) {
#pragma HLS INTERFACE m_axi port=weights0 offset=slave bundle=weights0_ddr depth=1728 max_read_burst_length=256 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=weights1 offset=slave bundle=weights1_ddr depth=1728 max_read_burst_length=256 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=activation offset=slave bundle=activation_ddr depth=584 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=output0 offset=slave bundle=output0_ddr depth=16 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=output1 offset=slave bundle=output1_ddr depth=16 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=weights0 bundle=control
#pragma HLS INTERFACE s_axilite port=weights1 bundle=control
#pragma HLS INTERFACE s_axilite port=activation bundle=control
#pragma HLS INTERFACE s_axilite port=output0 bundle=control
#pragma HLS INTERFACE s_axilite port=output1 bundle=control
#pragma HLS INTERFACE s_axilite port=blocks bundle=control
#pragma HLS INTERFACE s_axilite port=rows0 bundle=control
#pragma HLS INTERFACE s_axilite port=rows1 bundle=control
#pragma HLS INTERFACE s_axilite port=vectors bundle=control
#pragma HLS INTERFACE s_axilite port=status bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    launch<false>(weights0, weights1, nullptr, nullptr, 0, 0, activation, output0,
                  output1, blocks, rows0, rows1, vectors, status);
}

extern "C" void gemv_q4k_sg_pair(const q4k_beat *weights0, const q4k_beat *weights1,
                                const ap_uint<64> *pages0, const ap_uint<64> *pages1,
                                const q4k_beat *activation, q4k_result *output0,
                                q4k_result *output1, uint32_t offset0, uint32_t offset1,
                                uint32_t blocks, uint32_t rows0, uint32_t rows1,
                                uint32_t vectors, uint32_t &status) {
#pragma HLS INTERFACE m_axi port=weights0 offset=slave bundle=weights0_ddr depth=3072 max_read_burst_length=256 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=weights1 offset=slave bundle=weights1_ddr depth=3072 max_read_burst_length=256 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=pages0 offset=slave bundle=pages0_ddr depth=12 max_read_burst_length=16 num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=pages1 offset=slave bundle=pages1_ddr depth=12 max_read_burst_length=16 num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=activation offset=slave bundle=activation_ddr depth=584 max_read_burst_length=64 num_read_outstanding=8
#pragma HLS INTERFACE m_axi port=output0 offset=slave bundle=output0_ddr depth=16 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=output1 offset=slave bundle=output1_ddr depth=16 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE s_axilite port=weights0 bundle=control
#pragma HLS INTERFACE s_axilite port=weights1 bundle=control
#pragma HLS INTERFACE s_axilite port=pages0 bundle=control
#pragma HLS INTERFACE s_axilite port=pages1 bundle=control
#pragma HLS INTERFACE s_axilite port=activation bundle=control
#pragma HLS INTERFACE s_axilite port=output0 bundle=control
#pragma HLS INTERFACE s_axilite port=output1 bundle=control
#pragma HLS INTERFACE s_axilite port=offset0 bundle=control
#pragma HLS INTERFACE s_axilite port=offset1 bundle=control
#pragma HLS INTERFACE s_axilite port=blocks bundle=control
#pragma HLS INTERFACE s_axilite port=rows0 bundle=control
#pragma HLS INTERFACE s_axilite port=rows1 bundle=control
#pragma HLS INTERFACE s_axilite port=vectors bundle=control
#pragma HLS INTERFACE s_axilite port=status bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    if (blocks == 0 && rows0 == 0 && rows1 == 0 && vectors == Q4K_LINEAR_QUERY) {
        status = Q4K_LINEAR_QUERY;
        return;
    }
    if (blocks == 0 && rows0 == 0 && rows1 == 0 && vectors == Q4K_MIXED_QUERY) {
        status = Q4K_MIXED_QUERY;
        return;
    }
    launch<true>(weights0, weights1, pages0, pages1, offset0, offset1, activation,
                 output0, output1, blocks, rows0, rows1, vectors, status);
}
