// qwen_accel.cpp - whole-token Qwen2.5-0.5B Q8_0 accelerator (see qwen_accel.h)
//
// Structure (ZU3EG, target 250 MHz):
//   * ONE set of QW_NENG=4 weight engines, one AXI master each (gmem0..gmem3, one
//     per PS HP port), 256-beat bursts.  Per engine: fetch -> assemble (8-block
//     groups -> blocks, fp16 scale converted to fp32 here) -> compute (16 int8
//     MACs per cycle, 2 cycles per block) -> accum (8-deep shift register) ->
//     reduce.  One engine eats 16 B/cycle = the bus rate for 1 column; with B=2
//     columns each weight beat is reused twice.
//   * The engines feed ONE consumer (sink_all), mode chosen per call:
//     0 float results into res[], 1 logits to DDR, 2 gate/up -> SiLU*up -> hb[].
//   * ONE serial Q8_0 quantizer (quantize()) is used for every activation.
//   * Attention works on 128-bit beats with 8 fp32 lanes, two-pass softmax.
//   * Residual stream, activations and scores stay in BRAM.
//   * AXI masters: gmem0 (engine 0, K cache), gmem1 (engine 1, V cache),
//     gmem2 (engine 2, K rows written), gmem3 (engine 3, V rows written, logits),
//     gmem4 (mailbox).
#include "qwen_accel.h"
#include <hls_stream.h>
#include <hls_math.h>
#include <string.h>

#if QW_NENG != 4
#error "the engine array in this file is written for QW_NENG == 4"
#endif

typedef ap_uint<288>  blk_t;     // {fp32 scale [31:0], 32 x int8 [287:32]}
typedef ap_uint<256>  q_t;       // 32 x int8, byte i at bits 8i+7:8i
struct snap_t { float v[8]; };

// ------------------------------------------------------------------ helpers
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t wd(const beat_t &b, int i) { return b.range(32 * i + 31, 32 * i).to_uint(); }
static inline float bf(const beat_t &b, int i) { return u2f(wd(b, i)); }

// IEEE half -> float, exact including subnormals
static float h2f(ap_uint<16> h) {
#pragma HLS INLINE
    const uint32_t hv = h.to_uint();
    const uint32_t sign = (hv & 0x8000u) << 16;
    const uint32_t e = (hv >> 10) & 31u;
    const uint32_t m = hv & 1023u;
    uint32_t bits;
    if (e == 0) {
        uint32_t p = 0;
        for (int k = 0; k < 10; ++k) {
#pragma HLS UNROLL
            if ((m >> k) & 1u) p = (uint32_t)k;
        }
        const uint32_t mn = (m << (10u - p)) & 1023u;
        bits = (m == 0) ? sign : (sign | ((103u + p) << 23) | (mn << 13));
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    return u2f(bits);
}

// float -> IEEE half, round to nearest even (same as qw_f2h in qwen_ref.h)
static ap_uint<16> f2h(float f) {
#pragma HLS INLINE
    const uint32_t u = f2u(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xffu;
    uint32_t man = u & 0x7fffffu;
    const int32_t ex = (int32_t)exp - 127 + 15;
    uint32_t h;
    if (exp == 255) {
        h = sign | 0x7c00u | (man ? (0x200u | (man >> 13)) : 0u);
    } else if (ex >= 31) {
        h = sign | 0x7c00u;
    } else if (ex <= 0) {
        if (ex < -10) {
            h = sign;
        } else {
            man |= 0x800000u;
            const uint32_t shift = (uint32_t)(14 - ex);
            uint32_t r = man >> shift;
            const uint32_t rem = man & ((1u << shift) - 1u);
            const uint32_t half = 1u << (shift - 1);
            if (rem > half || (rem == half && (r & 1u))) ++r;
            h = sign | r;
        }
    } else {
        uint32_t r = ((uint32_t)ex << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
        h = sign | r;
    }
    return (ap_uint<16>)h;
}

static inline float rne(float v) {
#pragma HLS INLINE
    const float t = v + 12582912.0f;
    return t - 12582912.0f;
}

// Serial Q8_0 quantization of one 32-value block (same arithmetic as ggml):
// 32 cycles to find amax, 32 cycles to quantize, one multiplier.
// dq is the fp16-rounded scale as float, which is what the dot product uses.
static void quant32(const float v[32], q_t &q, float &dq) {
    uint32_t am = 0;
    for (int t = 0; t < 32; ++t) {
#pragma HLS PIPELINE II=1
        const uint32_t a = f2u(v[t]) & 0x7fffffffu;
        if (a > am) am = a;
    }
    const float amax = u2f(am);
    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dq = h2f(f2h(d));
    q_t acc = 0;
    for (int t = 0; t < 32; ++t) {
#pragma HLS PIPELINE II=1
        const int32_t qi = (int32_t)rne(v[t] * id);
        const ap_uint<8> byte = (ap_uint<8>)(qi & 0xff);
        acc = (acc >> 8) | ((q_t)byte << 248);
    }
    q = acc;
}

// ===================================================================== engine
static void w_fetch(const beat_t *mem, uint32_t base, uint32_t nb, uint32_t rows,
                    hls::stream<beat_t> &out) {
    const uint32_t nblk = rows * nb;
    const uint32_t nbeats = ((nblk + 7u) >> 3) * 17u;
    for (uint32_t i = 0; i < nbeats; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=17 max=1000000
        out.write(mem[base + i]);
    }
}

// 17-beat groups (1 scale beat + 16 quant beats) -> 288-bit blocks.  The scale
// beat is kept in a shift register (no barrel shifter) and each fp16 scale is
// converted to fp32 here, so the compute stage has no conversion logic.
static void w_assemble(hls::stream<beat_t> &in, hls::stream<blk_t> &out, uint32_t nb, uint32_t rows) {
    const uint32_t nblk = rows * nb;
    const uint32_t iters = ((nblk + 7u) >> 3) * 17u;
    beat_t sc = 0, lo = 0;
    uint32_t k = 0, emitted = 0;
    for (uint32_t i = 0; i < iters; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=17 max=1000000
        const beat_t cur = in.read();
        if (k == 0) {
            sc = cur;
        } else if ((k & 1u) == 1u) {
            lo = cur;
        } else {
            blk_t b;
            b.range(31, 0) = f2u(h2f(sc.range(15, 0)));
            b.range(159, 32) = lo;
            b.range(287, 160) = cur;
            sc = sc >> 16;
            if (emitted < nblk) out.write(b);
            ++emitted;
        }
        k = (k == 16u) ? 0u : k + 1u;
    }
}

// One block = 2 half-blocks of 16 int8 MACs.  Iteration order per block:
// half 0 for every column, then half 1 for every column.  After half 1 one
// product term float(sumi) * (dx*dy) is emitted.  Column b of the activation
// lives at yq[b*nb .. b*nb+nb-1].
static void w_compute(hls::stream<blk_t> &in, const q_t yq[QW_BMAX * QW_NBF], const float ys[QW_BMAX * QW_NBF],
                      hls::stream<float> &out, uint32_t nb, uint32_t rows, uint32_t B) {
    const uint32_t total = rows * nb * B * 2u;
    uint32_t j = 0, b = 0, yi = 0, h = 0;
    blk_t blk = 0;
    int32_t stash[QW_BMAX];
#pragma HLS ARRAY_PARTITION variable=stash complete
    for (uint32_t i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=112 max=8600000
        if (h == 0 && b == 0) blk = in.read();
        const ap_uint<128> xq = (h == 0) ? blk.range(159, 32) : blk.range(287, 160);
        const q_t yv = yq[yi];
        const ap_uint<128> yh = (h == 0) ? yv.range(127, 0) : yv.range(255, 128);
        int32_t p[16];
#pragma HLS ARRAY_PARTITION variable=p complete
        for (int t = 0; t < 16; ++t) {
#pragma HLS UNROLL
            const ap_uint<8> xb = xq.range(8 * t + 7, 8 * t);
            const ap_uint<8> yb = yh.range(8 * t + 7, 8 * t);
            const ap_int<8> xs = xb;     // two's-complement reinterpretation
            const ap_int<8> ysg = yb;
            p[t] = (int32_t)(xs * ysg).to_int();
        }
        for (int s = 8; s > 0; s >>= 1) {
#pragma HLS UNROLL
            for (int t = 0; t < s; ++t) {
#pragma HLS UNROLL
                p[t] += p[t + s];
            }
        }
        if (h == 0) {
            stash[b] = p[0];
        } else {
            const ap_uint<32> dxb = blk.range(31, 0);
            const float dx = u2f(dxb.to_uint());
            const float dy = ys[yi];
            out.write((float)(stash[b] + p[0]) * (dx * dy));
        }
        if (++b == B) {
            b = 0;
            yi = j;
            if (h == 0) {
                h = 1;
            } else {
                h = 0;
                if (++j == nb) j = 0;
                yi = j;
            }
        } else {
            yi += nb;
        }
    }
}

// 8-deep shift register: the entry used by an arrival was produced 8 arrivals
// ago, which is the same column because B divides 8.  At each row end the
// whole line is handed to reduce().  Needs nb*B >= 8.
static void w_accum(hls::stream<float> &in, hls::stream<snap_t> &out, uint32_t nb, uint32_t rows, uint32_t B) {
    float line[8];
#pragma HLS ARRAY_PARTITION variable=line complete
    for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
        line[k] = 0.0f;
    }
    const uint32_t per_row = nb * B;
    const uint32_t total = rows * per_row;
    uint32_t a = 0;
    for (uint32_t i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=56 max=4300000
        const float t = in.read();
        const float base = (a < 8u) ? 0.0f : line[7];
        const float nv = base + t;
        for (int k = 7; k > 0; --k) {
#pragma HLS UNROLL
            line[k] = line[k - 1];
        }
        line[0] = nv;
        if (a + 1u == per_row) {
            snap_t s;
            for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
                s.v[k] = line[k];   // line[] is already shifted: line[0] == nv
            }
            out.write(s);
            a = 0;
        } else {
            ++a;
        }
    }
}

// Snapshot position p holds arrival (last - p); the last arrival is column B-1,
// so column b owns positions p == (B-1-b) mod B.
static void w_reduce(hls::stream<snap_t> &in, hls::stream<float> &out, uint32_t rows, uint32_t B) {
    snap_t s;
    uint32_t b = 0;
    const uint32_t total = rows * B;
    for (uint32_t i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=8
#pragma HLS LOOP_TRIPCOUNT min=8 max=160000
        if (b == 0) s = in.read();
        const float u0 = s.v[0] + s.v[4], u1 = s.v[1] + s.v[5];
        const float u2 = s.v[2] + s.v[6], u3 = s.v[3] + s.v[7];
        const float ve = u0 + u2, vo = u1 + u3;
        const float r = (B == 1) ? (ve + vo) : ((b == 0) ? vo : ve);
        out.write(r);
        if (++b == B) b = 0;
    }
}

static void engine(const beat_t *mem, uint32_t base, const q_t yq[QW_BMAX * QW_NBF], const float ys[QW_BMAX * QW_NBF],
                   hls::stream<float> &out, uint32_t nb, uint32_t rows, uint32_t B) {
#pragma HLS DATAFLOW
    hls::stream<beat_t> bs("bs");
    hls::stream<blk_t> ks("ks");
    hls::stream<float> ts("ts");
    hls::stream<snap_t> ss("ss");
#pragma HLS STREAM variable=bs depth=32
#pragma HLS STREAM variable=ks depth=4
#pragma HLS STREAM variable=ts depth=8
#pragma HLS STREAM variable=ss depth=4
    w_fetch(mem, base, nb, rows, bs);
    w_assemble(bs, ks, nb, rows);
    w_compute(ks, yq, ys, ts, nb, rows, B);
    w_accum(ts, ss, nb, rows, B);
    w_reduce(ss, out, rows, B);
}

// ------------------------------------------------------------ result sink
// mode 0: res[b][4j+e] = result          (rows = rows per engine)
// mode 1: logits to DDR, one 128-bit beat (4 floats) per (b, j): index b*rows + j
// mode 2: engine rows alternate gate/up: hb[b][u] = silu(gate_u) * up_u
//         (rows = 2 * units per engine, unit u = 4*(j/2) + e)
static void sink_all(hls::stream<float> &r0, hls::stream<float> &r1, hls::stream<float> &r2,
                     hls::stream<float> &r3, uint32_t mode, uint32_t rows, uint32_t B,
                     float res[QW_BMAX * QW_QKV_ROWS], float hb[QW_BMAX * QW_FF], beat_t *io) {
    float gb[QW_BMAX][4];
#pragma HLS ARRAY_PARTITION variable=gb complete dim=0
    uint32_t j = 0, b = 0;
    const uint32_t total = rows * B;
    for (uint32_t i = 0; i < total; ++i) {
#pragma HLS PIPELINE II=8
#pragma HLS LOOP_TRIPCOUNT min=8 max=160000
        float f[4];
#pragma HLS ARRAY_PARTITION variable=f complete
        f[0] = r0.read();
        f[1] = r1.read();
        f[2] = r2.read();
        f[3] = r3.read();
        if (mode == 0) {
            const uint32_t q = (b * (QW_QKV_ROWS / 4) + j) << 2;
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                res[q + k] = f[k];
            }
        } else if (mode == 1) {
            beat_t w;
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                w.range(32 * k + 31, 32 * k) = f2u(f[k]);
            }
            io[b * rows + j] = w;
        } else if ((j & 1u) == 0) {
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                gb[b][k] = f[k];
            }
        } else {
            const uint32_t q = (b * (QW_FF / 4) + (j >> 1)) << 2;
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                const float g = gb[b][k];
                hb[q + k] = (g / (1.0f + hls::expf(-g))) * f[k];
            }
        }
        if (++b == B) {
            b = 0;
            ++j;
        }
    }
}

// One GEMV over all 4 engines.  The engine instances exist ONCE in the whole design.
static void gemv_pass(const beat_t *m0, const beat_t *m1, const beat_t *m2, const beat_t *m3,
                      uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
                      const q_t yq[QW_NENG][QW_BMAX * QW_NBF], const float ys[QW_NENG][QW_BMAX * QW_NBF],
                      uint32_t mode, uint32_t nb, uint32_t rows, uint32_t B,
                      float res[QW_BMAX * QW_QKV_ROWS], float hb[QW_BMAX * QW_FF], beat_t *io) {
#pragma HLS DATAFLOW
    hls::stream<float> r0("r0"), r1("r1"), r2("r2"), r3("r3");
#pragma HLS STREAM variable=r0 depth=16
#pragma HLS STREAM variable=r1 depth=16
#pragma HLS STREAM variable=r2 depth=16
#pragma HLS STREAM variable=r3 depth=16
    engine(m0, b0, yq[0], ys[0], r0, nb, rows, B);
    engine(m1, b1, yq[1], ys[1], r1, nb, rows, B);
    engine(m2, b2, yq[2], ys[2], r2, nb, rows, B);
    engine(m3, b3, yq[3], ys[3], r3, nb, rows, B);
    sink_all(r0, r1, r2, r3, mode, rows, B, res, hb, io);
}

// ------------------------------------------------------- norm / quant stages
static void load_vec(const beat_t *mem, uint32_t base, float *dst, uint32_t nbeats) {
    for (uint32_t i = 0; i < nbeats; ++i) {
#pragma HLS PIPELINE II=1
        const beat_t w = mem[base + i];
        dst[4 * i + 0] = bf(w, 0);
        dst[4 * i + 1] = bf(w, 1);
        dst[4 * i + 2] = bf(w, 2);
        dst[4 * i + 3] = bf(w, 3);
    }
}

// 1/rms of column x[cm[b]], 8-deep shift register sum of squares
static void rms_scale(const float x[QW_BMAX * QW_D], const ap_uint<8> cm[QW_BMAX], uint32_t B, float eps,
                      float scl[QW_BMAX]) {
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t cb = cm[b].to_uint() * QW_D;
        float line[8];
#pragma HLS ARRAY_PARTITION variable=line complete
        for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
            line[k] = 0.0f;
        }
        for (uint32_t i = 0; i < QW_D; ++i) {
#pragma HLS PIPELINE II=1
            const float v = x[cb + i];
            const float base = (i < 8u) ? 0.0f : line[7];
            const float nv = base + v * v;
            for (int k = 7; k > 0; --k) {
#pragma HLS UNROLL
                line[k] = line[k - 1];
            }
            line[0] = nv;
        }
        const float ss = ((line[0] + line[4]) + (line[2] + line[6])) + ((line[1] + line[5]) + (line[3] + line[7]));
        scl[b] = 1.0f / hls::sqrtf(ss / (float)QW_D + eps);
    }
}

// Quantize B columns of nblk blocks into the 4 activation replicas (column b at b*nblk).
//   src 0: (x[cm[b]] * scl[b]) * nw   (RMSNorm output)
//   src 1: ao[b]                      (attention output)
//   src 2: hb[b]                      (SiLU*up)
static void quantize(uint32_t src, const float x[QW_BMAX * QW_D], const float ao[QW_BMAX * QW_D],
                     const float hb[QW_BMAX * QW_FF], const float nw[QW_D], const float scl[QW_BMAX],
                     const ap_uint<8> cm[QW_BMAX], uint32_t nblk, uint32_t B,
                     q_t yq[QW_NENG][QW_BMAX * QW_NBF], float ys[QW_NENG][QW_BMAX * QW_NBF]) {
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t k = 0; k < nblk; ++k) {
            float v[32];
            const uint32_t o = k * 32u;
            for (uint32_t t = 0; t < 32; ++t) {
#pragma HLS PIPELINE II=1
                if (src == 0) v[t] = (x[cm[b].to_uint() * QW_D + o + t] * scl[b]) * nw[o + t];
                else if (src == 1) v[t] = ao[b * QW_D + o + t];
                else v[t] = hb[b * QW_FF + o + t];
            }
            q_t q;
            float d;
            quant32(v, q, d);
            for (int e = 0; e < QW_NENG; ++e) {
#pragma HLS UNROLL
                yq[e][b * nblk + k] = q;
                ys[e][b * nblk + k] = d;
            }
        }
    }
}

static void add_res(float x[QW_BMAX * QW_D], const float res[QW_BMAX * QW_QKV_ROWS], uint32_t B) {
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < QW_D; ++i) {
#pragma HLS PIPELINE II=1
            x[b * QW_D + i] = x[b * QW_D + i] + res[b * QW_QKV_ROWS + i];
        }
    }
}

// bias + RoPE (NEOX pairs i, i+32) for Q and K heads; V gets only the bias.
// Q -> qa (fp32), K/V -> fp16 rows kn/vn.
static void qkv_post(const float res[QW_BMAX * QW_QKV_ROWS], const beat_t *mem, uint32_t bias_base,
                     const float rc[QW_BMAX * 64], float qa[QW_BMAX * QW_D],
                     ap_uint<16> kn[QW_BMAX * QW_KVDIM], ap_uint<16> vn[QW_BMAX * QW_KVDIM], uint32_t B) {
    float qb[QW_QKV_ROWS];
#pragma HLS ARRAY_PARTITION variable=qb cyclic factor=4
    load_vec(mem, bias_base, qb, QW_QKV_ROWS / 4);
    const uint32_t total = B * 18u * 32u;
    uint32_t b = 0, hd = 0, i = 0;
    for (uint32_t it = 0; it < total; ++it) {
#pragma HLS PIPELINE II=4
#pragma HLS LOOP_TRIPCOUNT min=576 max=2304
        const uint32_t ro = b * QW_QKV_ROWS + hd * 64u + i;
        const float x0 = res[ro] + qb[hd * 64u + i];
        const float x1 = res[ro + 32u] + qb[hd * 64u + i + 32u];
        const float cs = rc[b * 64u + i];
        const float sn = rc[b * 64u + 32u + i];
        if (hd < 16u) {
            const float r0 = x0 * cs - x1 * sn;
            const float r1 = x0 * sn + x1 * cs;
            if (hd < 14u) {
                qa[b * QW_D + hd * 64u + i] = r0;
                qa[b * QW_D + hd * 64u + i + 32u] = r1;
            } else {
                kn[b * QW_KVDIM + (hd - 14u) * 64u + i] = f2h(r0);
                kn[b * QW_KVDIM + (hd - 14u) * 64u + i + 32u] = f2h(r1);
            }
        } else {
            vn[b * QW_KVDIM + (hd - 16u) * 64u + i] = f2h(x0);
            vn[b * QW_KVDIM + (hd - 16u) * 64u + i + 32u] = f2h(x1);
        }
        if (++i == 32u) {
            i = 0;
            if (++hd == 18u) {
                hd = 0;
                ++b;
            }
        }
    }
}

// persist the new K/V rows of the valid tokens at cells pos0..pos0+ntok-1
// (K on one AXI master, V on another, so the two writes overlap)
static void kv_write(beat_t *memk, beat_t *memv, uint32_t kbase, uint32_t vbase, uint32_t pos0, uint32_t ntok,
                     const ap_uint<16> kn[QW_BMAX * QW_KVDIM], const ap_uint<16> vn[QW_BMAX * QW_KVDIM]) {
    for (uint32_t b = 0; b < ntok; ++b) {
        for (uint32_t i = 0; i < 16u; ++i) {
#pragma HLS PIPELINE II=2
            beat_t kw, vw;
            for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
                kw.range(16 * k + 15, 16 * k) = kn[b * QW_KVDIM + 8u * i + k];
                vw.range(16 * k + 15, 16 * k) = vn[b * QW_KVDIM + 8u * i + k];
            }
            memk[kbase + (pos0 + b) * 16u + i] = kw;
            memv[vbase + (pos0 + b) * 16u + i] = vw;
        }
    }
}

// ---------------------------------------------------------------- attention
// rows 0..pos0-1 come from the DDR cache, rows pos0..n-1 from the on-chip new rows.
// One row = 16 beats (head group 0: beats 0..7, head group 1: beats 8..15).
static void kv_source(const beat_t *mem, uint32_t base, const ap_uint<16> nr[QW_BMAX * QW_KVDIM],
                      uint32_t pos0, uint32_t n, hls::stream<beat_t> &out) {
    const uint32_t nd = (n < pos0) ? n : pos0;
    for (uint32_t i = 0; i < nd * 16u; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=32768
        out.write(mem[base + i]);
    }
    for (uint32_t c = nd; c < n; ++c) {
        for (uint32_t i = 0; i < 16u; ++i) {
#pragma HLS PIPELINE II=1
            beat_t w;
            for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
                w.range(16 * k + 15, 16 * k) = nr[(c - pos0) * QW_KVDIM + 8u * i + k];
            }
            out.write(w);
        }
    }
}

// Per row: 16 cycles load the row into rb[], then 14 heads x 8 beats of 8 dims.
#define QW_ROW_ITERS (16u + QW_NH * 8u)

static void score_dots(hls::stream<beat_t> &in, const float qa[QW_BMAX * QW_D], uint32_t b, uint32_t n,
                       hls::stream<float> &out) {
    beat_t rb[16];
#pragma HLS ARRAY_PARTITION variable=rb complete
    uint32_t k = 0;
    const uint32_t total = n * QW_ROW_ITERS;
    for (uint32_t it = 0; it < total; ++it) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=128 max=262144
        if (k < 16u) {
            rb[k] = in.read();
        } else {
            const uint32_t c2 = k - 16u;
            const uint32_t h = c2 >> 3;
            const uint32_t t = c2 & 7u;
            const uint32_t g = (h >= 7u) ? 1u : 0u;
            const beat_t kc = rb[g * 8u + t];
            float p[8];
#pragma HLS ARRAY_PARTITION variable=p complete
            for (int l = 0; l < 8; ++l) {
#pragma HLS UNROLL
                const float kf = h2f(kc.range(16 * l + 15, 16 * l));
                const float qf = qa[(((b * 112u) + (h * 8u) + t) << 3) + l];
                p[l] = kf * qf;
            }
            out.write(((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])));
        }
        k = (k == QW_ROW_ITERS - 1u) ? 0u : k + 1u;
    }
}

// 8 partials per (row, head)
static void score_reduce(hls::stream<float> &in, float S[QW_NH * QW_MAXCTX], float mx[QW_NH], uint32_t n) {
    float m[QW_NH];
#pragma HLS ARRAY_PARTITION variable=m complete
    for (int h = 0; h < QW_NH; ++h) {
#pragma HLS UNROLL
        m[h] = -3.0e38f;
    }
    uint32_t c = 0, h = 0;
    const uint32_t total = n * QW_NH;
    for (uint32_t it = 0; it < total; ++it) {
#pragma HLS PIPELINE II=8
#pragma HLS DEPENDENCE variable=m type=inter dependent=false
#pragma HLS LOOP_TRIPCOUNT min=14 max=28672
        float p[8];
#pragma HLS ARRAY_PARTITION variable=p complete
        for (int l = 0; l < 8; ++l) {
#pragma HLS UNROLL
            p[l] = in.read();
        }
        const float s = (((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))) * 0.125f;
        S[h * QW_MAXCTX + c] = s;
        if (s > m[h]) m[h] = s;
        if (++h == QW_NH) {
            h = 0;
            ++c;
        }
    }
    for (int k = 0; k < QW_NH; ++k) {
#pragma HLS UNROLL
        mx[k] = m[k];
    }
}

static void attn_p1(const beat_t *mem, uint32_t kbase, const ap_uint<16> kn[QW_BMAX * QW_KVDIM],
                    uint32_t pos0, uint32_t n, const float qa[QW_BMAX * QW_D], uint32_t b,
                    float S[QW_NH * QW_MAXCTX], float mx[QW_NH]) {
#pragma HLS DATAFLOW
    hls::stream<beat_t> bs("bs");
    hls::stream<float> ps("ps");
#pragma HLS STREAM variable=bs depth=32
#pragma HLS STREAM variable=ps depth=64
    kv_source(mem, kbase, kn, pos0, n, bs);
    score_dots(bs, qa, b, n, ps);
    score_reduce(ps, S, mx, n);
}

static void weights_stage(const float S[QW_NH * QW_MAXCTX], const float mx[QW_NH], float lsum[QW_NH],
                          hls::stream<float> &out, uint32_t n) {
    float l[QW_NH];
#pragma HLS ARRAY_PARTITION variable=l complete
    for (int h = 0; h < QW_NH; ++h) {
#pragma HLS UNROLL
        l[h] = 0.0f;
    }
    uint32_t c = 0, h = 0;
    const uint32_t total = n * QW_NH;
    for (uint32_t it = 0; it < total; ++it) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=l type=inter dependent=false
#pragma HLS LOOP_TRIPCOUNT min=14 max=28672
        const float w = hls::expf(S[h * QW_MAXCTX + c] - mx[h]);
        l[h] = l[h] + w;
        out.write(w);
        if (++h == QW_NH) {
            h = 0;
            ++c;
        }
    }
    for (int k = 0; k < QW_NH; ++k) {
#pragma HLS UNROLL
        lsum[k] = l[k];
    }
}

static void value_acc(hls::stream<beat_t> &in, hls::stream<float> &wst, float acc[QW_NH * QW_HD], uint32_t n) {
    beat_t rb[16];
#pragma HLS ARRAY_PARTITION variable=rb complete
    float w = 0.0f;
    uint32_t k = 0, c = 0;
    const uint32_t total = n * QW_ROW_ITERS;
    for (uint32_t it = 0; it < total; ++it) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc type=inter dependent=false
#pragma HLS LOOP_TRIPCOUNT min=128 max=262144
        if (k < 16u) {
            rb[k] = in.read();
        } else {
            const uint32_t c2 = k - 16u;
            const uint32_t h = c2 >> 3;
            const uint32_t t = c2 & 7u;
            const uint32_t g = (h >= 7u) ? 1u : 0u;
            if (t == 0) w = wst.read();
            const beat_t vc = rb[g * 8u + t];
            for (int l = 0; l < 8; ++l) {
#pragma HLS UNROLL
                const uint32_t idx = (((h * 8u) + t) << 3) + l;
                const float vf = h2f(vc.range(16 * l + 15, 16 * l));
                const float prev = (c == 0) ? 0.0f : acc[idx];
                acc[idx] = prev + w * vf;
            }
        }
        if (k == QW_ROW_ITERS - 1u) {
            k = 0;
            ++c;
        } else {
            ++k;
        }
    }
}

static void attn_p3(const beat_t *mem, uint32_t vbase, const ap_uint<16> vn[QW_BMAX * QW_KVDIM],
                    uint32_t pos0, uint32_t n, const float S[QW_NH * QW_MAXCTX], const float mx[QW_NH],
                    float acc[QW_NH * QW_HD], float lsum[QW_NH]) {
#pragma HLS DATAFLOW
    hls::stream<beat_t> bs("bs");
    hls::stream<float> ws("ws");
#pragma HLS STREAM variable=bs depth=32
#pragma HLS STREAM variable=ws depth=64
    kv_source(mem, vbase, vn, pos0, n, bs);
    weights_stage(S, mx, lsum, ws, n);
    value_acc(bs, ws, acc, n);
}

static void attn_finish(const float acc[QW_NH * QW_HD], const float lsum[QW_NH], float ao[QW_BMAX * QW_D],
                        uint32_t b) {
    for (int h = 0; h < QW_NH; ++h) {
        const float inv = 1.0f / lsum[h];
        for (int d = 0; d < QW_HD; ++d) {
#pragma HLS PIPELINE II=1
            ao[b * QW_D + h * 64 + d] = acc[h * 64 + d] * inv;
        }
    }
}

// ======================================================================= top
extern "C" void qwen_accel(beat_t *mem0, beat_t *mem1, beat_t *mem2, beat_t *mem3,
                           beat_t *io, beat_t *ctl) {
#pragma HLS INTERFACE m_axi port=mem0 offset=slave bundle=gmem0 depth=4194304 max_read_burst_length=256 max_write_burst_length=16 num_read_outstanding=4 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=mem1 offset=slave bundle=gmem1 depth=4194304 max_read_burst_length=256 max_write_burst_length=16 num_read_outstanding=4 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=mem2 offset=slave bundle=gmem2 depth=4194304 max_read_burst_length=256 max_write_burst_length=16 num_read_outstanding=4 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=mem3 offset=slave bundle=gmem3 depth=4194304 max_read_burst_length=256 max_write_burst_length=64 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=io   offset=slave bundle=gmem3 depth=65536   max_read_burst_length=256 max_write_burst_length=64 num_read_outstanding=4 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=ctl  offset=slave bundle=gmem4 depth=1297    max_read_burst_length=32 max_write_burst_length=16 num_read_outstanding=2 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE s_axilite port=mem0 bundle=CTRL offset=0x10
#pragma HLS INTERFACE s_axilite port=mem1 bundle=CTRL offset=0x20
#pragma HLS INTERFACE s_axilite port=mem2 bundle=CTRL offset=0x30
#pragma HLS INTERFACE s_axilite port=mem3 bundle=CTRL offset=0x40
#pragma HLS INTERFACE s_axilite port=io   bundle=CTRL offset=0x50
#pragma HLS INTERFACE s_axilite port=ctl  bundle=CTRL offset=0x60

    // ---- on-chip state
    float x[QW_BMAX * QW_D];
    float qa[QW_BMAX * QW_D];
    float ao[QW_BMAX * QW_D];
    float res[QW_BMAX * QW_QKV_ROWS];
    float hb[QW_BMAX * QW_FF];
    float nw[QW_D];
    float scl[QW_BMAX];
    float rc[QW_BMAX * 64];
    ap_uint<16> kn[QW_BMAX * QW_KVDIM];
    ap_uint<16> vn[QW_BMAX * QW_KVDIM];
    q_t yq[QW_NENG][QW_BMAX * QW_NBF];
    float ys[QW_NENG][QW_BMAX * QW_NBF];
    float S[QW_NH * QW_MAXCTX];
    float mx[QW_NH], lsum[QW_NH];
    float acc[QW_NH * QW_HD];
#pragma HLS ARRAY_PARTITION variable=res cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=hb cyclic factor=4
#pragma HLS ARRAY_PARTITION variable=qa cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=acc cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=kn cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=vn cyclic factor=8
#pragma HLS ARRAY_PARTITION variable=yq complete dim=1
#pragma HLS ARRAY_PARTITION variable=ys complete dim=1
#pragma HLS ARRAY_PARTITION variable=mx complete
#pragma HLS ARRAY_PARTITION variable=lsum complete
#pragma HLS ARRAY_PARTITION variable=scl complete

    // ---- descriptor
    beat_t hdr[8];
    for (int i = 0; i < 8; ++i) {
#pragma HLS PIPELINE II=1
        hdr[i] = ctl[i];
    }
    const uint32_t magic = wd(hdr[0], 0), seq = wd(hdr[0], 1);
    const uint32_t ntok = wd(hdr[0], 2), B = wd(hdr[0], 3);
    const uint32_t pos0 = wd(hdr[1], 0), nout = wd(hdr[1], 1);
    const uint32_t nlayers = wd(hdr[2], 2), vrows = wd(hdr[2], 3);
    const float eps = bf(hdr[3], 0);
    const uint32_t flags = wd(hdr[3], 1), fnorm = wd(hdr[3], 2);
    uint32_t wlm[QW_NENG];
    wlm[0] = wd(hdr[4], 0);
    wlm[1] = wd(hdr[4], 1);
    wlm[2] = wd(hdr[4], 2);
    wlm[3] = wd(hdr[4], 3);

    const bool ok = magic == QW_MAGIC && (B == 1 || B == 2) && ntok >= 1 && ntok <= B &&
                    pos0 + ntok <= QW_MAXCTX && nout <= B && nlayers <= QW_MAXLAYERS &&
                    (nout == 0 || (vrows >= 32 && (vrows & 3u) == 0));
    if (!ok) {
        beat_t st = 0;
        st.range(31, 0) = QW_ST_BADDESC;
        st.range(63, 32) = seq;
        ctl[QW_W_STATUS >> 2] = st;
        return;
    }

    // ---- token embeddings and RoPE tables
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < QW_D / 4; ++i) {
#pragma HLS PIPELINE II=1
            const beat_t w = ctl[(QW_W_X >> 2) + b * (QW_D / 4) + i];
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                x[((b * (QW_D / 4) + i) << 2) + k] = bf(w, k);
            }
        }
        for (uint32_t i = 0; i < 16; ++i) {
#pragma HLS PIPELINE II=1
            const beat_t w = ctl[(QW_W_ROPE >> 2) + b * 16 + i];
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                rc[b * 64 + 4 * i + k] = bf(w, k);
            }
        }
    }
    for (uint32_t i = 0; i < QW_BMAX * QW_D; ++i) {
#pragma HLS PIPELINE II=1
        ao[i] = 0.0f;
    }
    ap_uint<8> ident[QW_BMAX];
#pragma HLS ARRAY_PARTITION variable=ident complete
    for (int k = 0; k < QW_BMAX; ++k) {
#pragma HLS UNROLL
        ident[k] = k;
    }

    // ---- layers
    for (uint32_t l = 0; l < nlayers; ++l) {
        beat_t tb[8];
        for (int i = 0; i < 8; ++i) {
#pragma HLS PIPELINE II=1
            tb[i] = ctl[(QW_W_TABLE >> 2) + l * 8u + i];
        }
        uint32_t wqkv[QW_NENG], wo[QW_NENG], wgu[QW_NENG], wdn[QW_NENG];
        for (int e = 0; e < QW_NENG; ++e) {
#pragma HLS UNROLL
            wqkv[e] = wd(tb[0], e);
            wo[e] = wd(tb[1], e);
            wgu[e] = wd(tb[2], e);
            wdn[e] = wd(tb[3], e);
        }
        const uint32_t anw = wd(tb[4], 0), qkvb = wd(tb[4], 1), fnw = wd(tb[4], 2);
        const uint32_t kcb = wd(tb[4], 3), vcb = wd(tb[5], 0);

        // attention block
        load_vec(mem0, anw, nw, QW_D / 4);
        rms_scale(x, ident, B, eps, scl);
        quantize(0, x, ao, hb, nw, scl, ident, QW_NBD, B, yq, ys);
        gemv_pass(mem0, mem1, mem2, mem3, wqkv[0], wqkv[1], wqkv[2], wqkv[3], yq, ys,
                  0, QW_NBD, QW_QKV_ROWS / QW_NENG, B, res, hb, io);
        qkv_post(res, mem0, qkvb, rc, qa, kn, vn, B);
        kv_write(mem2, mem3, kcb, vcb, pos0, ntok, kn, vn);
        for (uint32_t b = 0; b < ntok; ++b) {
            const uint32_t n = pos0 + b + 1;
            attn_p1(mem0, kcb, kn, pos0, n, qa, b, S, mx);
            attn_p3(mem1, vcb, vn, pos0, n, S, mx, acc, lsum);
            attn_finish(acc, lsum, ao, b);
        }
        quantize(1, x, ao, hb, nw, scl, ident, QW_NBD, B, yq, ys);
        gemv_pass(mem0, mem1, mem2, mem3, wo[0], wo[1], wo[2], wo[3], yq, ys,
                  0, QW_NBD, QW_D / QW_NENG, B, res, hb, io);
        add_res(x, res, B);

        // FFN block
        load_vec(mem0, fnw, nw, QW_D / 4);
        rms_scale(x, ident, B, eps, scl);
        quantize(0, x, ao, hb, nw, scl, ident, QW_NBD, B, yq, ys);
        gemv_pass(mem0, mem1, mem2, mem3, wgu[0], wgu[1], wgu[2], wgu[3], yq, ys,
                  2, QW_NBD, 2u * (QW_FF / QW_NENG), B, res, hb, io);
        quantize(2, x, ao, hb, nw, scl, ident, QW_NBF, B, yq, ys);
        gemv_pass(mem0, mem1, mem2, mem3, wdn[0], wdn[1], wdn[2], wdn[3], yq, ys,
                  0, QW_NBF, QW_D / QW_NENG, B, res, hb, io);
        add_res(x, res, B);
    }

    // ---- final norm + lm_head for the requested columns
    if (nout > 0) {
        const uint32_t bo = (nout > 1) ? 2u : 1u;
        ap_uint<8> om[QW_BMAX];
#pragma HLS ARRAY_PARTITION variable=om complete
        om[0] = wd(hdr[1], 2);
        om[1] = nout > 1 ? wd(hdr[1], 3) : wd(hdr[1], 2);
        load_vec(mem0, fnorm, nw, QW_D / 4);
        rms_scale(x, om, bo, eps, scl);
        quantize(0, x, ao, hb, nw, scl, om, QW_NBD, bo, yq, ys);
        gemv_pass(mem0, mem1, mem2, mem3, wlm[0], wlm[1], wlm[2], wlm[3], yq, ys,
                  1, QW_NBD, vrows / QW_NENG, bo, res, hb, io);
    }

    // ---- optional debug: residual back to the mailbox
    if (flags & 1u) {
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t i = 0; i < QW_D / 4; ++i) {
#pragma HLS PIPELINE II=1
                beat_t w;
                for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                    w.range(32 * k + 31, 32 * k) = f2u(x[((b * (QW_D / 4) + i) << 2) + k]);
                }
                ctl[(QW_W_X >> 2) + b * (QW_D / 4) + i] = w;
            }
        }
    }

    beat_t st = 0;
    st.range(31, 0) = QW_ST_OK;
    st.range(63, 32) = seq;
    ctl[QW_W_STATUS >> 2] = st;
}
