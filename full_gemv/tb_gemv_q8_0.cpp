// tb_gemv_q8_0.cpp -- self-checking testbench for gemv_q8_0_accel
//
// * C simulation  : full set of cases (edge cases, Qwen2.5-0.5B shapes, max sizes).
// * RTL co-sim    : only a handful of small calls, selected automatically with the
//                   __RTL_SIMULATION__ macro that Vitis HLS defines while compiling
//                   the testbench for co-simulation.  Define GEMV_TB_FULL to force
//                   the full set in co-simulation as well (slow!).
//
// Golden models, per output row:
//   exact : double precision  sum_b sumi_b * (d_x * d_y)      (fp16 decoded exactly)
//   ggml  : float, sequential, same expression as ggml_vec_dot_q8_0_q8_0 (generic C)
// PASS  : |hw - exact| <= 2e-5 * sum_b |term_b|   (zero-sum rows must be exactly 0)
// The max absolute / relative errors (vs both golden models) are printed.
#include "gemv_q8_0.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

// Buffers are exactly as large as the m_axi `depth=` values (needed by co-sim).
static gemv_word_t W0[GEMV_DEPTH_W], W1[GEMV_DEPTH_W];
static gemv_word_t Y0[GEMV_DEPTH_Y], Y1[GEMV_DEPTH_Y];
static float OUT0[GEMV_DEPTH_OUT], OUT1[GEMV_DEPTH_OUT];

static const float SENTINEL = 123456.0f;
static const double REL_TOL = 2e-5;

enum Mode { M_RANDOM, M_MIXED, M_SUBNORMAL, M_EXTREME, M_SPARSE };

// ------------------------------------------------------------------ helpers
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed * 2654435761u + 12345u) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
};

static double half_to_double(uint32_t h) {
    const uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    double v = (e == 0) ? ldexp((double)m, -24) : ldexp(1.0 + (double)m / 1024.0, (int)e - 15);
    return (h & 0x8000u) ? -v : v;
}

static uint16_t gen_scale(Mode mode, Rng &r) {
    const uint16_t sign = ((r.next() >> 28) == 0) ? 0x8000u : 0u;       // ~1/16 negative
    switch (mode) {
    case M_SUBNORMAL: {
        const uint32_t m = (r.next() >> 8) % 1024u;                     // exponent field 0 (m may be 0)
        return (uint16_t)(sign | m);
    }
    case M_EXTREME:
        return (uint16_t)(sign | 0x7BFFu);                              // 65504
    case M_MIXED:
        if ((r.next() >> 30) == 0) return (uint16_t)(sign | ((r.next() >> 8) % 1024u));   // 1/4 subnormal
        break;
    case M_SPARSE:
        if ((r.next() >> 30) == 0) return 0;
        break;
    default:
        break;
    }
    const uint32_t e = 8u + (r.next() >> 8) % 9u;                       // 2^-7 .. 2^1
    const uint32_t m = (r.next() >> 8) % 1024u;
    return (uint16_t)(sign | (e << 10) | m);
}

static void gen_blocks(std::vector<uint8_t> &v, uint32_t nblocks, Mode mode, Rng &r, bool is_y) {
    v.assign((size_t)nblocks * GEMV_BLOCK_BYTES, 0);
    for (uint32_t b = 0; b < nblocks; ++b) {
        uint8_t *p = &v[(size_t)b * GEMV_BLOCK_BYTES];
        const uint16_t d = gen_scale(mode, r);
        p[0] = (uint8_t)(d & 255u);
        p[1] = (uint8_t)(d >> 8);
        for (int j = 0; j < GEMV_QK; ++j) {
            int8_t q = (int8_t)(r.next() >> 24);
            if (mode == M_EXTREME) q = is_y ? (int8_t)-128 : (int8_t)((j == 31 && (b & 1)) ? 127 : -128);
            if (mode == M_SPARSE && (r.next() >> 30) != 0) q = 0;
            p[2 + j] = (uint8_t)q;
        }
    }
}

// Pack bytes into the 128-bit-word DDR image; everything else is junk (0xA5)
// so any use of padding bytes by the kernel would be caught.
static void pack(gemv_word_t *buf, uint32_t depth_words, const std::vector<uint8_t> &bytes) {
    if (bytes.size() > (size_t)depth_words * 16) { printf("TB BUG: buffer too small\n"); exit(2); }
    gemv_word_t junk = 0;
    for (int i = 0; i < 16; ++i) junk.range(8 * i + 7, 8 * i) = 0xA5;
    for (uint32_t w = 0; w < depth_words; ++w) buf[w] = junk;
    for (size_t i = 0; i < bytes.size(); ++i) {
        const int lo = (int)(8 * (i % 16));
        buf[i / 16].range(lo + 7, lo) = bytes[i];
    }
}

// ----------------------------------------------------------------- checking
struct Stats {
    double max_abs_exact = 0, max_rel_exact = 0, max_abs_ggml = 0, max_rel_ggml = 0;
    unsigned rows_checked = 0, rows_failed = 0;
};
static Stats g_stats;

static void check_row(const char *tag, uint32_t row, float hw, const uint8_t *xrow,
                      const uint8_t *y, uint32_t nb, bool &ok) {
    double exact = 0, absum = 0;
    float ggml = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *xb = xrow + (size_t)b * GEMV_BLOCK_BYTES;
        const uint8_t *yb = y + (size_t)b * GEMV_BLOCK_BYTES;
        int sumi = 0;
        for (int j = 0; j < GEMV_QK; ++j) sumi += (int)(int8_t)xb[2 + j] * (int)(int8_t)yb[2 + j];
        const uint32_t hx = xb[0] | ((uint32_t)xb[1] << 8), hy = yb[0] | ((uint32_t)yb[1] << 8);
        const double term = (double)sumi * (half_to_double(hx) * half_to_double(hy));
        exact += term;
        absum += fabs(term);
        ggml += (float)sumi * ((float)half_to_double(hx) * (float)half_to_double(hy));
    }
    const double tol = REL_TOL * absum;
    const double err = fabs((double)hw - exact);
    const double err_g = fabs((double)hw - (double)ggml);
    ++g_stats.rows_checked;
    if (!(err <= tol) || !(err_g <= 2.5 * tol) || !isfinite(hw)) {
        printf("  FAIL %s row %u: hw=%.9g exact=%.12g ggml=%.9g |err|=%.3g tol=%.3g\n",
               tag, row, (double)hw, exact, (double)ggml, err, tol);
        ++g_stats.rows_failed;
        ok = false;
    }
    if (err > g_stats.max_abs_exact) g_stats.max_abs_exact = err;
    if (err_g > g_stats.max_abs_ggml) g_stats.max_abs_ggml = err_g;
    if (fabs(exact) > 1e-3 * absum) {                       // skip heavy-cancellation rows for rel. error
        const double rel = err / fabs(exact), rel_g = err_g / fabs(exact);
        if (rel > g_stats.max_rel_exact) g_stats.max_rel_exact = rel;
        if (rel_g > g_stats.max_rel_ggml) g_stats.max_rel_ggml = rel_g;
    }
}

static bool same_bits(float a, float b) { return memcmp(&a, &b, sizeof(float)) == 0; }

// ------------------------------------------------------------------- cases
static bool run_case(const char *name, uint32_t nb, uint32_t rows0, uint32_t rows1, Mode mode,
                     uint32_t seed, bool contiguous = false) {
    Rng rng(seed);
    std::vector<uint8_t> wb0, wb1, yb;
    gen_blocks(yb, nb, mode, rng, true);
    const gemv_word_t *w1p = W1;
    float *out1p = OUT1;

    if (contiguous) {
        // one matrix, split at row `rows0`: engine 1 starts mid-array
        if ((rows0 * nb) % 8 != 0) { printf("TB BUG: unaligned split\n"); exit(2); }
        std::vector<uint8_t> all;
        gen_blocks(all, (rows0 + rows1) * nb, mode, rng, false);
        const size_t split = (size_t)rows0 * nb * GEMV_BLOCK_BYTES;
        wb0.assign(all.begin(), all.begin() + split);
        wb1.assign(all.begin() + split, all.end());
        pack(W0, GEMV_DEPTH_W, all);
        w1p = W0 + split / 16;
        out1p = OUT0 + rows0;
    } else {
        gen_blocks(wb0, rows0 * nb, mode, rng, false);
        gen_blocks(wb1, rows1 * nb, mode, rng, false);
        pack(W0, GEMV_DEPTH_W, wb0);
        pack(W1, GEMV_DEPTH_W, wb1);
    }
    pack(Y0, GEMV_DEPTH_Y, yb);
    pack(Y1, GEMV_DEPTH_Y, yb);
    for (uint32_t i = 0; i < GEMV_DEPTH_OUT; ++i) { OUT0[i] = SENTINEL; OUT1[i] = SENTINEL; }

    uint32_t status = 0xDEADBEEFu;
    gemv_q8_0_accel(W0, Y0, OUT0, w1p, Y1, out1p, nb, rows0, rows1, &status);

    bool ok = true;
    if (status != GEMV_STATUS_DONE) { printf("  FAIL %s: status=%u\n", name, status); ok = false; }
    for (uint32_t r = 0; r < rows0; ++r) check_row(name, r, OUT0[r], &wb0[(size_t)r * nb * GEMV_BLOCK_BYTES], &yb[0], nb, ok);
    for (uint32_t r = 0; r < rows1; ++r) check_row(name, rows0 + r, out1p[r], &wb1[(size_t)r * nb * GEMV_BLOCK_BYTES], &yb[0], nb, ok);

    // nothing outside the requested rows may be written
    const uint32_t touched0 = contiguous ? rows0 + rows1 : rows0;
    const uint32_t touched1 = contiguous ? 0 : rows1;
    for (uint32_t i = touched0; i < GEMV_DEPTH_OUT; ++i)
        if (!same_bits(OUT0[i], SENTINEL)) { printf("  FAIL %s: OUT0[%u] clobbered\n", name, i); ok = false; }
    for (uint32_t i = touched1; i < GEMV_DEPTH_OUT; ++i)
        if (!same_bits(OUT1[i], SENTINEL)) { printf("  FAIL %s: OUT1[%u] clobbered\n", name, i); ok = false; }

    printf("[%s] %-34s nb=%-4u rows=%u+%u\n", ok ? "PASS" : "FAIL", name, nb, rows0, rows1);
    return ok;
}

// Invalid arguments: status must be DONE|ERROR and no output may be touched.
static bool run_invalid(const char *name, uint32_t nb, uint32_t rows0, uint32_t rows1) {
    for (uint32_t i = 0; i < GEMV_DEPTH_OUT; ++i) { OUT0[i] = SENTINEL; OUT1[i] = SENTINEL; }
    uint32_t status = 0xDEADBEEFu;
    gemv_q8_0_accel(W0, Y0, OUT0, W1, Y1, OUT1, nb, rows0, rows1, &status);
    bool ok = (status == (GEMV_STATUS_DONE | GEMV_STATUS_ERROR));
    for (uint32_t i = 0; i < GEMV_DEPTH_OUT; ++i)
        if (!same_bits(OUT0[i], SENTINEL) || !same_bits(OUT1[i], SENTINEL)) ok = false;
    printf("[%s] %-34s status=%u (expect %u)\n", ok ? "PASS" : "FAIL", name, status,
           (unsigned)(GEMV_STATUS_DONE | GEMV_STATUS_ERROR));
    return ok;
}

int main() {
    bool ok = true;
    int calls = 0;
#define RUN(...) do { ok &= run_case(__VA_ARGS__); ++calls; } while (0)
#define RUN_BAD(...) do { ok &= run_invalid(__VA_ARGS__); ++calls; } while (0)

#if defined(__RTL_SIMULATION__) && !defined(GEMV_TB_FULL)
    // ---- co-simulation: 3 small valid calls + 1 invalid call -------------------------
    RUN("ragged tail, engine 0 only", 1, 1, 0, M_RANDOM, 1);            // 34 B -> 3 beats, 14 pad bytes
    RUN("hidden size n=896", 28, 8, 8, M_RANDOM, 2);                     // Qwen2.5-0.5B hidden dim
    RUN("odd split, mixed/subnormal scales", 9, 5, 3, M_MIXED, 3);
    RUN_BAD("invalid nb=0", 0, 4, 4);
#else
    // ---- C simulation: full set -------------------------------------------------------
    RUN("ragged tail, engine 0 only", 1, 1, 0, M_RANDOM, 1);
    RUN("one block per row, 8+8 rows", 1, 8, 8, M_RANDOM, 4);
    RUN("hidden size n=896", 28, 8, 8, M_RANDOM, 2);
    RUN("FFN size n=4864", 152, 8, 8, M_RANDOM, 5);
    RUN("odd split, mixed/subnormal scales", 9, 5, 3, M_MIXED, 3);
    RUN("engine 1 only", 3, 0, 5, M_RANDOM, 6);
    RUN("no rows at all (no-op)", 5, 0, 0, M_RANDOM, 7);
    RUN("max length nb=1024", 1024, 2, 1, M_RANDOM, 8);
    RUN("subnormal fp16 scales", 7, 4, 4, M_SUBNORMAL, 9);
    RUN("extreme values (+/-65504, -128)", 33, 4, 4, M_EXTREME, 10);
    RUN("sparse, zero scales", 16, 6, 6, M_SPARSE, 11);
    RUN("max rows in tb buffer 64+64", 2, 64, 64, M_RANDOM, 12);
    RUN("contiguous matrix split 32/32", 28, 32, 32, M_RANDOM, 13, true);
    RUN("repeat call, other seed", 28, 8, 8, M_RANDOM, 14);               // no state may leak between calls
    RUN_BAD("invalid nb=0", 0, 4, 4);
    RUN_BAD("invalid nb=1025", GEMV_MAX_BLOCKS + 1, 4, 4);
    RUN_BAD("invalid rows0 too large", 4, GEMV_MAX_ROWS + 1, 0);
    RUN_BAD("invalid rows1 too large", 4, 0, GEMV_MAX_ROWS + 1);
    RUN("valid after invalid", 4, 3, 2, M_RANDOM, 15);
#endif

    printf("\n%d calls, %u rows checked, %u rows failed\n", calls, g_stats.rows_checked, g_stats.rows_failed);
    printf("max abs err vs exact(double): %.3e   max rel err: %.3e\n", g_stats.max_abs_exact, g_stats.max_rel_exact);
    printf("max abs err vs ggml(float)  : %.3e   max rel err: %.3e\n", g_stats.max_abs_ggml, g_stats.max_rel_ggml);
    if (ok) {
        printf("*****TEST PASSED*****\n");
        return 0;
    }
    printf("*****TEST FAILED*****\n");
    return 1;
}
