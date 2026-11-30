// tb_qwen_accel.cpp - C simulation / co-simulation testbench for qwen_accel.
//
// Builds a random Q8_0 model (QW_TB_LAYERS layers, QW_TB_VOCAB lm_head rows), packs it with
// qwen_pack.h exactly as the board HAL does, runs several launches through
// the HLS top function and compares logits, residual and the KV rows written
// to the arena against the float reference in qwen_ref.h.
//
//   launch 1: prefill 2 tokens (B=2), logits for the last one
//   launch 2: decode 1 token (B=1) reading the KV rows written by launch 1
//   launch 3: B=2 with only 1 valid token (padding column), logits
//   launch 4: B=2, 2 valid tokens, 2 logit columns
// Under __RTL_SIMULATION__ only launch 2 style (a single decode at pos 0) runs.
#include "qwen_accel.h"
#include "qwen_pack.h"
#include "qwen_ref.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>

#ifndef QW_TB_LAYERS
#define QW_TB_LAYERS 2
#endif
#ifndef QW_TB_VOCAB
#define QW_TB_VOCAB 1024
#endif

static std::vector<uint8_t> raw;          // arena bytes
static uint32_t used = 0;                 // beats

static uint32_t alloc_bytes(uint64_t bytes) {
    const uint32_t idx = used;
    used += (uint32_t)((bytes + 15) / 16);
    used = (used + 255u) & ~255u;
    if ((uint64_t)used * 16 > raw.size()) { fprintf(stderr, "arena too small\n"); exit(2); }
    return idx;
}

static float frand() { return (float)rand() / (float)RAND_MAX; }

static uint8_t *rand_q8(uint32_t rows, uint32_t nb) {
    uint8_t *w = (uint8_t *)malloc((size_t)rows * nb * 34);
    for (size_t b = 0; b < (size_t)rows * nb; ++b) {
        const uint16_t d = qw_f2h(0.001f + 0.003f * frand());
        w[b * 34] = d & 0xff;
        w[b * 34 + 1] = d >> 8;
        for (int t = 0; t < 32; ++t) w[b * 34 + 2 + t] = (uint8_t)(int8_t)((rand() % 41) - 20);
    }
    return w;
}
static float *rand_f(size_t n, float base, float amp) {
    float *p = (float *)malloc(n * 4);
    for (size_t i = 0; i < n; ++i) p[i] = base + amp * (frand() - 0.5f);
    return p;
}

static void place4(const qw_vmat *a, const qw_vmat *b, uint32_t rows_per_eng, uint32_t nb, uint32_t base[4]) {
    base[0] = base[1] = base[2] = base[3] = 0;
    for (uint32_t e = 0; e < QW_NENG; ++e) {
        base[e] = alloc_bytes(qw_engine_bytes(rows_per_eng, nb));
        qw_pack_engine(&raw[(size_t)base[e] * 16], a, b, e, rows_per_eng, nb);
    }
}
static uint32_t place_f(const float *v, size_t n) {
    const uint32_t i = alloc_bytes(n * 4);
    memcpy(&raw[(size_t)i * 16], v, n * 4);
    return i;
}

static void to_beats(const uint8_t *src, beat_t *dst, size_t nbeats) {
    for (size_t i = 0; i < nbeats; ++i) {
        beat_t b = 0;
        for (int k = 0; k < 16; ++k) b.range(8 * k + 7, 8 * k) = src[i * 16 + k];
        dst[i] = b;
    }
}
static void from_beats(const beat_t *src, uint8_t *dst, size_t nbeats) {
    for (size_t i = 0; i < nbeats; ++i)
        for (int k = 0; k < 16; ++k) dst[i * 16 + k] = (uint8_t)src[i].range(8 * k + 7, 8 * k).to_uint();
}

static void make_rope(int pos, float *cs) {
    for (int i = 0; i < 32; ++i) {
        const float th = (float)pos * powf(1.0e6f, -2.0f * (float)i / 64.0f);
        cs[i] = cosf(th);
        cs[32 + i] = sinf(th);
    }
}

static int check(const char *what, const float *got, const float *ref, size_t n, float tol_max, float tol_rms) {
    double mx = 0, se = 0, sr = 0, mref = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = fabs((double)got[i] - (double)ref[i]);
        if (!(d == d)) { printf("  %s: NaN at %zu\n", what, i); return 1; }
        if (d > mx) mx = d;
        se += d * d;
        sr += (double)ref[i] * ref[i];
        if (fabs((double)ref[i]) > mref) mref = fabs((double)ref[i]);
    }
    const double rms = sqrt(se / n), rrms = sqrt(sr / n);
    const bool ok = mx <= tol_max * mref && rms <= tol_rms * rrms;
    printf("  %-22s max_abs=%.3g (%.2g of max|ref|)  rms_rel=%.3g  %s\n", what, mx, mx / (mref > 0 ? mref : 1),
           rms / (rrms > 0 ? rrms : 1), ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    const int L = QW_TB_LAYERS;
    const uint32_t V = QW_TB_VOCAB;
    srand(12345);
    raw.assign((size_t)QW_DEPTH_MEM * 16, 0);
    used = 256;

    qw_ref_model m;
    memset(&m, 0, sizeof(m));
    m.L = L; m.V = V; m.eps = 1e-6f;

    uint32_t tab[QW_MAXLAYERS][QW_TAB_STRIDE];
    memset(tab, 0, sizeof(tab));
    const uint32_t maxcells = 16;
    for (int l = 0; l < L; ++l) {
        qw_ref_layer &w = m.l[l];
        w.q = rand_q8(896, 28); w.k = rand_q8(128, 28); w.v = rand_q8(128, 28); w.o = rand_q8(896, 28);
        w.gate = rand_q8(4864, 28); w.up = rand_q8(4864, 28); w.down = rand_q8(896, 152);
        w.anw = rand_f(896, 1.0f, 0.2f); w.fnw = rand_f(896, 1.0f, 0.2f);
        w.bq = rand_f(896, 0.0f, 0.2f); w.bk = rand_f(128, 0.0f, 0.2f); w.bv = rand_f(128, 0.0f, 0.2f);

        qw_vmat qkv = {{w.q, w.k, w.v}, {896, 128, 128}, 28 * 34};
        qw_vmat o = {{w.o, 0, 0}, {896, 0, 0}, 28 * 34};
        qw_vmat g = {{w.gate, 0, 0}, {4864, 0, 0}, 28 * 34};
        qw_vmat u = {{w.up, 0, 0}, {4864, 0, 0}, 28 * 34};
        qw_vmat d = {{w.down, 0, 0}, {896, 0, 0}, 152 * 34};
        place4(&qkv, NULL, QW_QKV_ROWS / QW_NENG, 28, &tab[l][QW_T_WQKV]);
        place4(&o, NULL, 896 / QW_NENG, 28, &tab[l][QW_T_WO]);
        place4(&g, &u, 2 * (4864 / QW_NENG), 28, &tab[l][QW_T_WGU]);
        place4(&d, NULL, 896 / QW_NENG, 152, &tab[l][QW_T_WD]);
        tab[l][QW_T_ANW] = place_f(w.anw, 896);
        tab[l][QW_T_FNW] = place_f(w.fnw, 896);
        float qb[1152];
        memcpy(qb, w.bq, 896 * 4); memcpy(qb + 896, w.bk, 128 * 4); memcpy(qb + 1024, w.bv, 128 * 4);
        tab[l][QW_T_QKVB] = place_f(qb, 1152);
        tab[l][QW_T_KC] = alloc_bytes(maxcells * 256);
        tab[l][QW_T_VC] = alloc_bytes(maxcells * 256);
    }
    m.lm = rand_q8(V, 28);
    m.onorm = rand_f(896, 1.0f, 0.2f);
    qw_vmat lm = {{m.lm, 0, 0}, {V, 0, 0}, 28 * 34};
    uint32_t wlm[4];
    place4(&lm, NULL, V / QW_NENG, 28, wlm);
    const uint32_t fnorm = place_f(m.onorm, 896);

    std::vector<beat_t> mem((size_t)QW_DEPTH_MEM);
    std::vector<beat_t> io(QW_DEPTH_IO), ctl(QW_DEPTH_CTL);
    to_beats(raw.data(), mem.data(), (size_t)used);

    // reference KV
    std::vector<uint16_t> rk[QW_MAXLAYERS], rv[QW_MAXLAYERS];
    uint16_t *kcp[QW_MAXLAYERS], *vcp[QW_MAXLAYERS];
    for (int l = 0; l < L; ++l) {
        rk[l].assign(maxcells * 128, 0); rv[l].assign(maxcells * 128, 0);
        kcp[l] = rk[l].data(); vcp[l] = rv[l].data();
    }

    int fails = 0;
    int pos = 0;
    struct Case { int B, ntok, nout; int outidx[4]; const char *name; };
#ifdef __RTL_SIMULATION__
    const Case cases[] = {{1, 1, 1, {0, 0, 0, 0}, "decode pos 0"}};
#else
    const Case cases[] = {
        {2, 2, 1, {1, 0, 0, 0}, "prefill 2 tokens, logits of token 1"},
        {1, 1, 1, {0, 0, 0, 0}, "decode 1 token from cached KV"},
        {2, 1, 1, {0, 0, 0, 0}, "B=2 with one valid token"},
        {2, 2, 2, {0, 1, 0, 0}, "B=2, two logit columns"},
        {2, 2, 1, {1, 0, 0, 0}, "B=2 again, KV from two earlier launches"},
    };
#endif
    for (unsigned ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case &c = cases[ci];
        printf("launch %u: %s (pos0=%d)\n", ci + 1, c.name, pos);
        std::vector<uint32_t> mb(QW_MBOX_WORDS + 16, 0);
        mb[QW_W_MAGIC] = QW_MAGIC; mb[QW_W_SEQ] = 100 + ci;
        mb[QW_W_NTOK] = c.ntok; mb[QW_W_B] = c.B; mb[QW_W_POS0] = pos; mb[QW_W_NOUT] = c.nout;
        for (int k = 0; k < 4; ++k) mb[QW_W_OUTIDX + k] = c.outidx[k];
        mb[QW_W_NLAYERS] = L; mb[QW_W_VROWS] = V; mb[QW_W_EPS] = qw_f2u(m.eps);
        mb[QW_W_FLAGS] = 1; mb[QW_W_FNORM] = fnorm;
        for (int e = 0; e < QW_NENG; ++e) mb[QW_W_WLM + e] = wlm[e];
        float x[4 * 896], xr[4 * 896], rope[4 * 64];
        memset(x, 0, sizeof(x));
        for (int t = 0; t < c.ntok; ++t)
            for (int i = 0; i < 896; ++i) x[t * 896 + i] = 2.0f * (frand() - 0.5f);
        for (int t = 0; t < c.B; ++t) make_rope(pos + (t < c.ntok ? t : 0), rope + t * 64);
        memcpy(&mb[QW_W_ROPE], rope, sizeof(rope));
        memcpy(&mb[QW_W_X], x, sizeof(x));
        for (int l = 0; l < L; ++l) memcpy(&mb[QW_W_TABLE + l * QW_TAB_STRIDE], tab[l], QW_TAB_STRIDE * 4);
        mb[QW_W_STATUS] = 0;
        to_beats((const uint8_t *)mb.data(), ctl.data(), (QW_MBOX_WORDS + 3) / 4);

        qwen_accel(mem.data(), mem.data(), mem.data(), mem.data(), io.data(), ctl.data());

        std::vector<uint8_t> back((QW_MBOX_WORDS + 3) / 4 * 16);
        from_beats(ctl.data(), back.data(), (QW_MBOX_WORDS + 3) / 4);
        const uint32_t *bw = (const uint32_t *)back.data();
        if (bw[QW_W_STATUS] != QW_ST_OK || bw[QW_W_STATUS + 1] != 100 + ci) {
            printf("  FAIL: status word 0x%08x seq %u\n", bw[QW_W_STATUS], bw[QW_W_STATUS + 1]);
            ++fails;
            continue;
        }

        // reference
        memcpy(xr, x, sizeof(x));
        std::vector<float> rl((size_t)(c.nout ? c.nout : 1) * V);
        qw_ref_forward(&m, kcp, vcp, xr, c.ntok, pos, rope, c.nout, c.outidx, rl.data());
        fails += check("residual after layers", (const float *)&bw[QW_W_X], xr, (size_t)c.ntok * 896, 0.02f, 0.005f);
        if (c.nout) {
            std::vector<uint8_t> lb((size_t)c.nout * V / 4 * 16 + 16);
            const unsigned bo = c.nout > 1 ? 2 : 1;
            from_beats(io.data(), lb.data(), (size_t)bo * V / 4);
            fails += check("logits", (const float *)lb.data(), rl.data(), (size_t)c.nout * V, 0.05f, 0.01f);
        }
        for (int l = 0; l < L; ++l) {
            std::vector<uint8_t> kb(maxcells * 256), vb(maxcells * 256);
            from_beats(&mem[tab[l][QW_T_KC]], kb.data(), maxcells * 16);
            from_beats(&mem[tab[l][QW_T_VC]], vb.data(), maxcells * 16);
            std::vector<float> kg, kr, vg, vr;
            for (int t = 0; t < c.ntok; ++t)
                for (int i = 0; i < 128; ++i) {
                    const size_t o = (size_t)(pos + t) * 128 + i;
                    kg.push_back(qw_h2f(((const uint16_t *)kb.data())[o])); kr.push_back(qw_h2f(rk[l][o]));
                    vg.push_back(qw_h2f(((const uint16_t *)vb.data())[o])); vr.push_back(qw_h2f(rv[l][o]));
                }
            char nm[32];
            snprintf(nm, sizeof(nm), "K rows layer %d", l);
            fails += check(nm, kg.data(), kr.data(), kg.size(), 0.05f, 0.02f);
            snprintf(nm, sizeof(nm), "V rows layer %d", l);
            fails += check(nm, vg.data(), vr.data(), vg.size(), 0.05f, 0.02f);
        }
        pos += c.ntok;
    }
    printf(fails ? "TEST FAILED (%d checks)\n" : "TEST PASSED\n", fails);
    return fails ? 1 : 0;
}
