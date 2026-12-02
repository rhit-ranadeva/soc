/*
 * attn_test.c - real ggml flash-attention graphs through the patched ggml-cpu hook, the HAL and the simulated IP,
 * compared with ggml's own CPU kernel on identical data.  The KV cache of the "hook" graph is allocated the way
 * llama.cpp does it (ggml_attn_kv_hint = 1 around the allocation); the reference graph uses ordinary memory, which
 * the hook declines, so ggml's CPU kernel computes it.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

extern int ggml_attn_kv_hint;

#define DK 128
#define HQ 16
#define HKV 4
#ifndef GGML_KQ_MASK_PAD
#define GGML_KQ_MASK_PAD 64
#endif

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static float frand(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float) ((rs >> 11) & 0xffffff) / 8388608.0f - 1.0f;
}

struct cache { struct ggml_context *ctx; ggml_backend_buffer_t buf; struct ggml_tensor *k, *v; };

static struct cache make_cache(ggml_backend_t cpu, int64_t kv_size, int in_window) {
    struct ggml_init_params ip = { 8 * ggml_tensor_overhead(), NULL, true };
    struct cache c;
    c.ctx = ggml_init(ip);
    c.k = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, HKV * DK, kv_size);
    c.v = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, HKV * DK, kv_size);
    ggml_attn_kv_hint = in_window;                      // exactly what the patched llama-kv-cache.cpp does
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, cpu);
    ggml_attn_kv_hint = 0;
    return c;
}

/* run one attention node; mask_hole != 0 puts a -inf into the valid prefix (a pattern the hook must decline) */
static int run(int64_t n_kv, int64_t n_tok, int64_t first_len, int nthreads, int mask_hole) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    struct cache a = make_cache(cpu, n_kv, 1), b = make_cache(cpu, n_kv, 0);
    struct ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    struct ggml_context *ci = ggml_init(ip), *cg = ggml_init(ip);
    const int64_t pad_tok = GGML_PAD(n_tok, GGML_KQ_MASK_PAD);
    struct ggml_tensor *q3 = ggml_new_tensor_3d(ci, GGML_TYPE_F32, DK, HQ, n_tok);
    struct ggml_tensor *mask = ggml_new_tensor_2d(ci, GGML_TYPE_F16, n_kv, pad_tok);
    ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors(ci, cpu);
    size_t i, nbytes = ggml_nbytes(a.k);
    uint16_t *mk = malloc(ggml_nbytes(mask));
    float *qf = malloc(ggml_nbytes(q3));
    int bad = 0;
    int64_t t, p;

    /* identical random half data in both caches (rows beyond the valid length too, they must not matter) */
    {
        uint16_t *ka = a.k->data, *va = a.v->data, *kb = b.k->data, *vb = b.v->data;
        for (i = 0; i < nbytes / 2; i++) {
            float x = frand() * 1.5f, y = frand();
            ggml_fp16_t hx = ggml_fp32_to_fp16(fabsf(x) < 1e-3f ? 0.0f : x), hy = ggml_fp32_to_fp16(fabsf(y) < 1e-3f ? 0.0f : y);
            ka[i] = kb[i] = hx;
            va[i] = vb[i] = hy;
        }
    }
    for (i = 0; i < ggml_nelements(q3); i++) qf[i] = frand() * 2.0f;
    ggml_backend_tensor_set(q3, qf, 0, ggml_nbytes(q3));
    for (t = 0; t < pad_tok; t++) {
        for (p = 0; p < n_kv; p++) {
            const int valid = t < n_tok && p < first_len + t;
            mk[t * n_kv + p] = valid ? 0x0000 : 0xFC00;                      // 0 / -inf
        }
    }
    if (mask_hole && first_len > 2) mk[1] = 0xFC00;
    ggml_backend_tensor_set(mask, mk, 0, ggml_nbytes(mask));

    struct ggml_tensor *qp = ggml_permute(cg, q3, 0, 2, 1, 3);               // [DK, n_tok, HQ] as in the model graphs
    struct ggml_tensor *ya, *yb;
    {
        struct ggml_tensor *ka = ggml_view_3d(cg, a.k, DK, n_kv, HKV, a.k->nb[1], DK * 2, 0);
        struct ggml_tensor *va = ggml_view_3d(cg, a.v, DK, n_kv, HKV, a.v->nb[1], DK * 2, 0);
        struct ggml_tensor *kb = ggml_view_3d(cg, b.k, DK, n_kv, HKV, b.k->nb[1], DK * 2, 0);
        struct ggml_tensor *vb = ggml_view_3d(cg, b.v, DK, n_kv, HKV, b.v->nb[1], DK * 2, 0);
        ya = ggml_flash_attn_ext(cg, qp, ka, va, mask, 0.0078125f, 0.0f, 0.0f);
        yb = ggml_flash_attn_ext(cg, qp, kb, vb, mask, 0.0078125f, 0.0f, 0.0f);
    }
    struct ggml_cgraph *gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, ya);
    ggml_build_forward_expand(gf, yb);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_cpu_set_n_threads(cpu, nthreads);
    ggml_backend_graph_compute(cpu, gf);

    {
        const size_t n = ggml_nelements(ya);
        float *oa = malloc(n * 4), *ob = malloc(n * 4);
        double worst = 0, mxabs = 0;
        ggml_backend_tensor_get(ya, oa, 0, n * 4);
        ggml_backend_tensor_get(yb, ob, 0, n * 4);
        for (i = 0; i < n; i++) {
            const double e = fabs((double) oa[i] - (double) ob[i]);
            if (e > worst) worst = e;
            if (fabs(ob[i]) > mxabs) mxabs = fabs(ob[i]);
        }
        bad = !(worst <= 3e-5 * (1.0 + mxabs));
        printf("%s kv=%-5lld tokens=%-3lld first_len=%-4lld threads=%d%s  worst abs diff vs ggml CPU %.2e (max |out| %.3f)\n",
               bad ? "FAIL" : "ok  ", (long long) n_kv, (long long) n_tok, (long long) first_len, nthreads,
               mask_hole ? " mask-hole" : "", worst, mxabs);
        free(oa); free(ob);
    }
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(bi); ggml_backend_buffer_free(a.buf); ggml_backend_buffer_free(b.buf);
    ggml_free(ci); ggml_free(cg); ggml_free(a.ctx); ggml_free(b.ctx);
    ggml_backend_free(cpu);
    free(mk); free(qf);
    return bad;
}

int main(void) {
    int fails = 0;
    ggml_cpu_init();
    fails += run(256, 1, 20, 1, 0);        // decode at 20 tokens of context
    fails += run(256, 1, 130, 1, 0);       // decode at 130
    fails += run(256, 1, 256, 1, 0);       // full padded window
    fails += run(1024, 1, 1000, 1, 0);     // the grader's -c 1024
    fails += run(256, 5, 10, 1, 0);        // prompt tokens: causal rows of different length
    fails += run(512, 32, 100, 3, 0);      // a 32-token ubatch, 3 threads
    fails += run(256, 1, 50, 2, 1);        // irregular mask: the hook must hand it to the CPU
    printf("%s\n", fails ? "ATTN TEST FAILED" : "ATTN TEST PASSED");
    return fails ? 1 : 0;
}
