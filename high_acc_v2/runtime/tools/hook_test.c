/*
 * hook_test.c - real ggml MUL_MAT graphs (Q4_K weights in a WEIGHTS-usage CPU buffer) through the patched
 * ggml-cpu hook and the v2 HAL against tools/sim_device.c, compared with ggml's own CPU dot products.
 * Built by tools/test_v2.sh (x86); not part of the board build.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

static uint64_t rs = 88172645463325252ull;
static float frand(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float) ((rs >> 11) & 0xffffff) / 8388608.0f - 1.0f;
}

static int run(enum ggml_type wt, int64_t K, int64_t rows, int64_t ncols, int nthreads) {
    struct ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    struct ggml_context *cw = ggml_init(ip), *cx = ggml_init(ip), *cg = ggml_init(ip);
    struct ggml_tensor *w = ggml_new_tensor_2d(cw, wt, K, rows);
    struct ggml_tensor *x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, ncols);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, cpu);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, cpu);
    float *wf = malloc((size_t) K * rows * sizeof(float)), *xf = malloc((size_t) K * ncols * sizeof(float));
    int64_t i, r, c;
    int bad = 0;

    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (i = 0; i < K * rows; i++) wf[i] = frand() * (0.5f + (float) ((i / 256) % 5));
    for (i = 0; i < K * ncols; i++) xf[i] = frand() * (1.0f + 3.0f * (float) ((i / 256) % 3));
    {
        void *q = malloc(ggml_nbytes(w));
        ggml_quantize_chunk(wt, wf, q, 0, rows, K, NULL);
        ggml_backend_tensor_set(w, q, 0, ggml_nbytes(w));
        free(q);
    }
    ggml_backend_tensor_set(x, xf, 0, ggml_nbytes(x));

    struct ggml_tensor *y = ggml_mul_mat(cg, w, x);
    struct ggml_cgraph *gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_cpu_set_n_threads(cpu, nthreads);
    ggml_backend_graph_compute(cpu, gf);

    {
        const struct ggml_type_traits_cpu *tw = ggml_get_type_traits_cpu(wt);
        const struct ggml_type_traits_cpu *tq = ggml_get_type_traits_cpu(tw->vec_dot_type);
        uint8_t *q = malloc(ggml_row_size(tw->vec_dot_type, K));
        float *out = malloc((size_t) rows * ncols * sizeof(float));
        double worst = 0;
        ggml_backend_tensor_get(y, out, 0, ggml_nbytes(y));
        for (c = 0; c < ncols; c++) {
            tq->from_float(xf + c * K, q, K);
            for (r = 0; r < rows; r++) {
                float ref = 0;
                const float got = out[c * rows + r];
                tw->vec_dot((int) K, &ref, 0, (const char *) w->data + r * w->nb[1], 0, q, 0, 1);
                const double e = fabs((double) got - (double) ref);
                if (!(e <= 3e-5 * fabs((double) ref) + 3e-4)) {
                    if (bad < 3) printf("    MISMATCH row %lld col %lld: got %.7g ref %.7g\n", (long long) r, (long long) c, got, ref);
                    bad++;
                }
                if (e > worst) worst = e;
            }
        }
        free(q); free(out);
        printf("%s %-5s K=%-5lld rows=%-6lld cols=%-2lld threads=%d  worst abs err %.2e\n", bad ? "FAIL" : "ok  ",
               ggml_type_name(wt), (long long) K, (long long) rows, (long long) ncols, nthreads, worst);
    }
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(bw);
    ggml_backend_buffer_free(bx);
    ggml_backend_free(cpu);
    ggml_free(cw); ggml_free(cx); ggml_free(cg);
    free(wf); free(xf);
    return bad ? 1 : 0;
}

int main(void) {
    int fails = 0;
    ggml_cpu_init();
    fails += run(GGML_TYPE_Q4_K, 1536, 100, 1, 1);
    fails += run(GGML_TYPE_Q4_K, 1536, 20000, 1, 1);      /* 3 chunks: pipelined, double-buffered results */
    fails += run(GGML_TYPE_Q4_K, 1536, 20000, 2, 1);      /* two vectors per job */
    fails += run(GGML_TYPE_Q4_K, 3072, 3001, 3, 4);       /* odd rows, a column pair and a single, 4 threads */
    fails += run(GGML_TYPE_Q4_K, 1536, 2049, 5, 2);
    fails += run(GGML_TYPE_Q4_K, 256 * 18, 777, 1, 1);
    fails += run(GGML_TYPE_Q6_K, 1024, 64, 1, 1);          /* not offloaded: must still be right */
    printf("%s\n", fails ? "V2 HOOK TEST FAILED" : "V2 HOOK TEST PASSED");
    return fails ? 1 : 0;
}
