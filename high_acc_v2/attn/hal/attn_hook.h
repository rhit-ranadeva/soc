/*
 * attn_hook.h - ggml-cpu hook: run GGML_OP_FLASH_ATTN_EXT on the attention IP.
 * Included by apply_attn.py into ggml/src/ggml-cpu/ggml-cpu.c before the compute dispatcher; attn_try() is called
 * from the FLASH_ATTN_EXT case of ggml_compute_forward().
 *
 * What it takes over (everything else stays on the ggml CPU kernel, unchanged):
 *   Q F32 [128, N, 16, 1], K and V half views of a KV cache that lives in an attention window (see attn_kv_alloc),
 *   mask half, no sinks / row indirection / bias, no ALiBi, no soft cap, one sequence.
 * Per query token one IP job (one layer): the valid context length is read from the mask row (leading zeros, then
 * -inf); any other mask pattern, or a failure, leaves the node to the CPU.
 *
 * The compute threads must all pass the same barriers, so attn_candidate() uses only data that cannot change
 * between the threads of one node (tensor shapes, KV window table, "dead" flag set before the barrier).
 */
#ifndef ATTN_HOOK_H
#define ATTN_HOOK_H

#include "attn_hal.h"

extern void * (*ggml_attn_kv_alloc_hook)(size_t size);
extern int ggml_attn_kv_hint;

__attribute__((constructor)) static void attn_register_kv_hook(void) {
    ggml_attn_kv_alloc_hook = attn_kv_alloc;      // returns NULL when there is no attention device
}

static volatile int attn_shared_ok;
// With GGML_ATTN_FPGA_PROFILE=1 the first reason a node is left to the CPU is printed (once per reason).
static bool attn_no(const char * why) {
    static const char * seen[16];
    static int n_seen;
    if (attn_hal_profile()) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == why) {
                return false;
            }
        }
        if (n_seen < 16) {
            seen[n_seen++] = why;
            fprintf(stderr, "attn: node stays on the CPU: %s\n", why);
        }
    }
    return false;
}
#define ATTN_MAX_TOKENS 4096

static bool attn_candidate(const struct ggml_tensor * dst) {
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    float max_bias, softcap;

    if (!attn_hal_available()) {
        return false;
    }
    if (!q || !k || !v || !mask) {
        return attn_no("no mask (or missing input)");
    }
    if (dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7]) {
        return attn_no("sinks / row indirection / bias present");
    }
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return attn_no("ALiBi or logit soft cap");
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return attn_no("tensor types (need F32 q, F16 K/V/mask)");
    }
    if (q->ne[0] != ATTN_DK || k->ne[0] != ATTN_DK || v->ne[0] != ATTN_DK || q->ne[2] != ATTN_HQ ||
        k->ne[2] != ATTN_HKV || v->ne[2] != ATTN_HKV || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        q->ne[1] < 1 || q->ne[1] > ATTN_MAX_TOKENS) {
        return attn_no("shape (need head dim 128, 16 q heads, 4 kv heads, one sequence)");
    }
    if (q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 || k->nb[1] != (size_t) ATTN_HKV * ATTN_DK * 2 ||
        v->nb[1] != k->nb[1] || k->nb[2] != (size_t) ATTN_DK * 2 || v->nb[2] != k->nb[2] || mask->nb[0] != 2 ||
        mask->ne[0] < k->ne[1] || dst->nb[0] != 4 || dst->nb[1] != (size_t) ATTN_DK * 4 || dst->ne[1] != ATTN_HQ ||
        dst->ne[2] != q->ne[1]) {
        return attn_no("strides (KV rows must be 4 heads x 128 halves, contiguous)");
    }
    uint64_t bus;
    if (!(attn_bus(k->data, (size_t) k->ne[1] * k->nb[1], &bus) && attn_bus(v->data, (size_t) v->ne[1] * v->nb[1], &bus))) {
        return attn_no("K/V are not in an attention window");
    }
    return true;
}

static bool attn_run_node(struct ggml_tensor * dst) {
    static uint32_t npos[ATTN_MAX_TOKENS];
    const struct ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    const int64_t n_tok = q->ne[1], n_kv = k->ne[1];
    uint64_t kb, vb;
    float scale, out[ATTN_HQ * ATTN_DK];
    uint16_t q16[ATTN_HQ * ATTN_DK];

    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    for (int64_t i = 0; i < n_tok; ++i) {
        const uint16_t * row = (const uint16_t *) ((const char *) mask->data + i * mask->nb[1]);
        int64_t c = 0;
        while (c < n_kv && row[c] == 0x0000) {
            ++c;
        }
        for (int64_t t = c; t < n_kv; ++t) {
            if (row[t] != 0xFC00) {                 // anything but -inf after the valid prefix: not plain causal
                return attn_no("mask is not plain causal");
            }
        }
        if (c < 1 || (uint64_t) c > attn_max_ctx()) {
            return attn_no("context longer than the IP supports (or empty)");
        }
        npos[i] = (uint32_t) c;
    }
    if (!attn_bus(k->data, (size_t) n_kv * k->nb[1], &kb) || !attn_bus(v->data, (size_t) n_kv * v->nb[1], &vb)) {
        return attn_no("K/V window lookup failed");
    }
    for (int64_t i = 0; i < n_tok; ++i) {
        for (int h = 0; h < ATTN_HQ; ++h) {
            ggml_cpu_fp32_to_fp16((const float *) ((const char *) q->data + i * q->nb[1] + h * q->nb[2]),
                                  (ggml_fp16_t *) (q16 + h * ATTN_DK), ATTN_DK);
        }
        if (!attn_job(kb, vb, q16, npos[i], scale, out)) {
            return attn_no("the IP job failed");
        }
        memcpy((char *) dst->data + (size_t) i * ATTN_HQ * dst->nb[1], out, sizeof(out));
    }
    return true;
}

// returns 1 if dst was computed (all threads call this: it contains barriers)
static int attn_try(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const bool cand = !params->use_ref && attn_candidate(dst);
    if (!cand) {
        return 0;
    }
    if (params->ith == 0) {
        attn_shared_ok = attn_run_node(dst) ? 1 : 0;
    }
    ggml_barrier(params->threadpool);
    const int ok = attn_shared_ok;
    ggml_barrier(params->threadpool);
    return ok;
}

#endif
