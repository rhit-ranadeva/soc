/*
 * sim_attn_device.c - simulated /dev/gemv_attn for host tests of attn_hal.c (compile the HAL with -DATTN_SIM).
 * Models the register page, the query / result windows, KV windows in "physical" memory, and the IP: probe job
 * (n_pos = 0), and attention over K/V read through the bus addresses (plain softmax in double precision).
 * Failure injection: SIM_ATTN_FAIL_JOB=n (n-th job reports an error), SIM_ATTN_HANG_JOB=n (never completes),
 * SIM_ATTN_MAXCTX=m (context limit reported by the probe, default 1024).
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "attn_uapi.h"

#define SIM_FD 1003
#define PAGE 4096u

static uint8_t *phys;
static size_t phys_size = (size_t) 128 << 20, bump = PAGE;
static uint64_t q_off, out_off;
static uint32_t regs[64];
static int done_flag;
static unsigned jobs, nkv, maxctx = 1024;
static int fail_job = -1, hang_job = -1;
static struct { uint64_t off, size; } kvw[ATTN_MAX_KV_WINDOWS];

static uint64_t phys_alloc(size_t n) {
    const uint64_t o = bump;
    bump += (n + PAGE - 1) / PAGE * PAGE;
    if (bump > phys_size) { fprintf(stderr, "sim: out of simulated memory\n"); exit(3); }
    return o;
}

static float h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? 0.0f : ldexpf(1.0f + m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}

static uint64_t reg64(unsigned off) { return regs[off / 4] | ((uint64_t) regs[off / 4 + 1] << 32); }

static void compute(unsigned n_pos, float scale, uint64_t kb, uint64_t vb) {
    const uint16_t *q = (const uint16_t *) (phys + q_off);
    float *out = (float *) (phys + out_off);
    static double s[1024 * 4 + 64];
    for (unsigned h = 0; h < 16; ++h) {
        const unsigned g = h / 4;
        double mx = -1e300, l = 0;
        for (unsigned p = 0; p < n_pos; ++p) {
            const uint16_t *k = (const uint16_t *) (phys + kb + (uint64_t) p * 1024 + g * 256);
            double d = 0;
            for (unsigned t = 0; t < 128; ++t) d += (double) h2f(q[h * 128 + t]) * h2f(k[t]);
            s[p] = d * scale;
            if (s[p] > mx) mx = s[p];
        }
        for (unsigned p = 0; p < n_pos; ++p) { s[p] = exp(s[p] - mx); l += s[p]; }
        for (unsigned t = 0; t < 128; ++t) {
            double a = 0;
            for (unsigned p = 0; p < n_pos; ++p) {
                const uint16_t *v = (const uint16_t *) (phys + vb + (uint64_t) p * 1024 + g * 256);
                a += s[p] * h2f(v[t]);
            }
            out[h * 128 + t] = (float) (a / l);
        }
    }
}

uint32_t attn_sim_rd32(unsigned off) {
    if (off == ATTN_R_CTRL) {
        const uint32_t v = 4u | (done_flag ? 2u : 0u);
        done_flag = 0;
        return v;
    }
    return regs[off / 4];
}

void attn_sim_wr32(unsigned off, uint32_t v) {
    regs[off / 4] = v;
    if (off == ATTN_R_CTRL && (v & 1u)) {
        const uint32_t n = regs[ATTN_R_NPOS / 4];
        float scale;
        ++jobs;
        if (n == 0) {
            regs[ATTN_R_STATUS / 4] = (0x4154u << 16) | maxctx;
        } else if (n > maxctx || (int) jobs == fail_job) {
            regs[ATTN_R_STATUS / 4] = 0x80000001u;
        } else {
            if ((int) jobs == hang_job) return;
            memcpy(&scale, &regs[ATTN_R_SCALE / 4], 4);
            compute(n, scale, reg64(ATTN_R_K), reg64(ATTN_R_V));
            regs[ATTN_R_STATUS / 4] = 1;
        }
        done_flag = 1;
    }
}

int __wrap_open(const char *path, int flags, ...) {
    (void) flags;
    if (strcmp(path, ATTN_DEVICE) != 0) { errno = ENOENT; return -1; }
    if (!phys) {
        const char *e;
        if (posix_memalign((void **) &phys, 4096, phys_size)) exit(3);       /* like mmap: page aligned */
        memset(phys, 0, phys_size);
        q_off = phys_alloc(PAGE);
        out_off = phys_alloc(2 * PAGE);
        if ((e = getenv("SIM_ATTN_FAIL_JOB"))) fail_job = atoi(e);
        if ((e = getenv("SIM_ATTN_HANG_JOB"))) hang_job = atoi(e);
        if ((e = getenv("SIM_ATTN_MAXCTX"))) maxctx = (unsigned) atoi(e);
        fprintf(stderr, "sim: simulated %s (context limit %u)\n", ATTN_DEVICE, maxctx);
    }
    return SIM_FD;
}

int __wrap_ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (fd != SIM_FD) { errno = ENOTTY; return -1; }
    switch (req) {
    case ATTN_IOC_INFO: {
        struct attn_info *i = arg;
        memset(i, 0, sizeof(*i));
        i->q_dma = q_off; i->out_dma = out_off; i->q_size = PAGE; i->out_size = 2 * PAGE; i->regs_size = PAGE;
        i->version = ATTN_UAPI_VERSION; i->out_cached = 1;
        return 0;
    }
    case ATTN_IOC_KV_ALLOC: {
        struct attn_kv_alloc *a = arg;
        if (nkv >= ATTN_MAX_KV_WINDOWS || !a->size) { errno = EINVAL; return -1; }
        a->size = (a->size + PAGE - 1) / PAGE * PAGE;
        kvw[nkv].off = phys_alloc(a->size);
        kvw[nkv].size = a->size;
        a->dma = kvw[nkv].off;
        a->index = nkv++;
        return 0;
    }
    case ATTN_IOC_SYNC_OUT:
        return 0;
    default:
        errno = ENOTTY;
        return -1;
    }
}

void *__wrap_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void) addr; (void) prot; (void) flags;
    if (fd != SIM_FD) return MAP_FAILED;
    const long page = sysconf(_SC_PAGESIZE);
    const long sel = off / page;
    if (sel == ATTN_MMAP_REGS) return calloc(1, len);
    if (sel == ATTN_MMAP_Q) return phys + q_off;
    if (sel == ATTN_MMAP_OUT) return phys + out_off;
    if (sel >= ATTN_MMAP_KV0 && sel < ATTN_MMAP_KV0 + (long) nkv && len <= kvw[sel - ATTN_MMAP_KV0].size)
        return phys + kvw[sel - ATTN_MMAP_KV0].off;
    errno = EINVAL;
    return MAP_FAILED;
}
