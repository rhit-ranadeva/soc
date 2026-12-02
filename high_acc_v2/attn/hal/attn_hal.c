/*
 * attn_hal.c - user space side of the attention IP (see attn_drv.c).  No system call per job.
 *
 * Environment: GGML_ATTN_FPGA=0 disables the attention offload; GGML_ATTN_FPGA_PROFILE=1 prints statistics at exit;
 * GGML_ATTN_SYNC=ioctl forces the ioctl result invalidation.  Compile with -DATTN_SIM for host tests
 * (register accesses and the device calls then go to tools/sim_attn_device.c).
 */
#include "attn_hal.h"
#include "attn_uapi.h"

#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifdef ATTN_SIM
extern uint32_t attn_sim_rd32(unsigned off);
extern void attn_sim_wr32(unsigned off, uint32_t v);
#define RD32(off) attn_sim_rd32(off)
#define WR32(off, v) attn_sim_wr32((off), (v))
#else
#define RD32(off) (regs[(off) / 4])
#define WR32(off, v) (regs[(off) / 4] = (v))
#endif

#define ATTN_ID_TAG 0x4154u
#define JOB_TIMEOUT_NS 2000000000ull

struct window { uint8_t *va; uint64_t dma; size_t size; };

static int device = -1;
static bool tried, ready, enabled = true, profile, dead, sync_ioctl;
static volatile uint32_t *regs;
static uint8_t *qwin, *outwin;
static unsigned line;
static uint32_t max_ctx;
static struct window kv[ATTN_MAX_KV_WINDOWS];
static unsigned nkv;
static struct { uint64_t jobs, positions, q_ns, wait_ns, out_ns, total_ns; } st;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t) t.tv_sec * 1000000000u + (uint64_t) t.tv_nsec;
}

static inline void dsb_sy(void) {
#ifdef __aarch64__
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

#ifdef __aarch64__
static sigjmp_buf dc_jump;
static void on_sigill(int s) { (void) s; siglongjmp(dc_jump, 1); }
static bool dc_allowed(void *p) {
    struct sigaction sa, old;
    bool ok = false;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigill;
    sa.sa_flags = SA_NODEFER;
    sigaction(SIGILL, &sa, &old);
    if (sigsetjmp(dc_jump, 1) == 0) {
        __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
        ok = true;
    }
    sigaction(SIGILL, &old, NULL);
    return ok;
}
#endif

static void invalidate(const void *p, size_t n) {
    if (sync_ioctl) {
        struct attn_sync s = { (uint64_t) ((const uint8_t *) p - outwin), n };
        ioctl(device, ATTN_IOC_SYNC_OUT, &s);
        return;
    }
#ifdef __aarch64__
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) (line - 1);
    const uintptr_t e = (uintptr_t) p + n;
    for (; a < e; a += line) {
        __asm__ volatile("dc civac, %0" : : "r"(a) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void) p; (void) n;
#endif
}

static void finish(void) {
    if (profile && ready) {
        fprintf(stderr, "attn_hal: jobs=%llu positions=%llu total_ms=%.1f | q copy %.1f, waiting %.1f, result copy %.1f | avg %.1f us per job\n",
                (unsigned long long) st.jobs, (unsigned long long) st.positions, st.total_ns / 1e6, st.q_ns / 1e6,
                st.wait_ns / 1e6, st.out_ns / 1e6, st.jobs ? st.total_ns / 1e3 / (double) st.jobs : 0.0);
    }
}

static bool open_device(void) {
    const long page = sysconf(_SC_PAGESIZE);
    struct attn_info info;
    void *r, *q, *o;
    uint32_t id;
    const char *e;

    if (tried) {
        return ready;
    }
    tried = true;
    if ((e = getenv("GGML_ATTN_FPGA")) && strcmp(e, "0") == 0) {
        enabled = false;
        return false;
    }
    profile = (e = getenv("GGML_ATTN_FPGA_PROFILE")) && strcmp(e, "0") != 0;
    device = open(ATTN_DEVICE, O_RDWR | O_CLOEXEC);
    if (device < 0) {
        return false;
    }
    if (ioctl(device, ATTN_IOC_INFO, &info) < 0 || info.version != ATTN_UAPI_VERSION) {
        return false;
    }
    r = mmap(NULL, (size_t) page, PROT_READ | PROT_WRITE, MAP_SHARED, device, ATTN_MMAP_REGS * page);
    q = mmap(NULL, ATTN_Q_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, device, ATTN_MMAP_Q * page);
    o = mmap(NULL, ATTN_OUT_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, device, ATTN_MMAP_OUT * page);
    if (r == MAP_FAILED || q == MAP_FAILED || o == MAP_FAILED) {
        return false;
    }
    regs = (volatile uint32_t *) r;
    qwin = q;
    outwin = o;
#ifdef __aarch64__
    {
        unsigned long ctr;
        __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
        line = 4u << ((ctr >> 16) & 15u);
    }
    sync_ioctl = !dc_allowed(outwin);
#else
    line = 64;
#endif
    if ((e = getenv("GGML_ATTN_SYNC"))) {
        sync_ioctl = strcmp(e, "ioctl") == 0;
    }
    if (!(RD32(ATTN_R_CTRL) & 4)) {
        return false;
    }
    /* identification probe: n_pos == 0 touches no memory */
    WR32(ATTN_R_NPOS, 0);
    dsb_sy();
    WR32(ATTN_R_CTRL, 1);
    for (unsigned spin = 0; !(RD32(ATTN_R_CTRL) & 2); ++spin) {
        if (spin > 20000000u) {
            return false;
        }
    }
    id = RD32(ATTN_R_STATUS);
    if ((id >> 16) != ATTN_ID_TAG) {
        fprintf(stderr, "attn: unexpected identification word 0x%08x (wrong bitstream?)\n", id);
        return false;
    }
    max_ctx = id & 0xffffu;
    ready = true;
    atexit(finish);
    if (profile) {
        fprintf(stderr, "attn: attention IP ready, context up to %u, results invalidated by %s\n", max_ctx,
                sync_ioctl ? "ioctl" : "dc civac");
    }
    return true;
}

bool attn_hal_available(void) { return ready && !dead; }

bool attn_hal_profile(void) { return profile; }

void attn_hal_describe(const void *p, size_t bytes) {
    fprintf(stderr, "attn: tensor data %p (%zu bytes); %u window(s):", p, bytes, nkv);
    for (unsigned i = 0; i < nkv; ++i) {
        fprintf(stderr, " [%p +%zu]", (void *) kv[i].va, kv[i].size);
    }
    fprintf(stderr, "\n");
}

uint32_t attn_max_ctx(void) { return max_ctx; }

void *attn_kv_alloc(size_t size) {
    const long page = sysconf(_SC_PAGESIZE);
    struct attn_kv_alloc a = { .size = size };
    void *p;

    if (!open_device() || nkv >= ATTN_MAX_KV_WINDOWS) {
        return NULL;
    }
    if (ioctl(device, ATTN_IOC_KV_ALLOC, &a) < 0) {
        if (profile) {
            fprintf(stderr, "attn: KV window of %zu bytes not available: %s (KV cache stays in ordinary memory)\n", size, strerror(errno));
        }
        return NULL;
    }
    p = mmap(NULL, a.size, PROT_READ | PROT_WRITE, MAP_SHARED, device, (off_t) (ATTN_MMAP_KV0 + a.index) * page);
    if (p == MAP_FAILED) {
        return NULL;
    }
    kv[nkv++] = (struct window) { p, a.dma, a.size };
    if (profile) {
        fprintf(stderr, "attn: KV cache placed in a %.1f MiB window readable by the attention IP\n", a.size / 1048576.0);
    }
    return p;
}

bool attn_bus(const void *p, size_t bytes, uint64_t *bus) {
    const uint8_t *b = (const uint8_t *) p;
    for (unsigned i = 0; i < nkv; ++i) {
        if (b >= kv[i].va && b + bytes <= kv[i].va + kv[i].size) {
            *bus = kv[i].dma + (uint64_t) (b - kv[i].va);
            return true;
        }
    }
    return false;
}

static inline void wr64(unsigned reg, uint64_t v) {
    WR32(reg, (uint32_t) v);
    WR32(reg + 4, (uint32_t) (v >> 32));
}

bool attn_job(uint64_t k_bus, uint64_t v_bus, const uint16_t *q16, uint32_t n_pos, float scale, float *out) {
    uint32_t sbits, status;
    const uint64_t t0 = now_ns();
    uint64_t t1, t2, t3;
    unsigned spin = 0;
    bool done = false;

    if (!ready || dead || n_pos == 0 || n_pos > max_ctx) {
        return false;
    }
    memcpy(qwin, q16, ATTN_Q_BYTES);
    memcpy(&sbits, &scale, 4);
    wr64(ATTN_R_K, k_bus);
    wr64(ATTN_R_V, v_bus);
    WR32(ATTN_R_NPOS, n_pos);
    WR32(ATTN_R_SCALE, sbits);
    dsb_sy();                           /* the query (write combining) and the registers are in place */
    t1 = now_ns();
    WR32(ATTN_R_CTRL, 1);
    for (;;) {
        if (RD32(ATTN_R_CTRL) & 2) {
            done = true;
            break;
        }
        if (!(++spin & 255u) && now_ns() - t1 > JOB_TIMEOUT_NS) {
            break;
        }
    }
    t2 = now_ns();
    status = done ? RD32(ATTN_R_STATUS) : 0;
    if (!done || status != 1) {
        fprintf(stderr, "attn: job %s (status 0x%x): attention goes back to the CPU\n", done ? "failed" : "timed out", status);
        dead = true;
        return false;
    }
    invalidate(outwin, ATTN_OUT_BYTES);
    memcpy(out, outwin, ATTN_OUT_BYTES);
    t3 = now_ns();
    ++st.jobs;
    st.positions += n_pos;
    st.q_ns += t1 - t0;
    st.wait_ns += t2 - t1;
    st.out_ns += t3 - t2;
    st.total_ns += t3 - t0;
    return true;
}
