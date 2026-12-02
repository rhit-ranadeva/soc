/*
 * gemv_q4k_hal.c - user space side of the paired Q4_K accelerator.
 *
 * FAST PATH (default, needs the v2 driver): no system call per job.
 *   - the register page, an activation window and two result buffers are mapped into the process;
 *   - a job is: write the job registers, set ap_start, poll ap_done through the mapping;
 *   - the activation is copied straight into the DMA window (once per column pair, not once per chunk);
 *   - results are read through a cacheable mapping after "dc civac" (ioctl fallback if the CPU traps);
 *   - the next chunk of a large matrix is started BEFORE the results of the previous one are converted,
 *     so the conversion (a few hundred microseconds on a 300 MHz core) hides behind the FPGA.
 *   The only system calls left are GEMV_Q4K_REGISTER / GEMV_Q4K_QUERY, once per weight range, the first
 *   time it is used.
 * LEGACY PATH: one GEMV_Q4K_SUBMIT ioctl per job (the original driver interface).  Used if the driver is the
 *   old one or if GGML_ULTRA96_Q4K_IOCTL=1 (A/B comparison).
 *
 * Environment: GGML_ULTRA96_Q4K=0 disables the accelerator; GGML_ULTRA96_Q4K_PROFILE=1 prints statistics at
 * exit (line "q4k:" in the old format, line "q4k_hal:" with where the time went);
 * GGML_ULTRA96_Q4K_PREFILL_MAX=n limits the number of columns offloaded.
 * For host tests compile with -DQ4K_SIM and link tools/sim_device.c.
 */
#include "gemv_q4k_hal.h"
#include "gemv_q4k_uapi.h"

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

#ifdef Q4K_SIM
extern uint32_t q4k_sim_rd32(unsigned off);
extern void q4k_sim_wr32(unsigned off, uint32_t v);
#define RD32(off) q4k_sim_rd32(off)
#define WR32(off, v) q4k_sim_wr32((off), (v))
#else
#define RD32(off) (fast.regs[(off) / 4])
#define WR32(off, v) (fast.regs[(off) / 4] = (v))
#endif

#define Q4K_CTRL 0x00
#define Q4K_CTRL_START 1u
#define Q4K_CTRL_DONE 2u
#define Q4K_CTRL_IDLE 4u
#define JOB_TIMEOUT_NS 3000000000ull

struct registration {
    const void *weights;
    uint64_t bytes;
    uint32_t handle;
    /* direct path */
    uint64_t dma;
    uint32_t offset;
    bool queried;
};

/* The ggml hook calls from one thread at a time.  A process serves one mapped model. */
static struct registration registered[GEMV_Q4K_MAX_REG];
static unsigned registrations;
static int device = -1;
static bool initialized, profile;
static uint64_t failures;

static struct {
    bool on;                              /* fast path available and enabled */
    struct gemv_q4k_info info;
    volatile uint32_t *regs;
    uint8_t *act, *res;
    unsigned line;
    bool sync_ioctl;
    bool dead;
    /* values last written to the IP: a register that does not change is not written again */
    uint64_t last_table, last_out0, last_out1;
    uint32_t last_blocks, last_rows0, last_rows1, last_vectors;
    bool regs_valid;
} fast;

static struct {
    uint64_t one, two, weight_bytes;
    uint64_t busy_ns, wait_ns, stage_ns, convert_ns, register_ns, launch_ns, total_ns;
    uint64_t jobs, calls;
} st;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t) t.tv_sec * 1000000000u + (uint64_t) t.tv_nsec;
}

bool gemv_q4k_supports_columns(uint32_t columns) {
    const char *enabled = getenv("GGML_ULTRA96_Q4K");
    const char *max = getenv("GGML_ULTRA96_Q4K_PREFILL_MAX");
    return (!enabled || strcmp(enabled, "0") != 0) &&
           (!max || !max[0] || columns <= strtoul(max, NULL, 10));
}

/* ------------------------------------------------------------------------ cache and barriers */
static inline void dsb_sy(void) {
#ifdef __aarch64__
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static unsigned dcache_line(void) {
#ifdef __aarch64__
    unsigned long ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    return 4u << ((ctr >> 16) & 15u);
#else
    return 64;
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

/* clean+invalidate the lines of [p, p+n): the CPU never writes the result window, so nothing is lost */
static void invalidate(const void *p, size_t n) {
    if (fast.sync_ioctl) {
        struct gemv_q4k_sync s = { (uint64_t) ((const uint8_t *) p - fast.res), n };
        if (ioctl(device, GEMV_Q4K_SYNC, &s) < 0) {
            perror("q4k: GEMV_Q4K_SYNC");
        }
        return;
    }
#ifdef __aarch64__
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) (fast.line - 1);
    const uintptr_t e = (uintptr_t) p + n;
    for (; a < e; a += fast.line) {
        __asm__ volatile("dc civac, %0" : : "r"(a) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void) p; (void) n;
#endif
}

/* ------------------------------------------------------------------------------ open / close */
static void finish(void) {
    struct gemv_q4k_stats s;
    memset(&s, 0, sizeof(s));
    if (profile && device >= 0) {
        ioctl(device, GEMV_Q4K_STATS, &s);
        const uint64_t one = fast.on ? st.one : s.one_vector_jobs;
        const uint64_t two = fast.on ? st.two : s.two_vector_jobs;
        const uint64_t bytes = fast.on ? st.weight_bytes : s.weight_bytes;
        const uint64_t busy = fast.on ? st.busy_ns : s.busy_ns;
        const uint64_t dispatch = fast.on ? (st.total_ns > st.wait_ns ? st.total_ns - st.wait_ns : 0) : s.dispatch_ns;
        fprintf(stderr, "q4k: one=%llu two=%llu weight_bytes=%llu busy_ns=%llu dispatch_ns=%llu pinned_pages=%llu staged_bytes=%llu failures=%llu\n",
                (unsigned long long) one, (unsigned long long) two, (unsigned long long) bytes,
                (unsigned long long) busy, (unsigned long long) dispatch,
                (unsigned long long) s.pinned_pages, (unsigned long long) s.staged_bytes,
                (unsigned long long) failures);
        fprintf(stderr, "q4k_hal: path=%s calls=%llu jobs=%llu total_ms=%.1f | waiting for the FPGA %.1f, activation copy %.1f, "
                "result convert %.1f, register/launch %.1f, weight registration %.1f | FPGA busy %.1f ms = %.2f GB/s\n",
                fast.on ? "mmap (no ioctl per job)" : "ioctl",
                (unsigned long long) st.calls, (unsigned long long) st.jobs, st.total_ns / 1e6, st.wait_ns / 1e6,
                st.stage_ns / 1e6, st.convert_ns / 1e6, st.launch_ns / 1e6, st.register_ns / 1e6, busy / 1e6,
                busy ? (double) bytes / (double) busy : 0.0);
    }
    if (device >= 0) {
        close(device);
        device = -1;
    }
}

static bool map_fast(void) {
    const char *legacy = getenv("GGML_ULTRA96_Q4K_IOCTL");
    const char *sync = getenv("GGML_ULTRA96_Q4K_SYNC");
    const long page = sysconf(_SC_PAGESIZE);
    void *regs, *act, *res;

    if (legacy && strcmp(legacy, "0") != 0) {
        return false;
    }
    if (ioctl(device, GEMV_Q4K_INFO, &fast.info) < 0 || fast.info.version != GEMV_Q4K_UAPI_VERSION) {
        return false;                         /* old driver */
    }
    regs = mmap(NULL, (size_t) page, PROT_READ | PROT_WRITE, MAP_SHARED, device, GEMV_Q4K_MMAP_REGS * page);
    act = mmap(NULL, fast.info.act_size, PROT_READ | PROT_WRITE, MAP_SHARED, device, GEMV_Q4K_MMAP_ACT * page);
    res = mmap(NULL, fast.info.res_size, PROT_READ | PROT_WRITE, MAP_SHARED, device, GEMV_Q4K_MMAP_RES * page);
    if (regs == MAP_FAILED || act == MAP_FAILED || res == MAP_FAILED) {
        return false;
    }
    fast.regs = (volatile uint32_t *) regs;
    fast.act = act;
    fast.res = res;
    fast.line = dcache_line();
    if (sync && !strcmp(sync, "ioctl")) {
        fast.sync_ioctl = true;
    } else if (sync && !strcmp(sync, "dc")) {
        fast.sync_ioctl = false;
    } else {
#ifdef __aarch64__
        fast.sync_ioctl = !dc_allowed(fast.res);
#else
        fast.sync_ioctl = false;
#endif
    }
    if (!(RD32(Q4K_CTRL) & Q4K_CTRL_IDLE)) {
        return false;
    }
    fast.on = true;
    return true;
}

static bool open_device(void) {
    if (!initialized) {
        const char *enable = getenv("GGML_ULTRA96_Q4K");
        const char *stats = getenv("GGML_ULTRA96_Q4K_PROFILE");
        initialized = true;
        if (enable && strcmp(enable, "0") == 0) {
            return false;
        }
        profile = stats && strcmp(stats, "0") != 0;
        device = open("/dev/gemv_q4k", O_RDWR | O_CLOEXEC);
        if (device >= 0) {
            map_fast();
            atexit(finish);
            if (profile) {
                fprintf(stderr, "q4k: path=%s%s\n", fast.on ? "mmap (zero ioctl per job)" : "ioctl",
                        fast.on ? (fast.sync_ioctl ? ", results invalidated by ioctl" : ", results invalidated by dc civac") : "");
            }
        }
    }
    return device >= 0;
}

/* ------------------------------------------------------------------------ weight registration */
static struct registration *register_weights(const void *weights, uint64_t bytes) {
    struct registration *r = NULL;
    for (unsigned i = 0; i < registrations; ++i) {
        if (registered[i].weights == weights && registered[i].bytes == bytes) {
            r = &registered[i];
            break;
        }
    }
    if (!r) {
        struct gemv_q4k_register request = {
            .address = (uintptr_t) weights,
            .bytes = bytes,
        };
        if (registrations == GEMV_Q4K_MAX_REG) {
            return NULL;
        }
        if (ioctl(device, GEMV_Q4K_REGISTER, &request) < 0) {
            ++failures;
            if (profile && failures <= 8) {
                fprintf(stderr, "q4k: registration of %llu bytes failed: %m\n", (unsigned long long) bytes);
            }
        }
        r = &registered[registrations++];
        *r = (struct registration) { weights, bytes, request.handle, 0, 0, false };
    }
    if (!r->handle) {
        return NULL;
    }
    if (fast.on && !r->queried) {
        struct gemv_q4k_query q = { .handle = r->handle };
        if (ioctl(device, GEMV_Q4K_QUERY, &q) < 0) {
            ++failures;
            r->handle = 0;
            return NULL;
        }
        r->dma = q.dma;
        r->offset = q.offset;
        r->queried = true;
    }
    return r;
}

/* ------------------------------------------------------------------------------ direct path */
static inline void wr64(unsigned reg, uint64_t v) {
    WR32(reg, (uint32_t) v);
    WR32(reg + 4, (uint32_t) (v >> 32));
}

struct job {
    const struct registration *reg;
    uint32_t row, rows, rows0, rows1;
    unsigned buffer;
    uint64_t launched_ns;
};

static void launch(struct job *j, uint32_t blocks, uint32_t vectors) {
    const struct gemv_q4k_info *i = &fast.info;
    const uint64_t row_bytes = (uint64_t) blocks * GEMV_Q4K_WEIGHT_BYTES;
    const uint64_t out0 = i->res_dma + (uint64_t) j->buffer * (i->res_size / 2);
    const uint64_t out1 = out0 + i->engine_output_bytes;
    const uint64_t t = now_ns();

    if (i->paged) {
        if (!fast.regs_valid || fast.last_table != j->reg->dma) {
            wr64(i->r_pages0, j->reg->dma);
            wr64(i->r_pages1, j->reg->dma);
            fast.last_table = j->reg->dma;
        }
        WR32(i->r_offset0, j->reg->offset);
        WR32(i->r_offset1, j->reg->offset + (uint32_t) (j->rows0 * row_bytes));
    } else {
        wr64(i->r_weights0, j->reg->dma);
        wr64(i->r_weights1, j->reg->dma + j->rows0 * row_bytes);
    }
    if (!fast.regs_valid || fast.last_out0 != out0) {
        wr64(i->r_output0, out0);
        wr64(i->r_output1, out1);
        fast.last_out0 = out0;
    }
    if (!fast.regs_valid || fast.last_blocks != blocks) {
        WR32(i->r_blocks, blocks);
        fast.last_blocks = blocks;
    }
    if (!fast.regs_valid || fast.last_rows0 != j->rows0) {
        WR32(i->r_rows0, j->rows0);
        fast.last_rows0 = j->rows0;
    }
    if (!fast.regs_valid || fast.last_rows1 != j->rows1) {
        WR32(i->r_rows1, j->rows1);
        fast.last_rows1 = j->rows1;
    }
    if (!fast.regs_valid || fast.last_vectors != vectors) {
        WR32(i->r_vectors, vectors);
        fast.last_vectors = vectors;
    }
    fast.regs_valid = true;
    dsb_sy();                           /* activation (write combining) and registers are in place */
    WR32(Q4K_CTRL, Q4K_CTRL_START);
    j->launched_ns = now_ns();
    st.launch_ns += j->launched_ns - t;
}

/* waits for ap_done; false (and the fast path is switched off for good) on a timeout or an error status */
static bool wait_done(const struct job *j) {
    const uint64_t t0 = now_ns();
    unsigned spin = 0;
    bool done = false;

    for (;;) {
        if (RD32(Q4K_CTRL) & Q4K_CTRL_DONE) {
            done = true;
            break;
        }
        if (!(++spin & 255u) && now_ns() - t0 > JOB_TIMEOUT_NS) {
            break;
        }
    }
    const uint64_t t1 = now_ns();
    st.wait_ns += t1 - t0;
    if (!done || RD32(fast.info.r_status) != 2) {
        fprintf(stderr, "q4k: FPGA job %s; the CPU takes over\n", done ? "reported an error" : "timed out");
        fast.dead = true;
        ++failures;
        return false;
    }
    st.busy_ns += t1 - j->launched_ns;
    return true;
}

static void convert(const struct job *j, float *output, size_t output_stride, uint32_t column, uint32_t vectors) {
    const uint8_t *buf0 = fast.res + (size_t) j->buffer * (fast.info.res_size / 2);
    const uint8_t *buf1 = buf0 + fast.info.engine_output_bytes;
    const uint64_t t = now_ns();
    char *dst0 = (char *) output + column * output_stride + (size_t) j->row * sizeof(float);
    char *dst1 = dst0 + output_stride;

    invalidate(buf0, (size_t) j->rows0 * 8);
    invalidate(buf1, (size_t) j->rows1 * 8);
    for (unsigned e = 0; e < 2; ++e) {
        const uint32_t *src = (const uint32_t *) (e ? buf1 : buf0);   /* little endian pairs: low, high */
        const uint32_t n = e ? j->rows1 : j->rows0;
        uint32_t *d0 = (uint32_t *) (dst0 + (e ? (size_t) j->rows0 * 4 : 0));
        uint32_t *d1 = (uint32_t *) (dst1 + (e ? (size_t) j->rows0 * 4 : 0));
        if (vectors == 2) {
            for (uint32_t r = 0; r < n; ++r) {
                d0[r] = src[2 * r];
                d1[r] = src[2 * r + 1];
            }
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                d0[r] = src[2 * r];
            }
        }
    }
    st.convert_ns += now_ns() - t;
}

static bool describe(struct job *j, const void *weights, uint64_t weight_stride, uint32_t row,
                     uint32_t rows, uint32_t limit) {
    const uint32_t chunk = rows - row > limit ? limit : rows - row;
    const uint64_t t = now_ns();
    const struct registration *r = register_weights((const char *) weights + row * weight_stride, chunk * weight_stride);

    st.register_ns += now_ns() - t;
    if (!r) {
        return false;
    }
    j->reg = r;
    j->row = row;
    j->rows = chunk;
    j->rows0 = (chunk + 1) / 2;
    j->rows1 = chunk - j->rows0;
    return true;
}

static bool run_fast(const void *weights, const void *activation, float *output, size_t output_stride,
                     uint32_t blocks, uint32_t rows, uint32_t columns, uint32_t limit) {
    const uint64_t weight_stride = (uint64_t) blocks * GEMV_Q4K_WEIGHT_BYTES;
    const size_t activation_stride = (size_t) blocks * GEMV_Q4K_ACT_BYTES;

    for (uint32_t column = 0; column < columns; ) {
        const uint32_t vectors = columns - column > 1 ? 2 : 1;
        struct job cur, next;
        bool have_next;
        uint64_t t = now_ns();

        /* one copy of the activation serves every chunk of this column pair */
        memcpy(fast.act, (const char *) activation + column * activation_stride, vectors * activation_stride);
        st.stage_ns += now_ns() - t;

        if (!describe(&cur, weights, weight_stride, 0, rows, limit)) {
            return false;
        }
        cur.buffer = 0;
        launch(&cur, blocks, vectors);
        for (;;) {
            const uint32_t next_row = cur.row + cur.rows;
            have_next = next_row < rows;
            if (have_next) {
                /* registering the next range (first use only) overlaps with the running job */
                if (!describe(&next, weights, weight_stride, next_row, rows, limit)) {
                    wait_done(&cur);             /* never leave a job running */
                    return false;
                }
                next.buffer = cur.buffer ^ 1u;
            }
            if (!wait_done(&cur)) {
                return false;
            }
            if (have_next) {
                launch(&next, blocks, vectors);
            }
            convert(&cur, output, output_stride, column, vectors);
            ++st.jobs;
            if (vectors == 2) {
                ++st.two;
            } else {
                ++st.one;
            }
            st.weight_bytes += (uint64_t) cur.rows * weight_stride;
            if (!have_next) {
                break;
            }
            cur = next;
        }
        column += vectors;
    }
    return true;
}

/* ------------------------------------------------------------------------------ legacy path */
static bool run_ioctl(const void *weights, const void *activation, float *output, size_t output_stride,
                      uint32_t blocks, uint32_t rows, uint32_t columns, uint32_t limit) {
    const size_t weight_stride = blocks * GEMV_Q4K_WEIGHT_BYTES;
    const size_t activation_stride = blocks * GEMV_Q4K_ACT_BYTES;

    for (uint32_t row = 0; row < rows; ) {
        const uint32_t chunk = rows - row > limit ? limit : rows - row;
        const char *weight_tile = (const char *) weights + row * weight_stride;
        const struct registration *r = register_weights(weight_tile, chunk * weight_stride);
        if (!r) {
            return false;
        }
        for (uint32_t column = 0; column < columns; ) {
            const uint32_t vectors = columns - column > 1 ? 2 : 1;
            char *output0 = (char *) output + column * output_stride + row * sizeof(float);
            struct gemv_q4k_submit request = {
                .activation = (uintptr_t) ((const char *) activation + column * activation_stride),
                .output0 = (uintptr_t) output0,
                .output1 = vectors == 2 ? (uintptr_t) (output0 + output_stride) : 0,
                .handle = r->handle,
                .blocks = blocks,
                .rows = chunk,
                .vectors = vectors,
            };
            const uint64_t t = now_ns();
            const int rc = ioctl(device, GEMV_Q4K_SUBMIT, &request);
            const int saved_errno = errno;
            st.wait_ns += now_ns() - t;
            if (rc < 0) {
                errno = saved_errno;
                ++failures;
                if (profile && failures <= 8) {
                    perror("q4k: GEMV_Q4K_SUBMIT");
                }
                return false;
            }
            ++st.jobs;
            column += vectors;
        }
        row += chunk;
    }
    return true;
}

bool gemv_q4k_run(const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns) {
    if (!blocks || blocks > GEMV_Q4K_MAX_BLOCKS || !rows || !columns ||
        (uintptr_t) weights % 16 || !open_device()) {
        return false;
    }
    const size_t weight_stride = (size_t) blocks * GEMV_Q4K_WEIGHT_BYTES;
    const uint32_t max_rows = 2 * GEMV_Q4K_ENGINE_ROWS;
    /* Small physical allocations keep large output heads off the CPU when CMA is fragmented. */
    const uint32_t arena_rows = (uint32_t) ((8u << 20) / weight_stride);
    const uint32_t limit = max_rows < arena_rows ? max_rows : arena_rows;
    const uint64_t t = now_ns();
    bool ok;

    if (fast.on && fast.dead) {
        return false;
    }
    ok = fast.on ? run_fast(weights, activation, output, output_stride, blocks, rows, columns, limit)
                 : run_ioctl(weights, activation, output, output_stride, blocks, rows, columns, limit);
    st.total_ns += now_ns() - t;
    ++st.calls;
    return ok;
}
