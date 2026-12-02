/*
 * sim_device.c - a simulated /dev/gemv_q4k for host tests of gemv_q4k_hal.c (compile the HAL with -DQ4K_SIM).
 *
 * It models what the v2 driver and the IP do: physical memory (windows, staged weights, page tables), the
 * AXI-Lite registers (the HAL reaches them through q4k_sim_rd32/wr32), the page-table weight fetch of the
 * scatter-gather IP, both engines, two activation vectors, the result pairs, and the old SUBMIT ioctl.
 * The arithmetic is ggml's own Q4_K x Q8_K dot product.  Environment switches for failure tests:
 *   SIM_OLD_DRIVER=1   the INFO ioctl does not exist (old driver): the HAL must fall back to SUBMIT
 *   SIM_FAIL_JOB=n     the n-th job (1-based) ends with an error status
 *   SIM_HANG_JOB=n     the n-th job never completes (HAL timeout)
 */
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "ggml.h"
#include "ggml-cpu.h"
#include "gemv_q4k_uapi.h"

#define SIM_FD 1002
#define PAGE 4096u
#define CTRL 0x00
#define WEIGHTS0 0x10
#define PAGES0 0x28
#define PAGES1 0x34
#define OFFSET0 0x64
#define OFFSET1 0x6c
#define R_ACT 0x40
#define R_OUT0 0x4c
#define R_OUT1 0x58
#define R_BLOCKS 0x74
#define R_ROWS0 0x7c
#define R_ROWS1 0x84
#define R_VECT 0x8c
#define R_STATUS 0x94
#define ACT_ALLOC (((2 * 128 * 292 + 15) / 16 * 16 + PAGE - 1) / PAGE * PAGE)
#define RES_ALLOC (2 * 2 * GEMV_Q4K_ENGINE_ROWS * 8)

static uint8_t *phys;
static size_t phys_size = (size_t) 256 << 20, bump = PAGE;
static uint64_t act_off, res_off;
static uint32_t regs[1024];
static int done_flag;
static unsigned jobs;
static int fail_job = -1, hang_job = -1, old_driver;

struct wt { uint64_t staged, table, bytes; };
static struct wt wts[GEMV_Q4K_MAX_REG];
static unsigned nw;

static uint64_t phys_alloc(size_t n) {
    const uint64_t o = bump;
    bump += (n + PAGE - 1) / PAGE * PAGE;
    if (bump > phys_size) {
        fprintf(stderr, "sim: out of simulated memory\n");
        exit(3);
    }
    return o;
}

static uint64_t reg64(unsigned off) { return regs[off / 4] | ((uint64_t) regs[off / 4 + 1] << 32); }

/* the IP: both engines, one or two vectors */
static void compute(uint64_t table, uint32_t off0, uint32_t off1, uint32_t rows0, uint32_t rows1, uint32_t blocks,
                    uint32_t vectors, uint64_t out0, uint64_t out1, const uint8_t *act) {
    const struct ggml_type_traits_cpu *tw = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    const uint64_t row_bytes = (uint64_t) blocks * 144;
    const uint64_t *tab = (const uint64_t *) (phys + table);
    uint8_t row[128 * 144];
    for (unsigned e = 0; e < 2; ++e) {
        const uint32_t n = e ? rows1 : rows0;
        const uint32_t base = e ? off1 : off0;
        uint64_t *out = (uint64_t *) (phys + (e ? out1 : out0));
        for (uint32_t r = 0; r < n; ++r) {
            const uint64_t pos = base + (uint64_t) r * row_bytes;
            for (uint64_t b = 0; b < row_bytes;) {                       /* gather through the page table */
                const uint64_t p = pos + b;
                const uint64_t c = PAGE - (p & (PAGE - 1)) < row_bytes - b ? PAGE - (p & (PAGE - 1)) : row_bytes - b;
                memcpy(row + b, phys + tab[p / PAGE] + (p & (PAGE - 1)), c);
                b += c;
            }
            float f[2] = { 0, 0 };
            for (uint32_t v = 0; v < vectors; ++v) {
                tw->vec_dot((int) (blocks * 256), &f[v], 0, row, 0, act + (size_t) v * blocks * 292, 0, 1);
            }
            uint32_t lo, hi;
            memcpy(&lo, &f[0], 4);
            memcpy(&hi, &f[1], 4);
            out[r] = (uint64_t) lo | ((uint64_t) hi << 32);
        }
    }
}

static uint32_t status_for(uint32_t blocks, uint32_t rows0, uint32_t rows1, uint32_t vectors, uint32_t off0, uint32_t off1) {
    if (!blocks || blocks > 128 || rows0 > 8192 || rows1 > 8192 || (vectors != 1 && vectors != 2) || ((off0 | off1) & 15)) {
        return 6;
    }
    return 2;
}

uint32_t q4k_sim_rd32(unsigned off) {
    if (off == CTRL) {
        const uint32_t v = 4u | (done_flag ? 2u : 0u);
        done_flag = 0;                        /* clear on read */
        return v;
    }
    return regs[off / 4];
}

void q4k_sim_wr32(unsigned off, uint32_t v) {
    regs[off / 4] = v;
    if (off == CTRL && (v & 1u)) {
        const uint32_t blocks = regs[R_BLOCKS / 4], rows0 = regs[R_ROWS0 / 4], rows1 = regs[R_ROWS1 / 4];
        const uint32_t vectors = regs[R_VECT / 4];
        ++jobs;
        regs[R_STATUS / 4] = status_for(blocks, rows0, rows1, vectors, regs[OFFSET0 / 4], regs[OFFSET1 / 4]);
        if (regs[R_STATUS / 4] == 2 && (int) jobs == fail_job) {
            regs[R_STATUS / 4] = 6;
        }
        if (regs[R_STATUS / 4] == 2) {
            if ((int) jobs == hang_job) {
                return;                      /* never done */
            }
            if (reg64(PAGES0) != reg64(PAGES1) || reg64(R_ACT) != act_off) {
                fprintf(stderr, "sim: page table or activation register wrong\n");
                exit(4);
            }
            compute(reg64(PAGES0), regs[OFFSET0 / 4], regs[OFFSET1 / 4], rows0, rows1, blocks, vectors, reg64(R_OUT0),
                    reg64(R_OUT1), phys + act_off);
        }
        done_flag = 1;
    }
}

int __wrap_open(const char *path, int flags, ...) {
    (void) flags;
    if (strcmp(path, "/dev/gemv_q4k") != 0) {
        errno = ENOENT;
        return -1;
    }
    if (!phys) {
        const char *e;
        phys = calloc(1, phys_size);
        act_off = phys_alloc(ACT_ALLOC);
        res_off = phys_alloc(RES_ALLOC);
        regs[R_ACT / 4] = (uint32_t) act_off;           /* the driver programs these at probe */
        regs[R_OUT0 / 4] = (uint32_t) res_off;
        regs[R_OUT1 / 4] = (uint32_t) (res_off + GEMV_Q4K_ENGINE_ROWS * 8);
        if ((e = getenv("SIM_FAIL_JOB"))) fail_job = atoi(e);
        if ((e = getenv("SIM_HANG_JOB"))) hang_job = atoi(e);
        old_driver = getenv("SIM_OLD_DRIVER") != NULL;
        fprintf(stderr, "sim: simulated /dev/gemv_q4k%s\n", old_driver ? " (old driver: no INFO ioctl)" : "");
    }
    return SIM_FD;
}

int __wrap_ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (fd != SIM_FD) {
        errno = ENOTTY;
        return -1;
    }
    switch (req) {
    case GEMV_Q4K_REGISTER: {
        struct gemv_q4k_register *q = arg;
        const size_t pages = (q->bytes + PAGE - 1) / PAGE;
        if (nw == GEMV_Q4K_MAX_REG) { errno = ENOSPC; return -1; }
        struct wt *w = &wts[nw];
        w->bytes = q->bytes;
        w->staged = phys_alloc(pages * PAGE);
        w->table = phys_alloc(pages * 8);
        memcpy(phys + w->staged, (const void *) (uintptr_t) q->address, q->bytes);
        for (size_t i = 0; i < pages; ++i) {
            ((uint64_t *) (phys + w->table))[i] = w->staged + i * PAGE;
        }
        q->handle = ++nw;
        return 0;
    }
    case GEMV_Q4K_QUERY: {
        struct gemv_q4k_query *q = arg;
        if (!q->handle || q->handle > nw) { errno = EINVAL; return -1; }
        q->dma = wts[q->handle - 1].table;
        q->bytes = wts[q->handle - 1].bytes;
        q->offset = 0;
        return 0;
    }
    case GEMV_Q4K_INFO: {
        struct gemv_q4k_info *i = arg;
        if (old_driver) { errno = ENOTTY; return -1; }
        memset(i, 0, sizeof(*i));
        i->act_dma = act_off; i->res_dma = res_off; i->act_size = ACT_ALLOC; i->res_size = RES_ALLOC;
        i->regs_size = 4096; i->version = GEMV_Q4K_UAPI_VERSION; i->paged = 1;
        i->engine_output_bytes = GEMV_Q4K_ENGINE_ROWS * 8;
        i->r_weights0 = 0x10; i->r_weights1 = 0x1c; i->r_pages0 = PAGES0; i->r_pages1 = PAGES1;
        i->r_offset0 = OFFSET0; i->r_offset1 = OFFSET1; i->r_activation = R_ACT; i->r_output0 = R_OUT0;
        i->r_output1 = R_OUT1; i->r_blocks = R_BLOCKS; i->r_rows0 = R_ROWS0; i->r_rows1 = R_ROWS1;
        i->r_vectors = R_VECT; i->r_status = R_STATUS;
        return 0;
    }
    case GEMV_Q4K_SYNC:
        return 0;
    case GEMV_Q4K_STATS:
        memset(arg, 0, sizeof(struct gemv_q4k_stats));
        return 0;
    case GEMV_Q4K_SUBMIT: {                              /* the old per-job ioctl */
        const struct gemv_q4k_submit *q = arg;
        const uint32_t rows0 = (q->rows + 1) / 2, rows1 = q->rows - rows0;
        const uint64_t row_bytes = (uint64_t) q->blocks * 144;
        if (!q->handle || q->handle > nw) { errno = EINVAL; return -1; }
        memcpy(phys + act_off, (const void *) (uintptr_t) q->activation, (size_t) q->blocks * 292 * q->vectors);
        ++jobs;
        compute(wts[q->handle - 1].table, 0, (uint32_t) (rows0 * row_bytes), rows0, rows1, q->blocks, q->vectors,
                reg64(R_OUT0), reg64(R_OUT1), phys + act_off);
        {
            const uint64_t *r0 = (const uint64_t *) (phys + reg64(R_OUT0)), *r1 = (const uint64_t *) (phys + reg64(R_OUT1));
            float *o0 = (float *) (uintptr_t) q->output0, *o1 = (float *) (uintptr_t) q->output1;
            for (uint32_t i = 0; i < q->rows; ++i) {
                const uint64_t p = i < rows0 ? r0[i] : r1[i - rows0];
                memcpy(&o0[i], &p, 4);
                if (q->vectors == 2) {
                    const uint32_t hi = (uint32_t) (p >> 32);
                    memcpy(&o1[i], &hi, 4);
                }
            }
        }
        return 0;
    }
    default:
        errno = ENOTTY;
        return -1;
    }
}

void *__wrap_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void) addr; (void) prot; (void) flags;
    if (fd != SIM_FD) {
        return MAP_FAILED;
    }
    const long page = sysconf(_SC_PAGESIZE);
    switch (off / page) {
    case GEMV_Q4K_MMAP_REGS: return calloc(1, len);                  /* registers go through q4k_sim_rd32/wr32 */
    case GEMV_Q4K_MMAP_ACT:  if (len <= ACT_ALLOC) return phys + act_off; break;
    case GEMV_Q4K_MMAP_RES:  if (len <= RES_ALLOC) return phys + res_off; break;
    }
    errno = EINVAL;
    return MAP_FAILED;
}
