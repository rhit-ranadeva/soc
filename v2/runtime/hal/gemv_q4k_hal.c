#include "gemv_q4k_hal.h"
#include "gemv_q4k_uapi.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>

struct registration {
    const void *weights;
    uint64_t bytes;
    uint32_t handle, format;
};

/* ggml thread zero owns submissions. A process serves one mapped model. */
static struct registration registered[GEMV_Q4K_MAX_REG];
static unsigned registrations;
static int device = -1;
static bool initialized, profile;
static uint64_t failures;
static uint64_t register_failures, submit_failures;
static uint64_t cpu_matvecs, fpga_matvecs;
static bool audit_initialized, audit_enabled;

static void audit_report(void) {
    fprintf(stderr, "u96_residency register_failures=%llu submit_failures=%llu cpu_matvecs=%llu fpga_matvecs=%llu\n",
            (unsigned long long) register_failures, (unsigned long long) submit_failures,
            (unsigned long long) cpu_matvecs, (unsigned long long) fpga_matvecs);
}

/* Called only by ggml thread zero for model-weight decode operations. */
void gemv_q4k_audit_matvec(bool offloaded) {
    if (!audit_initialized) {
        const char * value = getenv("GGML_ULTRA96_RESIDENCY_AUDIT");
        audit_enabled = value && strcmp(value, "1") == 0;
        audit_initialized = true;
        if (audit_enabled) {
            atexit(audit_report);
        }
    }
    if (audit_enabled) {
        if (offloaded) {
            ++fpga_matvecs;
        } else {
            ++cpu_matvecs;
        }
    }
}
static uint64_t submit_ns;
static unsigned tile_mib = 8;
static bool dma_heaps;
static int reserved_heap = -1, system_heap = -1;
static uint64_t reserved_bytes;

bool gemv_q4k_supports_columns(uint32_t columns) {
    const char * enabled = getenv("GGML_ULTRA96_Q4K");
    const char * max = getenv("GGML_ULTRA96_Q4K_PREFILL_MAX");
    return (!enabled || strcmp(enabled, "0") != 0) &&
           (!max || !max[0] || columns <= strtoul(max, NULL, 10));
}

static uint64_t monotonic_ns(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t) now.tv_sec * 1000000000u + now.tv_nsec;
}

void ultra96_gemv_profile(void) {
    struct gemv_q4k_stats stats;
    if (device >= 0 && ioctl(device, GEMV_Q4K_STATS, &stats) == 0) {
        fprintf(stderr, "u96_gemv one=%llu two=%llu bytes=%llu device_ns=%llu dispatch_ns=%llu submit_ns=%llu\n",
                (unsigned long long)stats.one_vector_jobs, (unsigned long long)stats.two_vector_jobs,
                (unsigned long long)stats.weight_bytes, (unsigned long long)stats.busy_ns,
                (unsigned long long)stats.dispatch_ns, (unsigned long long)submit_ns);
    }
}

static void finish(void) {
    struct gemv_q4k_stats s;
    if (profile && ioctl(device, GEMV_Q4K_STATS, &s) == 0) {
        fprintf(stderr, "q4k: one=%llu two=%llu weight_bytes=%llu busy_ns=%llu dispatch_ns=%llu pinned_pages=%llu staged_bytes=%llu failures=%llu\n",
                (unsigned long long) s.one_vector_jobs, (unsigned long long) s.two_vector_jobs,
                (unsigned long long) s.weight_bytes, (unsigned long long) s.busy_ns,
                (unsigned long long) s.dispatch_ns, (unsigned long long) s.pinned_pages,
                (unsigned long long) s.staged_bytes,
                (unsigned long long) failures);
        fprintf(stderr, "q4k_hal: submit_ns=%llu\n", (unsigned long long) submit_ns);
    }
    if (dma_heaps) {
        uint64_t imported_bytes;
        if (ioctl(device, GEMV_Q4K_IMPORTED_BYTES, &imported_bytes) == 0) {
            fprintf(stderr, "u96_dmabuf imported_bytes=%llu\n", (unsigned long long) imported_bytes);
        }
        if (system_heap >= 0) {
            close(system_heap);
        }
        if (reserved_heap >= 0) {
            close(reserved_heap);
        }
    }
    close(device);
}

static bool open_device(void) {
    if (!initialized) {
        const char *enable = getenv("GGML_ULTRA96_Q4K");
        const char *stats = getenv("GGML_ULTRA96_Q4K_PROFILE");
        const char * tile = getenv("GGML_ULTRA96_Q4K_TILE_MIB");
        if (tile && tile[0]) {
            char * end;
            const unsigned long selected = strtoul(tile, &end, 10);
            if (*end == '\0' && selected >= 1 && selected <= 8) {
                tile_mib = selected;
            }
        }
        initialized = true;
        if (enable && strcmp(enable, "0") == 0) {
            return false;
        }
        profile = stats && strcmp(stats, "0") != 0;
        device = open("/dev/gemv_q4k", O_RDWR | O_CLOEXEC);
        if (device >= 0) {
            const char * heaps = getenv("GGML_ULTRA96_DMA_HEAPS");
            dma_heaps = heaps && strcmp(heaps, "1") == 0;
            if (dma_heaps) {
                reserved_heap = open("/dev/dma_heap/reserved", O_RDWR | O_CLOEXEC);
                system_heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
            }
            atexit(finish);
        }
    }
    return device >= 0;
}

bool gemv_q4k_available(void) {
    return open_device();
}

static bool weight_memory_available(uint64_t bytes) {
    FILE * info = fopen("/proc/meminfo", "r");
    if (!info) {
        return false;
    }
    unsigned long long available_kib = 0;
    char line[160];
    while (fgets(line, sizeof(line), info)) {
        if (sscanf(line, "MemAvailable: %llu kB", &available_kib) == 1) {
            break;
        }
    }
    fclose(info);
    const uint64_t required = ((bytes + 1023) / 1024) + 96 * 1024;
    if (available_kib < required) {
        fprintf(stderr, "u96_import stage=memory_guard available_kib=%llu required_kib=%llu\n",
                available_kib, (unsigned long long) required);
        return false;
    }
    return true;
}

/* Linux DMA_HEAP_IOCTL_ALLOC, for ARM sysroots predating linux/dma-heap.h. */
struct ultra96_heap_allocation {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#define ULTRA96_HEAP_ALLOC _IOWR('H', 0, struct ultra96_heap_allocation)

static int allocate_weight_dmabuf(int heap, uint64_t bytes) {
    if (heap < 0) {
        errno = ENODEV;
        return -1;
    }
    struct ultra96_heap_allocation request = {
        .len = bytes,
        .fd_flags = O_RDWR | O_CLOEXEC,
    };
    return ioctl(heap, ULTRA96_HEAP_ALLOC, &request) == 0 ? (int) request.fd : -1;
}

static uint32_t import_weights(const void * weights, uint64_t bytes, bool q3) {
    const size_t blocks = q3 ? bytes / GEMV_Q3K_WEIGHT_BYTES : 0;
    const size_t packed_bytes = q3 ? blocks * GEMV_Q3K_PADDED_BYTES : bytes;
    const uint64_t reserved_limit = UINT64_C(896) << 20;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || !weight_memory_available(packed_bytes)) {
        errno = ENOMEM;
        return 0;
    }
    const uint64_t allocation_bytes = (packed_bytes + page_size - 1) / page_size * page_size;
    int fd = -1;
    bool from_reserved = false;
    if (reserved_bytes + allocation_bytes <= reserved_limit) {
        fd = allocate_weight_dmabuf(reserved_heap, packed_bytes);
        from_reserved = fd >= 0;
    }
    if (fd < 0) {
        fd = allocate_weight_dmabuf(system_heap, packed_bytes);
    }
    if (fd < 0) {
        const int error = errno;
        fprintf(stderr, "u96_import stage=heap_alloc bytes=%zu errno=%d\n", packed_bytes, error);
        errno = error;
        return 0;
    }

    uint32_t handle = 0;
    const char *stage = "mmap";
    uint8_t * mapped = mmap(NULL, packed_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped != MAP_FAILED) {
        stage = "sync_start";
        struct dma_buf_sync sync = { .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE };
        if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0) {
            if (q3) {
                const uint8_t * source = weights;
                for (size_t i = 0; i < blocks; ++i) {
                    uint8_t * destination = mapped + i * GEMV_Q3K_PADDED_BYTES;
                    memcpy(destination, source + i * GEMV_Q3K_WEIGHT_BYTES, GEMV_Q3K_WEIGHT_BYTES);
                    memset(destination + GEMV_Q3K_WEIGHT_BYTES, 0,
                           GEMV_Q3K_PADDED_BYTES - GEMV_Q3K_WEIGHT_BYTES);
                }
            } else {
                memcpy(mapped, weights, bytes);
            }
            stage = "sync_end";
            sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
            if (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0) {
                struct gemv_q4k_import request = {
                    .bytes = packed_bytes,
                    .fd = fd,
                    .format = q3 ? GEMV_REGISTER_Q3_K_PADDED_DIRECT : GEMV_REGISTER_Q4_K_DIRECT,
                };
                stage = "driver_import";
                if (ioctl(device, GEMV_Q4K_IMPORT, &request) == 0) {
                    handle = request.handle;
                    if (from_reserved) {
                        reserved_bytes += allocation_bytes;
                    }
                }
            }
        }
        const int error = errno;
        munmap(mapped, packed_bytes);
        errno = error;
    }
    const int error = errno;
    close(fd);
    if (!handle) fprintf(stderr, "u96_import stage=%s bytes=%zu errno=%d\n", stage, packed_bytes, error);
    errno = error;
    return handle;
}

static uint32_t register_weights(const void *weights, uint64_t bytes, uint32_t format) {
    for (unsigned i = 0; i < registrations; ++i) {
        if (registered[i].weights == weights && registered[i].bytes == bytes && registered[i].format == format) {
            return registered[i].handle;
        }
    }
    if (registrations == GEMV_Q4K_MAX_REG) {
        ++register_failures;
        return 0;
    }

    struct gemv_q4k_register request = {
        .address = (uintptr_t) weights,
        .bytes = bytes,
        .reserved = format,
    };
    if (dma_heaps) {
        request.handle = import_weights(weights, bytes, format == GEMV_REGISTER_Q3_K);
        if (!request.handle && format == 0 && (errno == ENOMEM || errno == ENOSPC)) {
            const int import_error = errno;
            const char * pin = getenv("GGML_ULTRA96_PIN_Q4_FALLBACK");
            if (pin && strcmp(pin, "1") == 0) {
                /* Native Q4_K pages already have the layout expected by the SG core. */
                request.reserved = GEMV_REGISTER_Q4_K_DIRECT;
                const int rc = ioctl(device, GEMV_Q4K_REGISTER, &request);
                const int pin_error = rc < 0 ? errno : 0;
                if (rc < 0) {
                    request.handle = 0;
                }
                if (profile) {
                    fprintf(stderr, "u96_pin_q4 bytes=%llu import_errno=%d pin_errno=%d handle=%u\n",
                            (unsigned long long) bytes, import_error, pin_error, request.handle);
                }
                errno = pin_error;
            } else {
                errno = import_error;
            }
        }
    } else if (ioctl(device, GEMV_Q4K_REGISTER, &request) < 0) {
        request.handle = 0;
    }
    if (!request.handle) {
        ++failures;
        ++register_failures;
        if (profile && failures <= 8) {
            fprintf(stderr, "q4k: registration of %llu bytes failed: %m\n",
                    (unsigned long long) bytes);
        }
    }
    registered[registrations++] = (struct registration) { weights, bytes, request.handle, format };
    return request.handle;
}

static struct gemv_q4k_submit split_job;
static uint32_t split_rows;

uint32_t gemv_q4k_split_start(const void *weights, const void *activation, float *output,
                             uint32_t blocks, uint32_t rows) {
    static const void *split_weights;
    static uint32_t split_handle, resident_rows;
    if (!blocks || blocks > GEMV_Q4K_MAX_BLOCKS || rows < 2) {
        return 0;
    }
    const uint32_t row_bytes = blocks * GEMV_Q4K_WEIGHT_BYTES;
    const uint32_t cap_rows = (112u << 20) / row_bytes;
    const uint32_t max_rows = 2 * GEMV_Q4K_ENGINE_ROWS;
    const uint32_t slice = cap_rows < rows ? cap_rows : rows - 1;

    if (rows <= slice || !open_device() || !dma_heaps) {
        return 0;
    }
    if (split_weights != weights) {
        split_weights = weights;
        // Use the guarded DMA heap import. Do not pin the model file pages.
        resident_rows = slice;
        while (resident_rows) {
            const uint64_t bytes = (uint64_t) resident_rows * row_bytes;
            split_handle = import_weights(weights, bytes, false);
            const int error = split_handle ? 0 : errno;
            fprintf(stderr, "u96_vocab_register rows=%u bytes=%llu handle=%u errno=%d\n",
                    resident_rows, (unsigned long long) bytes, split_handle, error);
            if (split_handle || (error != ENOMEM && error != ENOSPC) || bytes <= (4u << 20)) {
                break;
            }
            resident_rows /= 2;
        }
    }
    if (!split_handle) {
        return 0;
    }

    struct gemv_q4k_submit request = {
        .activation = (uintptr_t) activation,
        .output0 = (uintptr_t) output,
        .handle = split_handle,
        .blocks = blocks,
        .rows = resident_rows < max_rows ? resident_rows : max_rows,
        .vectors = 1,
    };
    if (ioctl(device, GEMV_Q4K_START, &request) != 0) {
        ++submit_failures;
        fprintf(stderr, "u96_vocab_start errno=%d\n", errno);
        split_handle = 0;
        return 0;
    }
    split_job = request;
    split_rows = resident_rows;
    return resident_rows;
}

bool gemv_q4k_split_finish(uint64_t *wait_ns, uint64_t *copy_ns, bool *ready) {
    *wait_ns = 0;
    *copy_ns = 0;
    *ready = false;
    if (!split_rows) {
        return false;
    }
    bool first = true;
    for (;;) {
        struct gemv_q4k_finish timing;
        if (ioctl(device, GEMV_Q4K_FINISH, &timing) != 0) {
            ++submit_failures;
            fprintf(stderr, "u96_vocab_finish errno=%d\n", errno);
            split_rows = 0;
            return false;
        }
        if (first) {
            *ready = timing.ready != 0;
            first = false;
        }
        *wait_ns += timing.wait_ns;
        *copy_ns += timing.copy_ns;
        split_job.first_row += split_job.rows;
        split_job.output0 += (uint64_t) split_job.rows * sizeof(float);
        if (split_job.first_row == split_rows) {
            split_rows = 0;
            return true;
        }
        const uint32_t remaining = split_rows - split_job.first_row;
        const uint32_t max_rows = 2 * GEMV_Q4K_ENGINE_ROWS;
        split_job.rows = remaining < max_rows ? remaining : max_rows;
        if (ioctl(device, GEMV_Q4K_START, &split_job) != 0) {
            ++submit_failures;
            fprintf(stderr, "u96_vocab_start errno=%d\n", errno);
            split_rows = 0;
            return false;
        }
    }
}

bool gemv_k_run(bool q3, const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns) {
    if (!blocks || blocks > GEMV_Q4K_MAX_BLOCKS || !rows || !columns ||
        (uintptr_t) weights % 16 || !open_device()) {
        return false;
    }
    const uint32_t format = q3 ? GEMV_REGISTER_Q3_K : 0;
    const size_t weight_stride = blocks * (q3 ? GEMV_Q3K_WEIGHT_BYTES : GEMV_Q4K_WEIGHT_BYTES);
    const size_t activation_stride = blocks * GEMV_Q4K_ACT_BYTES;
    const uint32_t max_rows = 16384;
    /* Small physical allocations keep large output heads off the CPU when CMA is fragmented. */
    const uint32_t candidate_rows = (tile_mib << 20) / (q3 ? blocks * GEMV_Q3K_PADDED_BYTES : weight_stride);
    const uint32_t arena_rows = q3 ? candidate_rows & ~7u : candidate_rows;
    const uint32_t limit = dma_heaps ? max_rows : (max_rows < arena_rows ? max_rows : arena_rows);

    // Finish registration before writing any result. Otherwise the CPU
    // fallback repeats earlier DMA tiles when a later tile cannot fit in RAM.
    const uint32_t tiles = 1 + (rows - 1) / limit;
    if (tiles > GEMV_Q4K_MAX_REG) {
        return false;
    }
    uint32_t handles[GEMV_Q4K_MAX_REG];
    const uint32_t registrations_needed = dma_heaps ? 1 : tiles;
    for (uint32_t tile = 0; tile < registrations_needed; ++tile) {
        const uint32_t start_row = tile * limit;
        const uint32_t chunk = dma_heaps ? rows : (rows - start_row > limit ? limit : rows - start_row);
        const char * weight_tile = (const char *) weights + start_row * weight_stride;
        handles[tile] = register_weights(weight_tile, chunk * weight_stride, format);
        if (!handles[tile]) {
            return false;
        }
    }

    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t row = tile * limit;
        const uint32_t chunk = rows - row > limit ? limit : rows - row;
        const uint32_t handle = handles[dma_heaps ? 0 : tile];
        for (uint32_t column = 0; column < columns; ) {
            const uint32_t vectors = columns - column > 1 ? 2 : 1;
            char * output0 = (char *) output + column * output_stride + row * sizeof(float);
            struct gemv_q4k_submit request = {
                .activation = (uintptr_t) ((const char *) activation + column * activation_stride),
                .output0 = (uintptr_t) output0,
                .output1 = vectors == 2 ? (uintptr_t) (output0 + output_stride) : 0,
                .handle = handle,
                .first_row = dma_heaps ? row : 0,
                .blocks = blocks,
                .rows = chunk,
                .vectors = vectors,
            };
            const uint64_t start = profile ? monotonic_ns() : 0;
            const int rc = ioctl(device, GEMV_Q4K_SUBMIT, &request);
            const int ioctl_errno = errno;
            if (profile) {
                submit_ns += monotonic_ns() - start;
            }
            if (rc < 0) {
                errno = ioctl_errno;
                ++failures;
                ++submit_failures;
                if (profile && failures <= 8) {
                    perror("q4k: GEMV_Q4K_SUBMIT");
                }
                return false;
            }
            column += vectors;
        }
    }
    return true;
}
