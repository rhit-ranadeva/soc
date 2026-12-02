#include "gemv_q4k_hal.h"
#include "gemv_q4k_uapi.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

struct registration {
    const void *weights;
    uint64_t bytes;
    uint32_t handle;
};

/* The ggml hook uses one compute thread. A process serves one mapped model. */
static struct registration registered[GEMV_Q4K_MAX_REG];
static unsigned registrations;
static int device = -1;
static bool initialized, profile;
static uint64_t failures;

static void finish(void) {
    struct gemv_q4k_stats s;
    if (profile && ioctl(device, GEMV_Q4K_STATS, &s) == 0) {
        fprintf(stderr, "q4k: one=%llu two=%llu weight_bytes=%llu busy_ns=%llu dispatch_ns=%llu pinned_pages=%llu staged_bytes=%llu failures=%llu\n",
                (unsigned long long) s.one_vector_jobs, (unsigned long long) s.two_vector_jobs,
                (unsigned long long) s.weight_bytes, (unsigned long long) s.busy_ns,
                (unsigned long long) s.dispatch_ns, (unsigned long long) s.pinned_pages,
                (unsigned long long) s.staged_bytes,
                (unsigned long long) failures);
    }
    close(device);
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
            atexit(finish);
        }
    }
    return device >= 0;
}

static uint32_t register_weights(const void *weights, uint64_t bytes) {
    for (unsigned i = 0; i < registrations; ++i) {
        if (registered[i].weights == weights && registered[i].bytes == bytes) {
            return registered[i].handle;
        }
    }
    if (registrations == GEMV_Q4K_MAX_REG) {
        return 0;
    }

    struct gemv_q4k_register request = {
        .address = (uintptr_t) weights,
        .bytes = bytes,
    };
    if (ioctl(device, GEMV_Q4K_REGISTER, &request) < 0) {
        ++failures;
        if (profile && failures <= 8) {
            fprintf(stderr, "q4k: registration of %llu bytes failed: %m\n",
                    (unsigned long long) bytes);
        }
    }
    registered[registrations++] = (struct registration) { weights, bytes, request.handle };
    return request.handle;
}

bool gemv_q4k_run(const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns) {
    if (!blocks || blocks > GEMV_Q4K_MAX_BLOCKS || !rows || !columns ||
        (uintptr_t) weights % 16 || !open_device()) {
        return false;
    }
    const size_t weight_stride = blocks * GEMV_Q4K_WEIGHT_BYTES;
    const size_t activation_stride = blocks * GEMV_Q4K_ACT_BYTES;
    const uint32_t max_rows = 2 * GEMV_Q4K_ENGINE_ROWS;
    /* Small physical allocations keep large output heads off the CPU when CMA is fragmented. */
    const uint32_t arena_rows = (8u << 20) / weight_stride;
    const uint32_t limit = max_rows < arena_rows ? max_rows : arena_rows;

    for (uint32_t row = 0; row < rows; ) {
        const uint32_t chunk = rows - row > limit ? limit : rows - row;
        const char * weight_tile = (const char *) weights + row * weight_stride;
        const uint32_t handle = register_weights(weight_tile, chunk * weight_stride);
        if (!handle) {
            return false;
        }
        for (uint32_t column = 0; column < columns; ) {
            const uint32_t vectors = columns - column > 1 ? 2 : 1;
            char * output0 = (char *) output + column * output_stride + row * sizeof(float);
            struct gemv_q4k_submit request = {
                .activation = (uintptr_t) ((const char *) activation + column * activation_stride),
                .output0 = (uintptr_t) output0,
                .output1 = vectors == 2 ? (uintptr_t) (output0 + output_stride) : 0,
                .handle = handle,
                .blocks = blocks,
                .rows = chunk,
                .vectors = vectors,
            };
            if (ioctl(device, GEMV_Q4K_SUBMIT, &request) < 0) {
                ++failures;
                if (profile && failures <= 8) {
                    perror("q4k: GEMV_Q4K_SUBMIT");
                }
                return false;
            }
            column += vectors;
        }
        row += chunk;
    }
    return true;
}
