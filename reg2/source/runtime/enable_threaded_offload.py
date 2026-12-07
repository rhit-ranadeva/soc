"""Allow a single Q4_K device submission in a multithreaded ggml matmul."""

from pathlib import Path
import sys


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"Unrecognized source: {old[:90]}")
    return text.replace(old, new)


def main(root):
    cpu = root / "ggml" / "src" / "ggml-cpu"
    path = cpu / "ggml-cpu.c"
    text = path.read_text(encoding="utf-8")
    lo = text.index("#ifdef GGML_USE_ULTRA96_Q4K", text.index("void ggml_compute_forward_mul_mat("))
    hi = text.index("#endif", lo)
    hook = replace_once(text[lo:hi], "if (nth == 1 && !params->use_ref &&",
                        "if (!params->use_ref &&")
    hook = replace_once(hook, """        gemv_q4k_run(src0->data, params->wdata, (float *) dst->data, nb1,
                    (uint32_t) (ne00 / 256), (uint32_t) ne01, (uint32_t) ne11)) {
        return;
    }
""", """        gemv_q4k_supports_columns((uint32_t) ne11)) {
        if (ith == 0 &&
            gemv_q4k_run(src0->data, params->wdata, (float *) dst->data, nb1,
                        (uint32_t) (ne00 / 256), (uint32_t) ne01, (uint32_t) ne11)) {
            // The CPU fallback's shared chunk counter always starts nonnegative.
            atomic_store_explicit(&params->threadpool->current_chunk,
                                  -1, memory_order_relaxed);
        }
        ggml_barrier(params->threadpool);
        if (atomic_load_explicit(&params->threadpool->current_chunk,
                                 memory_order_relaxed) < 0) {
            return;
        }
        // All CPU workers recompute the entire result if any DMA tile failed.
    }
""")
    path.write_text(text[:lo] + hook + text[hi:], encoding="utf-8")

    header = cpu / "gemv_q4k_hal.h"
    text = replace_once(header.read_text(encoding="utf-8"), "bool gemv_q4k_run(",
                        "bool gemv_q4k_supports_columns(uint32_t columns);\n\nbool gemv_q4k_run(")
    header.write_text(text, encoding="utf-8")

    hal = cpu / "gemv_q4k_hal.c"
    text = hal.read_text(encoding="utf-8")
    text = replace_once(text, "#include <unistd.h>", "#include <unistd.h>\n#include <time.h>")
    text = replace_once(text, "/* The ggml hook uses one compute thread. A process serves one mapped model. */",
                        "/* ggml thread zero owns submissions. A process serves one mapped model. */")
    text = replace_once(text, "static uint64_t failures;", """static uint64_t failures;
static uint64_t submit_ns;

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
}""")
    text = replace_once(text, "                (unsigned long long) failures);",
                        "                (unsigned long long) failures);\n"
                        '        fprintf(stderr, "q4k_hal: submit_ns=%llu\\n", (unsigned long long) submit_ns);')
    text = replace_once(text, "            if (ioctl(device, GEMV_Q4K_SUBMIT, &request) < 0) {",
                        """            const uint64_t start = profile ? monotonic_ns() : 0;
            const int rc = ioctl(device, GEMV_Q4K_SUBMIT, &request);
            const int ioctl_errno = errno;
            if (profile) {
                submit_ns += monotonic_ns() - start;
            }
            if (rc < 0) {
                errno = ioctl_errno;""")
    text = replace_once(text, "#include <fcntl.h>", "#include <errno.h>\n#include <fcntl.h>")
    hal.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
