"""Allow a single Q4_K device submission in a multithreaded ggml matmul (v2: edits ggml-cpu.c only;
the v2 HAL already contains gemv_q4k_supports_columns and the profiling)."""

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


if __name__ == "__main__":
    main(Path(sys.argv[1]))
