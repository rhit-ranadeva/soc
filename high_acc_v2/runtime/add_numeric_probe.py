"""Add an opt-in CPU comparison for sampled FPGA outputs."""

from pathlib import Path
import sys


def main(root):
    path = root / "ggml/src/ggml-cpu/ggml-cpu.c"
    text = path.read_text(encoding="utf-8")
    old = "            // The CPU fallback's shared chunk counter always starts nonnegative."
    if text.count(old) != 1:
        raise SystemExit("Apply enable_threaded_offload.py to a compatible build first")
    probe = """            if (getenv("GGML_ULTRA96_Q4K_COMPARE")) {
                static atomic_int checked[2];
                const int phase = ne11 > 1;
                if (atomic_fetch_add_explicit(&checked[phase], 1, memory_order_relaxed) < 64) {
                    const int64_t rows[] = { 0, ne01 / 2, ne01 - 1 };
                    const size_t stride = ggml_row_size(vec_dot_type, ne00);
                    double worst = 0;
                    for (int r = 0; r < 3; ++r) {
                        for (int j = 0; j <= phase; ++j) {
                            const int64_t column = j == 0 ? 0 : ne11 - 1;
                            float expected;
                            type_traits_cpu[src0->type].vec_dot((int)ne00, &expected, 0,
                                (const char *)src0->data + rows[r] * nb01, 0,
                                (const char *)params->wdata + column * stride, 0, 1);
                            const float actual = ((const float *)
                                ((const char *)dst->data + column * nb1))[rows[r]];
                            const double error = fabs((double)actual - expected) / (1 + fabs(expected));
                            worst = isfinite(error) ? fmax(worst, error) : INFINITY;
                        }
                    }
                    fprintf(stderr, "q4k_numeric: columns=%lld width=%lld rows=%lld normalized_error=%.8g\\n",
                            (long long)ne11, (long long)ne00, (long long)ne01, worst);
                }
            }
"""
    path.write_text(text.replace(old, probe + old, 1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
