"""Apply an opt-in, single-sequence Granite SSM experiment to a scratch checkout."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
ops_path = root / "ggml/src/ggml-cpu/ops.cpp"
graph_path = root / "src/models/mamba-base.cpp"
ops = ops_path.read_text(encoding="utf-8")
graph = graph_path.read_text(encoding="utf-8")
if "granite_ssm_two_rows" in ops or "LLAMA_ULTRA96_SSM_DIRECT" in graph:
    raise SystemExit("Experiment already applied")

helper = r'''
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE) && defined(GGML_SIMD)
// Match ggml's four accumulators per row and share B and C loads across two rows.
static inline void granite_ssm_two_rows(
        const float * previous, float * next, float * output,
        float x0, float x1, const float * b, const float * c, float decay) {
    constexpr int states = 128;
    float32x4_t sums0[4] = {};
    float32x4_t sums1[4] = {};
    for (int i = 0; i < states; i += 16) {
        #pragma GCC unroll 4
        for (int lane = 0; lane < 4; ++lane) {
            const int k = i + 4 * lane;
            const auto input = vld1q_f32(b + k);
            const auto projection = vld1q_f32(c + k);
            const auto old0 = vmulq_n_f32(vld1q_f32(previous + k), decay);
            const auto old1 = vmulq_n_f32(vld1q_f32(previous + states + k), decay);
            const auto state0 = vaddq_f32(old0, vmulq_n_f32(input, x0));
            const auto state1 = vaddq_f32(old1, vmulq_n_f32(input, x1));
            sums0[lane] = vfmaq_f32(sums0[lane], state0, projection);
            sums1[lane] = vfmaq_f32(sums1[lane], state1, projection);
            vst1q_f32(next + k, state0);
            vst1q_f32(next + states + k, state1);
        }
    }
    GGML_F32_VEC_REDUCE(output[0], sums0);
    GGML_F32_VEC_REDUCE(output[1], sums1);
}
#endif

'''
def replace_once(text, before, after):
    if text.count(before) != 1:
        raise SystemExit("Unsupported source or ambiguous anchor: " + before[:90])
    return text.replace(before, after, 1)

ops = replace_once(ops, "static void ggml_compute_forward_ssm_scan_f32(",
                   helper + "static void ggml_compute_forward_ssm_scan_f32(")
start = ops.index("static void ggml_compute_forward_ssm_scan_f32(")
end = ops.index("\nvoid ggml_compute_forward_ssm_scan(", start)
scan = ops[start:end]
scan = replace_once(scan, "    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}\n", """
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}
    ggml_tensor * state_destination = dst->src[7];
""")
scan = replace_once(scan, "    // heads per thread\n", """
    if (state_destination) {
        GGML_ASSERT(ns == 1 && nt == 1 && K == 1 && src3->ne[0] == 1);
        GGML_ASSERT(state_destination->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(state_destination));
        GGML_ASSERT(ggml_nbytes(state_destination) == src0->nb[3]);
    }

    // heads per thread
""")
scan = replace_once(scan, "        for (int i2 = 0; i2 < nt; ++i2) {", """        if (state_destination) {
            s = (float *) state_destination->data;
        }

        for (int i2 = 0; i2 < nt; ++i2) {""")
decay_line = "                    const float dA = expf(dt_soft_plus * A[h]);\n"
anchor = decay_line + "                    const int g = h / (nh / ng); // repeat_interleave\n\n                    // dim"
scan = replace_once(scan, anchor, decay_line + """                    const int g = h / (nh / ng); // repeat_interleave
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__ARM_FEATURE_SVE) && defined(GGML_SIMD)
                    if (state_destination && nc == 128 && nr == 64) {
                        for (int i1 = 0; i1 < nr; i1 += 2) {
                            const int ii = i1 + h*nr;
                            granite_ssm_two_rows(s0 + ii*nc, s + ii*nc, y + ii,
                                    x[ii] * dt_soft_plus, x[ii + 1] * dt_soft_plus, B + g*nc, C + g*nc, dA);
                        }
                        continue;
                    }
#endif

                    // dim""")
ops = ops[:start] + scan + ops[end:]
mamba2 = graph.index("llm_build_mamba_base::build_mamba2_layer(")
prefix, body = graph[:mamba2], graph[mamba2:]
anchor = "        auto get_ssm_rows = [&](ggml_context * ctx, ggml_tensor * states, ggml_tensor * ids) {"
body = replace_once(body, anchor, """        ggml_tensor * state_destination = nullptr;
#if defined(__linux__) && defined(__aarch64__)
        const char * direct = std::getenv("LLAMA_ULTRA96_SSM_DIRECT");
        if (direct && direct[0] == '1' && !llama_supports_gpu_offload() &&
            model.arch == LLM_ARCH_GRANITE_HYBRID && n_seqs == 1 && n_seq_tokens == 1 &&
            mctx_cur->get_n_rs() == 1 && K == 1 && A->ne[0] == 1 &&
            ssm_states_all->type == GGML_TYPE_F32 && ggml_is_contiguous(ssm_states_all)) {
            state_destination = ggml_view_1d(ctx0, ssm_states_all, d_state*d_inner, kv_head*ssm_states_all->nb[1]);
        }
#endif

""" + anchor)
body = replace_once(body, "            return ggml_ssm_scan(ctx, ssm, x, dt, A, B, C, ids, K);", """            ggml_tensor * scan = ggml_ssm_scan(ctx, ssm, x, dt, A, B, C, ids, K);
            scan->src[7] = state_destination;
            return scan;""")
lo = body.index("        const int64_t D            = d_state * d_inner;")
hi = body.index("\n        ggml_tensor * y = ggml_view_4d(ctx0, y_ssm", lo)
old = body[lo:hi].rstrip()
body = body[:lo] + "        if (!state_destination) {\n" + "\n".join("    " + line if line else line for line in old.splitlines()) + "\n        }\n" + body[hi:]
graph = prefix + body
if "#include <cstdlib>" not in graph:
    graph = "#include <cstdlib>\n\n" + graph
# Path.write_text(newline=...) needs Python 3.10; open() works on every version
with open(str(ops_path), "w", encoding="utf-8", newline="\n") as f:
    f.write(ops)
with open(str(graph_path), "w", encoding="utf-8", newline="\n") as f:
    f.write(graph)
