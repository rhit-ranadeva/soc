#!/usr/bin/env python3
"""Install the v2 Q4_K offload (zero system calls per job) and optional per-op profiling into a llama.cpp tree.

    python3 apply_v2.py <llama.cpp root>               # hook + v2 HAL + op profiling
    python3 apply_v2.py <llama.cpp root> --ssm         # also the Granite SSM experiment (apply_ssm_direct.py)
    python3 apply_v2.py <llama.cpp root> --no-profile  # without the per-op profiler

What it does, in order (every step is skipped if it is already there, so it is safe to run twice):
  1. apply_q4k_patch.py          the mul_mat hook, CMake entry, HAL/uapi files (the originals)
  2. enable_threaded_offload.py  lets thread 0 of a multi-threaded matmul own the submission
                                 (v2: only edits ggml-cpu.c; the HAL already contains its part)
  3. copies the v2 HAL (hal/gemv_q4k_hal.c/.h) and driver/gemv_q4k_uapi.h over the originals
  4. optionally apply_ssm_direct.py
  5. the op profiler in ggml-cpu.c (inactive unless GGML_PROFILE_OPS=1 is set at run time):
        GGML_PROFILE_OPS=1 ./llama-server ...   prints, at exit, time per graph op for decode and for prompt
        graphs (one graph = one token step), so the share of Mamba scan, attention, norms, matmuls on the CPU
        and matmuls on the FPGA is visible without any other tool.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "BEGIN Q4K_PROFILE"

PROFILER = r'''// BEGIN Q4K_PROFILE
// Per-op wall time of ggml graph nodes (thread 0, barrier to barrier), enabled with GGML_PROFILE_OPS=1.
#include <time.h>
#define Q4K_PROF_VARIANTS 4   // 0 other, 1 Q4_K weights (offload candidate), 2 other quantized weights, 3 fused
struct q4k_prof_cell { uint64_t ns, calls; };
static struct q4k_prof_cell q4k_prof[2][GGML_OP_COUNT + 1][Q4K_PROF_VARIANTS];
static uint64_t q4k_prof_graphs[2], q4k_prof_graph_ns[2];
static int q4k_prof_state;            // 0 not decided, 1 on, -1 off
static int q4k_prof_set;              // 0 decode graph (1 token), 1 prompt graph
static uint64_t q4k_prof_graph_t0;

static uint64_t q4k_prof_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t) t.tv_sec * 1000000000u + (uint64_t) t.tv_nsec;
}

static void q4k_prof_report(void) {
    static const char * const variant[Q4K_PROF_VARIANTS] = { "", "(Q4_K weights)", "(other quantized)", "(fused)" };
    for (int set = 0; set < 2; ++set) {
        if (!q4k_prof_graphs[set]) {
            continue;
        }
        fprintf(stderr, "\nggml_profile: %s graphs: %llu, %.1f ms per graph on average\n",
                set ? "prompt (more than one token)" : "decode (one token)", (unsigned long long) q4k_prof_graphs[set],
                q4k_prof_graph_ns[set] / 1e6 / (double) q4k_prof_graphs[set]);
        fprintf(stderr, "  %-28s %10s %12s %10s\n", "op", "calls/graph", "ms/graph", "share");
        for (int shown = 0; shown < 14; ++shown) {
            int bo = -1, bv = -1;
            uint64_t best = 0;
            for (int o = 0; o <= GGML_OP_COUNT; ++o) {
                for (int v = 0; v < Q4K_PROF_VARIANTS; ++v) {
                    if (q4k_prof[set][o][v].ns > best) {
                        best = q4k_prof[set][o][v].ns;
                        bo = o;
                        bv = v;
                    }
                }
            }
            if (bo < 0) {
                break;
            }
            fprintf(stderr, "  %-14s %-13s %10.1f %12.2f %9.1f%%\n", bo < GGML_OP_COUNT ? ggml_op_name((enum ggml_op) bo) : "?",
                    variant[bv], (double) q4k_prof[set][bo][bv].calls / (double) q4k_prof_graphs[set],
                    best / 1e6 / (double) q4k_prof_graphs[set],
                    100.0 * (double) best / (double) (q4k_prof_graph_ns[set] ? q4k_prof_graph_ns[set] : 1));
            q4k_prof[set][bo][bv].ns = 0;        // consumed: the next pass shows the next entry
        }
    }
}

static void q4k_prof_graph_begin(int ith, const struct ggml_cgraph * g) {
    if (ith != 0) {
        return;
    }
    if (q4k_prof_state == 0) {
        const char * e = getenv("GGML_PROFILE_OPS");
        q4k_prof_state = (e && e[0] && e[0] != '0') ? 1 : -1;
        if (q4k_prof_state > 0) {
            atexit(q4k_prof_report);
        }
    }
    if (q4k_prof_state < 0) {
        return;
    }
    q4k_prof_set = 0;
    for (int i = 0; i < g->n_nodes; ++i) {
        if (g->nodes[i]->op == GGML_OP_MUL_MAT) {
            q4k_prof_set = g->nodes[i]->ne[1] > 1 ? 1 : 0;
            break;
        }
    }
    q4k_prof_graph_t0 = q4k_prof_clock();
}

static void q4k_prof_graph_end(int ith) {
    if (ith == 0 && q4k_prof_state > 0) {
        q4k_prof_graph_ns[q4k_prof_set] += q4k_prof_clock() - q4k_prof_graph_t0;
        ++q4k_prof_graphs[q4k_prof_set];
    }
}

static uint64_t q4k_prof_now(int ith) {
    return (ith == 0 && q4k_prof_state > 0) ? q4k_prof_clock() : 0;
}

static void q4k_prof_end(int ith, const struct ggml_tensor * node, int fused, uint64_t t0) {
    if (ith != 0 || q4k_prof_state <= 0 || !t0) {
        return;
    }
    int v = 0;
    if (fused > 0) {
        v = 3;
    } else if (node->op == GGML_OP_MUL_MAT && node->src[0]) {
        v = node->src[0]->type == GGML_TYPE_Q4_K ? 1 : (ggml_is_quantized(node->src[0]->type) ? 2 : 0);
    }
    struct q4k_prof_cell * c = &q4k_prof[q4k_prof_set][(int) node->op <= GGML_OP_COUNT ? (int) node->op : GGML_OP_COUNT][v];
    c->ns += q4k_prof_clock() - t0;
    c->calls += 1;
}
// END Q4K_PROFILE

'''


def die(msg):
    sys.exit("apply_v2: " + msg)


def run_script(name, *args):
    r = subprocess.run([sys.executable, str(HERE / name), *map(str, args)])
    if r.returncode:
        die(name + " failed")


CMAKE_BLOCK = """    if ((CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_SYSTEM_ARCH STREQUAL "ARM") OR GGML_Q4K_FORCE)
        list(APPEND GGML_CPU_SOURCES ggml-cpu/gemv_q4k_hal.c)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_ULTRA96_Q4K)
    endif()

"""


def ensure_cmake(root):
    """Robust CMake entry (the original script's anchor only exists in the course tree)."""
    path = root / "ggml/src/ggml-cpu/CMakeLists.txt"
    text = path.read_text(encoding="utf-8")
    if "gemv_q4k_hal.c" in text:
        return
    anchor = "    target_compile_features(${GGML_CPU_NAME} PRIVATE"
    if text.count(anchor) < 1:
        print("CMake: anchor not found, leaving it to apply_q4k_patch.py")
        return
    i = text.index(anchor)
    path.write_text(text[:i] + CMAKE_BLOCK + text[i:], encoding="utf-8")
    print("added the HAL to ggml-cpu/CMakeLists.txt")


def add_profiler(root):
    path = root / "ggml/src/ggml-cpu/ggml-cpu.c"
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print("profiler already installed")
        return True
    a = "static thread_ret_t ggml_graph_compute_thread(void * data) {\n"
    if text.count(a) != 1:
        print("profiler: ggml_graph_compute_thread() not found, skipped")
        return False
    text = text.replace(a, PROFILER + a)
    # graph begin, after cplan is known
    b = "    const struct ggml_cplan  * cplan  = tp->cplan;\n"
    if text.count(b) < 1:
        print("profiler: cplan anchor not found, skipped")
        return False
    i = text.index(b, text.index(a))
    text = text[:i + len(b)] + "    q4k_prof_graph_begin(state->ith, cgraph);\n" + text[i + len(b):]
    # per node: start
    m = re.search(r"^( +)const int n_fused = ggml_cpu_try_fuse_ops\(", text[text.index(a):], re.M)
    start = text.index(a)
    if m:
        pos = start + m.start()
        text = text[:pos] + m.group(1) + "const uint64_t q4k_t0 = q4k_prof_now(state->ith);\n" + text[pos:]
    else:
        m = re.search(r"^( +)ggml_compute_forward\(&params, node\);\n", text[start:], re.M)
        if not m:
            print("profiler: node loop anchor not found, skipped")
            return False
        pos = start + m.start()
        text = text[:pos] + m.group(1) + "const uint64_t q4k_t0 = q4k_prof_now(state->ith);\n" + m.group(1) + \
            "const int n_fused = 0;\n" + text[pos:]
    # per node: end, after the barrier that closes the iteration
    c = "        if (node_n + 1 < cgraph->n_nodes) {\n            ggml_barrier(state->threadpool);\n        }\n"
    j = text.find(c, start)
    if j < 0:
        print("profiler: barrier anchor not found, skipped")
        return False
    text = text[:j + len(c)] + "        q4k_prof_end(state->ith, node, n_fused, q4k_t0);\n" + text[j + len(c):]
    # graph end
    d = "#ifdef GGML_USE_CPU_RISCV64_SPACEMIT\n    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);"
    k = text.find(d, start)
    if k < 0:
        print("profiler: end anchor not found, skipped")
        return False
    text = text[:k] + "    q4k_prof_graph_end(state->ith);\n\n" + text[k:]
    path.write_text(text, encoding="utf-8")
    print("installed the op profiler (enable with GGML_PROFILE_OPS=1)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llama", type=Path)
    ap.add_argument("--ssm", action="store_true", help="also apply the Granite SSM experiment")
    ap.add_argument("--no-profile", action="store_true")
    a = ap.parse_args()
    root = a.llama.resolve()
    cpu_c = root / "ggml/src/ggml-cpu/ggml-cpu.c"
    if not cpu_c.is_file():
        die("not a llama.cpp checkout: " + str(root))
    text = cpu_c.read_text(encoding="utf-8")
    ensure_cmake(root)
    if "gemv_q4k_run(" not in text:
        run_script("apply_q4k_patch.py", root)
        text = cpu_c.read_text(encoding="utf-8")
    if "gemv_q4k_supports_columns(" not in text:
        run_script("enable_threaded_offload.py", root)
    cpu = root / "ggml/src/ggml-cpu"
    shutil.copyfile(HERE / "hal" / "gemv_q4k_hal.c", cpu / "gemv_q4k_hal.c")
    shutil.copyfile(HERE / "hal" / "gemv_q4k_hal.h", cpu / "gemv_q4k_hal.h")
    shutil.copyfile(HERE / "driver" / "gemv_q4k_uapi.h", cpu / "gemv_q4k_uapi.h")
    print("installed the v2 HAL (mmap path) and uapi")
    if a.ssm:
        run_script("apply_ssm_direct.py", root)
    if not a.no_profile:
        add_profiler(root)


if __name__ == "__main__":
    main()
