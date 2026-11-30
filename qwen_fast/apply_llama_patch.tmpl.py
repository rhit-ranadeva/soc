#!/usr/bin/env python3
"""Install the whole-token Qwen FPGA offload into a llama.cpp tree.

    python3 apply_llama_patch.py <llama.cpp root>            # patch
    python3 apply_llama_patch.py <llama.cpp root> --revert   # restore the original files
    python3 apply_llama_patch.py <llama.cpp root> --check    # only verify the anchors

This single file carries every header it needs.  It

  1. writes qwen_hal.h, qwen_abi.h, qwen_layout.h, qwen_pack.h and
     ggml_qwen_fpga.h into ggml/src/ggml-cpu/,
  2. ggml/src/ggml-cpu/ggml-cpu.c: includes the hook and calls qw_try_graph()
     from ggml_cpu_try_fuse_ops() (graph level, replaces inp_embd..result_output)
     and qw_post_node() after each node (only used by QWEN_VALIDATE=1),
  3. ggml/src/ggml-backend.cpp: lets the CPU buffer type hand out the KV cache
     from the accelerator arena while the hint flag is set,
  4. src/llama-kv-cache.cpp: sets that flag while the KV cache is allocated,
  5. src/llama-model.cpp: skips CPU weight repacking when /dev/fpga_qwen exists
     (the accelerator needs the plain 34-byte Q8_0 block layout).

Originals are saved as <file>.pre_qwen.  Safe to run twice.  Aarch64 Linux
only; build with -DGGML_QWEN_FPGA_DISABLE to compile it out.

Do not edit the embedded headers here; edit the sources and run build_patch.py.
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

MARK = "QWEN_FPGA"
EMBEDDED = {
@@EMBED@@
}

CPU_DIR = Path("ggml/src/ggml-cpu")
CPU_C = CPU_DIR / "ggml-cpu.c"
BACKEND = Path("ggml/src/ggml-backend.cpp")
KVCACHE = Path("src/llama-kv-cache.cpp")
MODEL = Path("src/llama-model.cpp")

INCLUDE_C = """// BEGIN QWEN_FPGA
#if !defined(GGML_QWEN_FPGA_DISABLE) && defined(__linux__) && defined(__aarch64__)
#define GGML_QWEN_FPGA 1
#include "ggml_qwen_fpga.h"
#endif
// END QWEN_FPGA
"""

FUSE_HOOK = """    // BEGIN QWEN_FPGA
#ifdef GGML_QWEN_FPGA
    {
        const int qwen_skip = qw_try_graph(cgraph, node_n, params);
        if (qwen_skip > 0) {
            return qwen_skip;
        }
    }
#endif
    // END QWEN_FPGA
"""

POST_HOOK = """            // BEGIN QWEN_FPGA
#ifdef GGML_QWEN_FPGA
            qw_post_node(&params, node);
#endif
            // END QWEN_FPGA
"""

BACKEND_DEF = """// BEGIN QWEN_FPGA
extern "C" {
__attribute__((visibility("default"))) void * (*ggml_qwen_kv_alloc_hook)(size_t size) = NULL;
__attribute__((visibility("default"))) int ggml_qwen_kv_hint = 0;
}
// END QWEN_FPGA

"""

BACKEND_USE = """    // BEGIN QWEN_FPGA
    if (ggml_qwen_kv_hint && ggml_qwen_kv_alloc_hook) {
        void * qwen_data = ggml_qwen_kv_alloc_hook(size);
        if (qwen_data) {
            return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_from_ptr_i, qwen_data, size);
        }
    }
    // END QWEN_FPGA
"""

KV_DECL = """// BEGIN QWEN_FPGA
extern "C" { extern int ggml_qwen_kv_hint; }
// END QWEN_FPGA
"""


MODEL_USE = r"""    // BEGIN QWEN_FPGA
    // the accelerator needs the plain Q8_0 layout: no CPU weight repacking when it is present
    bool qwen_plain_weights = false;
#if defined(__linux__) && defined(__aarch64__) && !defined(GGML_QWEN_FPGA_DISABLE)
    {
        const char * qwen_env = getenv("QWEN_FPGA");
        qwen_plain_weights = access("/dev/fpga_qwen", F_OK) == 0 && !(qwen_env != nullptr && strcmp(qwen_env, "0") == 0);
        if (qwen_plain_weights) {
            LLAMA_LOG_INFO("%s: /dev/fpga_qwen present, CPU weight repacking is disabled\n", __func__);
        }
    }
#endif
    // END QWEN_FPGA
"""

MODEL_INC = """// BEGIN QWEN_FPGA
#if defined(__linux__)
#include <unistd.h>
#endif
#include <cstdlib>
#include <cstring>
// END QWEN_FPGA
"""


def die(msg):
    sys.exit("apply_llama_patch: " + msg)


def read(path):
    raw = path.read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw


def write(path, text, crlf):
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def backup(path):
    b = path.with_name(path.name + ".pre_qwen")
    if not b.exists():
        shutil.copyfile(path, b)


def patch_cpu_c(text):
    # 1. include after the last top-level quoted/system include in the first 80 lines
    lines = text.split("\n")
    last, depth = -1, 0
    for i, l in enumerate(lines[:80]):
        s = l.strip()
        if re.match(r"#\s*(if|ifdef|ifndef)\b", s):
            depth += 1
        elif re.match(r"#\s*endif\b", s):
            depth -= 1
        elif depth == 0 and re.match(r"#\s*include\b", s):
            last = i
    if last < 0:
        die("no #include found near the top of ggml-cpu.c")
    lines[last + 1:last + 1] = INCLUDE_C.rstrip("\n").split("\n")
    text = "\n".join(lines)

    # 2. graph hook at the top of ggml_cpu_try_fuse_ops (after the node is read)
    m = re.search(r"^static int ggml_cpu_try_fuse_ops\(", text, re.M)
    if not m:
        die("ggml_cpu_try_fuse_ops() not found: this llama.cpp version has no fusion hook")
    anchor = "    struct ggml_tensor * node = cgraph->nodes[node_n];\n"
    pos = text.find(anchor, m.start())
    if pos < 0 or pos - m.start() > 1500:
        die("anchor 'struct ggml_tensor * node = cgraph->nodes[node_n];' not found in ggml_cpu_try_fuse_ops")
    pos += len(anchor)
    text = text[:pos] + "\n" + FUSE_HOOK + text[pos:]

    # 3. post-node hook in ggml_graph_compute_thread
    m = re.search(r"^static thread_ret_t ggml_graph_compute_thread\(", text, re.M)
    if not m:
        die("ggml_graph_compute_thread() not found")
    anchor = "            ggml_compute_forward(&params, node);\n"
    pos = text.find(anchor, m.start())
    if pos < 0 or pos - m.start() > 3000:
        die("anchor 'ggml_compute_forward(&params, node);' not found in ggml_graph_compute_thread")
    pos += len(anchor)
    return text[:pos] + POST_HOOK + text[pos:]


def patch_backend(text):
    m = re.search(r"^static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer\([^)]*\) \{\n", text, re.M)
    if not m:
        die("ggml_backend_cpu_buffer_type_alloc_buffer() not found in ggml-backend.cpp")
    if "ggml_backend_cpu_buffer_from_ptr_i" not in text[:m.start()]:
        die("ggml_backend_cpu_buffer_from_ptr_i is not defined before the CPU alloc function")
    text = text[:m.end()] + BACKEND_USE + text[m.end():]
    return text[:m.start()] + BACKEND_DEF + text[m.start():]


def patch_kv(text):
    anchor = re.search(r"^    for \(auto & \[buft, ctx\] : ctx_map\) \{\n        ggml_backend_buffer_t buf = ctxs_bufs\.emplace\(", text, re.M)
    if not anchor:
        die("KV cache allocation loop not found in llama-kv-cache.cpp")
    end = text.find("\n    }\n", anchor.end())
    if end < 0:
        die("end of the KV cache allocation loop not found")
    end += len("\n    }\n")
    text = text[:end] + "    ggml_qwen_kv_hint = 0;\n" + text[end:]
    text = text[:anchor.start()] + "    ggml_qwen_kv_hint = 1;\n" + text[anchor.start():]
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines[:60]) if l.startswith("#include"))
    lines[last + 1:last + 1] = ["", *KV_DECL.rstrip("\n").split("\n")]
    return "\n".join(lines)


def patch_model(text):
    old = "    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);\n"
    if text.count(old) != 1:
        die("make_cpu_buft_list(devices, params.use_extra_bufts, ...) call not found once in llama-model.cpp")
    new = "    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts && !qwen_plain_weights, params.no_host);\n"
    text = text.replace(old, MODEL_USE + new)
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines[:80]) if l.startswith("#include"))
    lines[last + 1:last + 1] = ["", *MODEL_INC.rstrip("\n").split("\n")]
    return "\n".join(lines)


def run(root, revert, check):
    targets = [(root / CPU_C, patch_cpu_c), (root / BACKEND, patch_backend), (root / KVCACHE, patch_kv), (root / MODEL, patch_model)]
    for path, _ in targets:
        if not path.is_file():
            die("missing " + str(path))
    if revert:
        for path, _ in targets:
            b = path.with_name(path.name + ".pre_qwen")
            if b.exists():
                shutil.copyfile(b, path)
                print("restored", path)
        for name in EMBEDDED:
            if (root / CPU_DIR / name).exists():
                (root / CPU_DIR / name).unlink()
        print("removed the embedded headers")
        return
    todo = []
    for path, fn in targets:
        text, crlf = read(path)
        if MARK in text:
            print("already patched:", path)
            continue
        todo.append((path, fn(text), crlf))   # dies here if an anchor is missing
    if check:
        print("all anchors found; nothing written")
        return
    for path, new, crlf in todo:
        backup(path)
        write(path, new, crlf)
        print("patched", path)
    for name, content in EMBEDDED.items():
        with open(str(root / CPU_DIR / name), "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    print("wrote", ", ".join(EMBEDDED), "->", root / CPU_DIR)
    print("done. Rebuild with your aarch64 toolchain; run with QWEN_TRACE=1 to see the hook working.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="llama.cpp source root")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    run(a.root.resolve(), a.revert, a.check)
