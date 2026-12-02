#!/usr/bin/env python3
"""Install the attention offload into a llama.cpp tree (run it after ../runtime/apply_v2.py, or alone).

    python3 apply_attn.py <llama.cpp root>

  1. copies hal/attn_hal.c, attn_hal.h, attn_hook.h and driver/attn_uapi.h into ggml/src/ggml-cpu/
  2. ggml-cpu/CMakeLists.txt: builds attn_hal.c (aarch64 Linux only) with -DGGML_USE_ATTN_FPGA
  3. ggml-cpu.c: includes the hook and calls attn_try() in the GGML_OP_FLASH_ATTN_EXT case
  4. ggml-backend.cpp + llama-kv-cache.cpp: while the KV cache is allocated, the CPU buffer comes from an attention
     window (so the IP can read the cache where the CPU wrote it); if no device exists nothing changes
Safe to run twice.  Run with GGML_ATTN_FPGA=0 for a CPU baseline, GGML_ATTN_FPGA_PROFILE=1 for statistics.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

HOOK_INCLUDE = """// BEGIN ATTN_FPGA
#ifdef GGML_USE_ATTN_FPGA
#include "attn_hook.h"
#endif
// END ATTN_FPGA

"""

DISPATCH_OLD = "                ggml_compute_forward_flash_attn_ext(params, tensor);\n"
DISPATCH_NEW = """#ifdef GGML_USE_ATTN_FPGA
                if (attn_try(params, tensor)) { // BEGIN ATTN_FPGA
                    break;
                }
#endif
                ggml_compute_forward_flash_attn_ext(params, tensor);
"""

CMAKE_BLOCK = """    if ((CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_SYSTEM_ARCH STREQUAL "ARM") OR GGML_ATTN_FORCE)
        list(APPEND GGML_CPU_SOURCES ggml-cpu/attn_hal.c)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_ATTN_FPGA)
    endif()

"""

BACKEND_DEF = """// BEGIN ATTN_FPGA
extern "C" {
__attribute__((visibility("default"))) void * (*ggml_attn_kv_alloc_hook)(size_t size) = NULL;
__attribute__((visibility("default"))) int ggml_attn_kv_hint = 0;
}
// END ATTN_FPGA

"""

BACKEND_USE = """    // BEGIN ATTN_FPGA
    if (ggml_attn_kv_hint && ggml_attn_kv_alloc_hook) {
        void * attn_data = ggml_attn_kv_alloc_hook(size);
        if (attn_data) {
            return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_from_ptr_i, attn_data, size);
        }
    }
    // END ATTN_FPGA
"""

KV_DECL = """// BEGIN ATTN_FPGA
extern "C" { extern int ggml_attn_kv_hint; }
// END ATTN_FPGA
"""

FILES = [("hal/attn_hal.c", "attn_hal.c"), ("hal/attn_hal.h", "attn_hal.h"), ("hal/attn_hook.h", "attn_hook.h"),
         ("driver/attn_uapi.h", "attn_uapi.h")]


def die(msg):
    sys.exit("apply_attn: " + msg)


def patch_cmake(text):
    anchor = "    target_compile_features(${GGML_CPU_NAME} PRIVATE"
    if text.count(anchor) < 1:
        die("anchor target_compile_features(${GGML_CPU_NAME} ...) not found in ggml-cpu/CMakeLists.txt")
    i = text.index(anchor)
    return text[:i] + CMAKE_BLOCK + text[i:]


def patch_cpu_c(text):
    m = re.search(r"^void ggml_compute_forward_mul_mat\(\n", text, re.M)
    if not m:
        die("ggml_compute_forward_mul_mat() not found (needed as the place before the dispatcher)")
    if text.count(DISPATCH_OLD) != 1:
        die("the FLASH_ATTN_EXT call in the compute dispatcher was not found exactly once")
    text = text.replace(DISPATCH_OLD, DISPATCH_NEW)
    m = re.search(r"^void ggml_compute_forward_mul_mat\(\n", text, re.M)
    return text[:m.start()] + HOOK_INCLUDE + text[m.start():]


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
    text = text[:end] + "    ggml_attn_kv_hint = 0;\n" + text[end:]
    text = text[:anchor.start()] + "    ggml_attn_kv_hint = 1;\n" + text[anchor.start():]
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines[:60]) if l.startswith("#include"))
    lines[last + 1:last + 1] = ["", *KV_DECL.rstrip("\n").split("\n")]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llama", type=Path)
    ap.add_argument("--check", action="store_true", help="only verify that every anchor exists")
    a = ap.parse_args()
    root = a.llama.resolve()
    cpu = root / "ggml/src/ggml-cpu"
    targets = [(cpu / "CMakeLists.txt", patch_cmake, "ATTN_FPGA"),
               (cpu / "ggml-cpu.c", patch_cpu_c, "ATTN_FPGA"),
               (root / "ggml/src/ggml-backend.cpp", patch_backend, "ATTN_FPGA"),
               (root / "src/llama-kv-cache.cpp", patch_kv, "ATTN_FPGA")]
    todo = []
    for path, fn, mark in targets:
        if not path.is_file():
            die("missing " + str(path))
        raw = path.read_bytes()
        text = raw.decode("utf-8").replace("\r\n", "\n")
        if mark in text or (path.name == "CMakeLists.txt" and "attn_hal.c" in text):
            print("already patched:", path)
            continue
        todo.append((path, fn(text), b"\r\n" in raw))
    if a.check:
        print("all anchors found; nothing written")
        return
    for path, new, crlf in todo:
        bak = path.with_name(path.name + ".pre_attn")
        if not bak.exists():
            shutil.copyfile(path, bak)
        with open(str(path), "w", encoding="utf-8", newline="\r\n" if crlf else "\n") as f:
            f.write(new)
        print("patched", path)
    for src, name in FILES:
        shutil.copyfile(HERE / src, cpu / name)
    print("copied", ", ".join(n for _, n in FILES), "->", cpu)


if __name__ == "__main__":
    main()
