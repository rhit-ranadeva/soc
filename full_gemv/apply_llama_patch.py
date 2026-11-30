#!/usr/bin/env python3
"""Install the whole-GEMV FPGA offload into a llama.cpp tree.

    python3 apply_llama_patch.py <llama.cpp root>            # patch
    python3 apply_llama_patch.py <llama.cpp root> --revert   # restore the original ggml-cpu.c
    python3 apply_llama_patch.py <path/to/ggml-cpu.c>        # also accepted

It
  1. copies gemv_fpga_hal.h and gemv_abi.h next to ggml-cpu.c,
  2. adds   #include "gemv_fpga_hal.h"   to ggml-cpu.c (aarch64 Linux only),
  3. inserts the hook at the top of ggml_compute_forward_mul_mat(), AFTER the
     Hadamard hint block and BEFORE the tiled / iqp / llamafile / one_chunk
     paths (it searches for these anchors, so it works across llama.cpp versions
     where a context diff would not).

Safe to run twice (it detects its own marker).  The original file is kept as
ggml-cpu.c.pre_gemv.  Nothing else in the tree is touched.
"""
import os
import re
import shutil
import sys

MARK = "GGML_FPGA_GEMV"
HERE = os.path.dirname(os.path.abspath(__file__))

INCLUDE_BLOCK = """
// Whole-GEMV Q8_0 offload to the bus-mastering FPGA accelerator (aarch64 Linux only).
// Build with -DGGML_FPGA_DISABLE to compile it out.
#if !defined(GGML_FPGA_DISABLE) && defined(__linux__) && defined(__aarch64__)
#define GGML_FPGA_GEMV 1
#include "gemv_fpga_hal.h"
#endif
"""

HOOK = """#ifdef GGML_FPGA_GEMV
    // ---- FPGA: the ENTIRE GEMV (all ne01 rows) in one HAL call (may stream multiple hardware tiles) -------------------
    // Decode (ne11 == 1) with Q8_0 weights and an F32 activation vector.  The condition only
    // depends on the tensors, so every thread takes the same branch; thread 0 does the work.
    // This sits before the tiled / llamafile / one_chunk paths on purpose.
    if (src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        @USE_REF@
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % 32 == 0 && src0->nb[1] == (size_t)(src0->ne[0] / 32) * 34 &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src1->ne[1] <= gemv_fpga_maxcols() && gemv_fpga_enabled()) {

        if (params->ith == 0) {
            const int64_t g_ne00 = src0->ne[0];
            const int64_t g_ne01 = src0->ne[1];
            const int64_t g_ne11 = src1->ne[1];
            const size_t  g_row  = ggml_row_size(GGML_TYPE_Q8_0, g_ne00);
            ggml_from_float_t const g_from_float = type_traits_cpu[GGML_TYPE_Q8_0].from_float;

            // quantize every activation column (F32 -> Q8_0) into the work buffer, as the
            // regular path below would
            for (int64_t c = 0; c < g_ne11; ++c) {
                g_from_float((const float *)((const char *) src1->data + c*src1->nb[1]),
                             (char *) params->wdata + c*g_row, g_ne00);
            }
            for (int64_t c = 0; c < g_ne11; ++c) {
                if (gemv_fpga_run(src0->data, src0->nb[1], g_ne00, g_ne01,
                                  (const char *) params->wdata + c*g_row,
                                  (float *)((char *) dst->data + c*dst->nb[1])) != 0) {
                    // accelerator declined (unsupported request or device error): compute this column on the CPU
                    ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, 1, 0, g_ne01, c, c + 1);
                }
            }
        }
        return;
    }
#endif

"""


def die(msg):
    sys.exit("apply_llama_patch: " + msg)


def locate(arg):
    if os.path.isfile(arg):
        return arg
    p = os.path.join(arg, "ggml", "src", "ggml-cpu", "ggml-cpu.c")
    if os.path.isfile(p):
        return p
    die("cannot find ggml/src/ggml-cpu/ggml-cpu.c under '%s'" % arg)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    revert = "--revert" in sys.argv
    if len(args) != 1:
        die(__doc__)
    path = locate(args[0])
    backup = path + ".pre_gemv"

    if revert:
        if not os.path.exists(backup):
            die("no backup %s, nothing to revert" % backup)
        shutil.copyfile(backup, path)
        print("restored", path, "from", backup)
        return

    raw = open(path, "rb").read()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if MARK in text:
        print("already patched:", path)
    else:
        # ---- 1. include ---------------------------------------------------------------
        lines = text.split("\n")
        # last quoted include at preprocessor nesting depth 0 (an include inside an
        # #ifdef such as GGML_USE_LLAMAFILE would silently disable the hook)
        last_inc = -1
        depth = 0
        for i, l in enumerate(lines[:80]):
            s = l.strip()
            if re.match(r"#\s*(if|ifdef|ifndef)\b", s):
                depth += 1
            elif re.match(r"#\s*endif\b", s):
                depth -= 1
            elif depth == 0 and l.startswith('#include "'):
                last_inc = i
        if last_inc < 0:
            die("no quoted #include found near the top of ggml-cpu.c")
        lines[last_inc + 1:last_inc + 1] = INCLUDE_BLOCK.rstrip("\n").split("\n")
        text = "\n".join(lines)

        # ---- 2. hook ------------------------------------------------------------------
        m = re.search(r"^void ggml_compute_forward_mul_mat\(", text, re.M)
        if not m:
            die("ggml_compute_forward_mul_mat() not found")
        start = m.start()
        end = text.find("\n}\n", start)
        body = text[start:end]
        if "ggml_compute_forward_mul_mat_one_chunk(" not in text[:start]:
            die("ggml_compute_forward_mul_mat_one_chunk() is not defined before mul_mat() in this version")

        # anchor A: the tiled call (insert before its comment/if); anchor B: the locals macro
        ins = None
        t = re.search(r"^[ \t]*if \(ggml_compute_forward_mul_mat_tiled\(", body, re.M)
        if t:
            ins = t.start()
            # include directly preceding comment lines
            while True:
                prev = body.rfind("\n", 0, max(ins - 1, 0))
                line = body[prev + 1:ins]
                if line.strip().startswith("//"):
                    ins = prev + 1
                else:
                    break
        else:
            t = re.search(r"^[ \t]*GGML_TENSOR_BINARY_OP_LOCALS", body, re.M)
            if t:
                ins = t.start()
        if ins is None:
            die("no insertion anchor (tiled call / GGML_TENSOR_BINARY_OP_LOCALS) in mul_mat()")
        # the hook needs src0/src1 and the hint block must come first
        if "src1 = dst->src[1]" not in body[:ins]:
            die("src0/src1 are not declared before the insertion point")

        use_ref = "!params->use_ref &&" if "use_ref" in text else ""
        hook = HOOK.replace("@USE_REF@", use_ref)
        text = text[:start] + body[:ins] + hook + body[ins:] + text[end:]

        if not os.path.exists(backup):
            shutil.copyfile(path, backup)
        out = text.replace("\n", "\r\n") if crlf else text
        with open(path, "wb") as f:
            f.write(out.encode("utf-8"))
        print("patched", path, "(backup: %s)" % backup)

    # ---- 3. headers -------------------------------------------------------------------
    d = os.path.dirname(path)
    for h in ("gemv_fpga_hal.h", "gemv_abi.h"):
        src = os.path.join(HERE, h)
        if not os.path.isfile(src):
            die("missing %s next to this script" % src)
        shutil.copyfile(src, os.path.join(d, h))
        print("copied", h, "->", d)
    print("done. Rebuild llama.cpp with the Ultra96 toolchain file (see BRINGUP.md).")


if __name__ == "__main__":
    main()
