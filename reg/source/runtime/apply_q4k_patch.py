#!/usr/bin/env python3
"""Install the paired Q4_K offload into an existing llama.cpp checkout."""
import argparse
from pathlib import Path
import re
import shutil


INCLUDE = '''#ifdef GGML_USE_ULTRA96_Q4K
#include "gemv_q4k_hal.h"
#endif
'''
HOOK = '''#ifdef GGML_USE_ULTRA96_Q4K
    if (nth == 1 && !params->use_ref &&
        src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        src0->type == GGML_TYPE_Q4_K && vec_dot_type == GGML_TYPE_Q8_K && src1->type == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne00 > 0 && ne00 % 256 == 0 && ne00 / 256 <= 128 &&
        ne01 > 0 && ne01 <= UINT32_MAX && ne11 > 0 && ne11 <= UINT32_MAX &&
        nb00 == 144 && nb01 == (size_t) (ne00 / 256) * nb00 &&
        nb10 == sizeof(float) && nb0 == sizeof(float) && nb1 >= (size_t) ne01 * sizeof(float) &&
        gemv_q4k_run(src0->data, params->wdata, (float *) dst->data, nb1,
                    (uint32_t) (ne00 / 256), (uint32_t) ne01, (uint32_t) ne11)) {
        return;
    }
#endif

'''
CMAKE = '''    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_SYSTEM_ARCH STREQUAL "ARM")
        list(APPEND GGML_CPU_SOURCES ggml-cpu/gemv_q4k_hal.c)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_ULTRA96_Q4K)
    endif()

'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cpu = args.llama / "ggml" / "src" / "ggml-cpu"
    c_path, cmake_path = cpu / "ggml-cpu.c", cpu / "CMakeLists.txt"
    c_text, cmake_text = c_path.read_text(encoding="utf-8"), cmake_path.read_text(encoding="utf-8")
    if "gemv_q4k_run(" not in c_text:
        include_end = '#include "ggml-backend.h"\n'
        function = c_text.index("void ggml_compute_forward_mul_mat(")
        barrier = "    ggml_barrier(params->threadpool);\n\n"
        i = c_text.index(barrier, function) + len(barrier)
        c_text = c_text[:i] + HOOK + c_text[i:]
        assert c_text.count(include_end) == 1
        c_text = c_text.replace(include_end, include_end + INCLUDE, 1)
    if "ggml-cpu/gemv_q4k_hal.c" not in cmake_text:
        sources = re.search(r"\blist\s*\(\s*APPEND\s+GGML_CPU_SOURCES\b", cmake_text)
        if sources is None:
            raise SystemExit("Could not locate the ggml CPU source list")
        i = cmake_text.index("    if (CMAKE_SYSTEM_NAME", sources.end())
        cmake_text = cmake_text[:i] + CMAKE + cmake_text[i:]
    c_path.write_text(c_text, encoding="utf-8")
    cmake_path.write_text(cmake_text, encoding="utf-8")
    for name in ("gemv_q4k_hal.h", "gemv_q4k_hal.c"):
        shutil.copyfile(here / "hal" / name, cpu / name)
    shutil.copyfile(here / "driver" / "gemv_q4k_uapi.h", cpu / "gemv_q4k_uapi.h")


if __name__ == "__main__":
    main()
