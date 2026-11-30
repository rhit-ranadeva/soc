#!/usr/bin/env python3
"""Install or remove the decode attention hook in a matching llama.cpp CPU backend."""
import argparse
import os
from pathlib import Path
import re
import stat
import tempfile

HERE = Path(__file__).resolve().parent
HEADERS = ("attn_ggml.hpp", "attn_fpga_hal.h", "attn_abi.h", "attn_layout.h")
MARK = "QWEN_ATTN_FPGA_V1"
INCLUDE = """// BEGIN QWEN_ATTN_FPGA_V1 INCLUDE
#if defined(__linux__) && defined(__aarch64__) && !defined(GGML_FPGA_ATTN_DISABLE)
#include "attn_fpga/attn_ggml.hpp"
#endif
// END QWEN_ATTN_FPGA_V1 INCLUDE
"""
HOOK = """
    // BEGIN QWEN_ATTN_FPGA_V1 HOOK
#if defined(__linux__) && defined(__aarch64__) && !defined(GGML_FPGA_ATTN_DISABLE)
    if (attn_fpga::try_decode(params, dst)) return;
#endif
    // END QWEN_ATTN_FPGA_V1 HOOK
"""
ENTRY = re.compile(r"^static\s+void\s+ggml_compute_forward_flash_attn_ext_f16\s*\("
                   r"\s*const\s+ggml_compute_params\s*\*\s*params\s*,\s*ggml_tensor\s*\*\s*dst\s*\)\s*\{", re.M)


def replace_file(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), mode)
        except BaseException:
            tmp.unlink()
            raise
    try:
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def run(path, revert):
    if path.is_dir():
        path = path / "ggml/src/ggml-cpu/ops.cpp"
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    src = raw.decode().replace("\r\n", "\n")
    headers = path.parent / "attn_fpga"
    patched = MARK in src
    if patched and (src.count(MARK) != 4 or src.count(INCLUDE) != 1 or src.count(HOOK) != 1):
        raise ValueError("Modified or incomplete attention markers; inspect ops.cpp before reinstalling.")
    if revert:
        if patched:
            src = src.replace(HOOK, "", 1).replace(INCLUDE, "", 1)
            replace_file(path, (src.replace("\n", "\r\n") if crlf else src).encode())
        for name in HEADERS:
            h = headers / name
            if h.is_file() and h.read_bytes() == (HERE / name).read_bytes():
                h.unlink()
            elif h.exists():
                print("Preserved locally edited", h)
        if headers.is_dir() and not any(headers.iterdir()):
            headers.rmdir()
        print("Attention hook removed:", path)
        return
    if not patched:
        matches = list(ENTRY.finditer(src))
        if len(matches) != 1:
            raise ValueError("Expected one ggml_compute_forward_flash_attn_ext_f16 definition in ops.cpp.")
        entry = matches[0]
        if "ggml_compute_forward_flash_attn_ext_f16_one_chunk(" not in src[:entry.start()]:
            raise ValueError("The expected scalar attention reference is missing before the dispatcher.")
        end = src.find("\n}", entry.end())
        body = src[entry.end():end]
        for anchor in ("params->use_ref", "dst->src[5]", "use_split_kv_path", "ggml_barrier("):
            if end < 0 or anchor not in body:
                raise ValueError("CPU implementation differs from supplied excerpt; missing " + anchor)
        src = src[:entry.start()] + INCLUDE + src[entry.start():entry.end()] + HOOK + src[entry.end():]
    files = [(headers / name, (HERE / name).read_bytes()) for name in HEADERS]
    for h, data in files:
        if h.exists() and h.read_bytes() != data:
            raise ValueError(f"Local header differs: {h}. Save or reconcile it before installing.")
    headers.mkdir(exist_ok=True)
    for h, data in files:
        replace_file(h, data)
    replace_file(path, (src.replace("\n", "\r\n") if crlf else src).encode())
    print("Attention hook installed:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree_or_ops", type=Path)
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    try:
        run(args.tree_or_ops, args.revert)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"apply_attn_patch: {exc}\n")
