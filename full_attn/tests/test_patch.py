#!/usr/bin/env python3
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "apply_attn_patch.py"
SOURCE = b"""static void ggml_compute_forward_flash_attn_ext_f16_one_chunk();
static void ggml_compute_forward_flash_attn_ext_f16(
 const ggml_compute_params * params, ggml_tensor * dst) {
 bool use_split_kv_path = !params->use_ref && !dst->src[5];
 if (use_split_kv_path) ggml_barrier(params->threadpool);
}
"""


def patch(path, *args, ok=True):
    p = subprocess.run([sys.executable, str(SCRIPT), str(path), *args], capture_output=True)
    assert (p.returncode == 0) == ok, p.stderr


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    dst = root / "ggml/src/ggml-cpu/ops.cpp"
    dst.parent.mkdir(parents=True)
    for newline in (b"\n", b"\r\n"):
        original = SOURCE.replace(b"\n", newline)
        dst.write_bytes(original)
        patch(root)
        installed = dst.read_bytes()
        assert b'attn_fpga::try_decode' in installed
        patch(dst)
        assert installed == dst.read_bytes()
        extra = b"// unrelated edit" + newline
        dst.write_bytes(extra + installed)
        patch(root, "--revert")
        assert dst.read_bytes() == extra + original
        assert not (dst.parent / "attn_fpga").exists()
    dst.write_bytes(b"void other() {}")
    patch(root, ok=False)
    assert dst.read_bytes() == b"void other() {}"
print("PASS  patch, repeat, preserve unrelated edits, revert, reject incompatible source")
