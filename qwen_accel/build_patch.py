#!/usr/bin/env python3
"""Regenerate apply_llama_patch.py from apply_llama_patch.tmpl.py and the headers next to it.

    python3 build_patch.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADERS = ["qwen_layout.h", "qwen_abi.h", "qwen_pack.h", "qwen_hal.h", "ggml_qwen_fpga.h"]


def main():
    parts = []
    for name in HEADERS:
        text = (HERE / name).read_text(encoding="utf-8")
        if "'''" in text:
            raise SystemExit(name + " contains ''' which cannot be embedded")
        if not text.endswith("\n"):
            text += "\n"
        parts.append("    %r: r'''%s''',\n" % (name, text))
    tmpl = (HERE / "apply_llama_patch.tmpl.py").read_text(encoding="utf-8")
    out = tmpl.replace("@@EMBED@@\n", "".join(parts))
    with open(str(HERE / "apply_llama_patch.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print("wrote apply_llama_patch.py (%d bytes)" % len(out))


if __name__ == "__main__":
    main()
