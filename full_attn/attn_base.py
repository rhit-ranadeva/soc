#!/usr/bin/env python3
"""Read the attention base from a .bit/.hwh pair. --load programs the combined overlay first."""
import argparse
import os
import sys
from pathlib import Path
from pynq import Overlay

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bit", type=Path)
parser.add_argument("--load", action="store_true")
args = parser.parse_args()
bit = args.bit.resolve()
dtbo = bit.with_suffix(".dtbo")
for path in [bit, bit.with_suffix(".hwh")] + ([dtbo] if args.load else []):
    if not path.is_file():
        sys.exit(f"Missing {path}")

if args.load:
    if os.geteuid():
        sys.exit("Run --load as root in your PYNQ Python environment.")
    for module in ("gemv_drv", "attn_drv"):
        if Path("/sys/module", module).exists():
            sys.exit(f"Stop clients and unload {module} before programming the combined design.")
    live = Path("/sys/firmware/devicetree/base")
    if not (live / "fabric@A0000000").is_dir() or not (live / "axi").is_dir():
        sys.exit("The existing GEMV DTBO expects /fabric@A0000000 and /axi.")
    symbol = live / "__symbols__" / "gic"
    if not symbol.is_file() or symbol.read_bytes().rstrip(b"\0") != b"/axi/interrupt-controller@f9010000":
        sys.exit("The live GIC symbol differs from the supplied GEMV overlay loader's expectation.")

ol = Overlay(str(bit), download=False, **({"dtbo": str(dtbo)} if args.load else {}))
matches = [ip for ip in ol.ip_dict.values()
           if ip.get("type", "").split(":")[2:3] == ["attn_decode"]]
if len(matches) != 1:
    sys.exit(f"Expected one attn_decode IP in {bit.with_suffix('.hwh')}, found {len(matches)}.")
ip = matches[0]
addr = int(ip["phys_addr"])
if not addr or addr % 4096 or int(ip["addr_range"]) < 4096:
    sys.exit("Attention needs its own aligned AXI-Lite page.")
if args.load:
    from pynq.devicetree import DeviceTreeSegment
    segment = DeviceTreeSegment(str(dtbo))
    if Path(segment.sysfs_dir).is_dir():
        segment.remove()
    ol.download()
    if not ol.is_loaded() or not segment.is_dtbo_applied():
        sys.exit("PYNQ could not confirm the bitstream and the existing DTBO were loaded.")

print(hex(addr))
