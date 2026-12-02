#!/usr/bin/env python3
import argparse
from pathlib import Path
from pynq import Clocks, Overlay


def main():
    parser = argparse.ArgumentParser(description="Load the paired Q4_K overlay.")
    parser.add_argument("bit", type=Path)
    parser.add_argument("--clock", type=float, required=True)
    parser.add_argument("--layout", choices=("contiguous", "sg"), required=True)
    args = parser.parse_args()
    bit = args.bit.resolve()
    if not bit.with_suffix(".hwh").is_file():
        raise SystemExit("Missing matching HWH")
    overlay = Overlay(str(bit), download=False)
    ip = overlay.ip_dict.get("hls_ip_0", {})
    top = "gemv_q4k_pair" if args.layout == "contiguous" else "gemv_q4k_sg_pair"
    if f":{top}:" not in ip.get("type", "") or ip.get("phys_addr") != 0xa0000000:
        raise SystemExit("Unexpected Q4_K IP or AXI-Lite address in HWH")
    overlay.download()
    clock = Clocks.fclk0_mhz
    if abs(clock - args.clock) > 0.25:
        raise SystemExit(f"Expected {args.clock:.3f} MHz, actual PL0 {clock:.3f} MHz")
    print(f"PL0 {clock:.4f} MHz", flush=True)


if __name__ == "__main__":
    main()
