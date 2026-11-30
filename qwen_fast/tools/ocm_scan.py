#!/usr/bin/env python3
"""Read-only scan of OCM (or any physical range) through /dev/mem.  Run as root on the board.

    python3 ocm_scan.py                       # whole 256 KiB OCM, per-page summary
    python3 ocm_scan.py --check-mailbox       # are the 5 mailbox pages (0xFFFE0000) all 0xdeadbeef fill?
    python3 ocm_scan.py --base 0xFFFE0000 --pages 5

It maps the range read-only and never writes.  Exit status 0 means every scanned
page consists only of the fill pattern (a free-looking range), 1 otherwise.
"""
import argparse
import mmap
import os
import struct
import sys

PAGE = 4096


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0xFFFC0000)
    ap.add_argument("--pages", type=int, default=64)
    ap.add_argument("--pattern", type=lambda s: int(s, 0), default=0xDEADBEEF)
    ap.add_argument("--check-mailbox", action="store_true", help="scan 5 pages at 0xFFFE0000")
    a = ap.parse_args()
    if a.check_mailbox:
        a.base, a.pages = 0xFFFE0000, 5
    size = a.pages * PAGE
    fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ, offset=a.base)
    all_fill = True
    for page in range(a.pages):
        words = struct.unpack("<1024I", m[page * PAGE:(page + 1) * PAGE])
        n = sum(1 for w in words if w == a.pattern)
        other = [(i * 4, w) for i, w in enumerate(words) if w != a.pattern][:3]
        tag = "ALL FILL" if n == 1024 else ""
        all_fill = all_fill and n == 1024
        print("0x%08x  pattern: %4d/1024 %-8s %s" % (a.base + page * PAGE, n, tag,
              " ".join("+0x%03x=0x%08x" % o for o in other) if 0 < n < 1024 else ""))
    print("RESULT:", "all scanned pages are untouched fill" if all_fill else "some pages hold other data")
    return 0 if all_fill else 1


if __name__ == "__main__":
    sys.exit(main())
