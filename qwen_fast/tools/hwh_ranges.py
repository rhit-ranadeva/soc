#!/usr/bin/env python3
"""List the address ranges the .hwh gives each AXI master of the qwen accelerator,
and say whether the mailbox master (m_axi_gmem4) can reach OCM.  Read-only.

    python3 hwh_ranges.py Ultra96_Design_wrapper.hwh
"""
import sys
import xml.etree.ElementTree as ET


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    tree = ET.parse(sys.argv[1])
    found = False
    ocm_ok = False
    for m in tree.iter("MODULE"):
        if "qwen" not in m.get("INSTANCE", "").lower():
            continue
        found = True
        print("MODULE", m.get("INSTANCE"))
        for r in m.iter("MEMRANGE"):
            base = (r.get("BASEVALUE") or "0x0")
            high = (r.get("HIGHVALUE") or "0x0")
            master = r.get("MASTERBUSINTERFACE")
            print("  %-12s -> %s %-16s %s - %s" % (master, r.get("INSTANCE"), r.get("SLAVEBUSINTERFACE"), base, high))
            if master == "m_axi_gmem4" and int(base, 16) <= 0xFFFC0000 and int(high, 16) >= 0xFFFFFFFF:
                ocm_ok = True
    if not found:
        print("no qwen module found in", sys.argv[1])
        return 1
    print()
    print("m_axi_gmem4 (mailbox) can reach OCM:", "YES" if ocm_ok else "NO -> use use_ocm=0 (the default)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
