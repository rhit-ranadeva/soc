#!/usr/bin/env python3
"""Inventory of a GGUF file for the lfm_gemv accelerator (no dependencies, reads only the header).

    python3 tools/inspect_gguf.py LFM2.5-350M.i1-Q3_K_S.gguf [--bw 3.3] [--cpu-ms 12]

Prints, per tensor type, how many tensors / bytes there are, which matrix products the accelerator can take
(Q3_K or Q6_K, K multiple of 256 and <= 4608, rows <= 65536), the arena size the repacked weights need, and
a first estimate of tokens/s from the streaming bandwidth (--bw GB/s) and the CPU time per token (--cpu-ms).
Run it on the model BEFORE building anything: if the file holds other quantization types in large tensors
(Q4_K, Q5_K, ...), those stay on the CPU and the plan changes.
"""
import argparse
import struct
import sys

# ggml type id -> (name, elements per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            sys.exit("truncated GGUF header")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALARS:
            fmt = "<" + SCALARS[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)]
        sys.exit("unknown GGUF value type %d" % t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--bw", type=float, default=3.3, help="streaming bandwidth in GB/s (default 3.3, measured on the board)")
    ap.add_argument("--cpu-ms", type=float, default=12.0, help="CPU time per token in ms (default 12)")
    a = ap.parse_args()

    with open(a.gguf, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            sys.exit("not a GGUF file")
        version = r.u32()
        ntensors, nkv = r.u64(), r.u64()
        meta = {}
        for _ in range(nkv):
            k = r.string()
            t = r.u32()
            v = r.value(t)
            if not isinstance(v, list):
                meta[k] = v
        tensors = []
        for _ in range(ntensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32()
            off = r.u64()
            tensors.append((name, dims, tt, off))

    arch = meta.get("general.architecture", "?")
    print("GGUF v%d, architecture %s, %d tensors, name %s" % (version, arch, ntensors, meta.get("general.name", "?")))
    for k in sorted(meta):                      # every architecture key: heads, kv heads, rope, attention scale ...
        if k.startswith(arch + ".") or k.startswith("general.file_type"):
            print("  %s = %s" % (k, meta[k]))

    by_type = {}
    rows = []
    has_output = any(n == "output.weight" for n, _, _, _ in tensors)
    total = 0
    for name, dims, tt, off in tensors:
        tn, be, bb = TYPES.get(tt, ("type%d" % tt, 1, 0))
        n = 1
        for d in dims:
            n *= d
        nbytes = n // be * bb
        total += nbytes
        d = by_type.setdefault(tn, [0, 0, 0])
        d[0] += 1
        d[1] += n
        d[2] += nbytes
        rows.append((name, dims, tn, nbytes))
    print("\nfile weights: %.1f MB" % (total / 1e6))
    print("  %-8s %6s %14s %12s" % ("type", "count", "elements", "MB"))
    for tn, (c, n, b) in sorted(by_type.items(), key=lambda x: -x[1][2]):
        print("  %-8s %6d %14d %12.1f" % (tn, c, n, b / 1e6))

    # accelerator plan: 2D weights of type Q3_K / Q6_K with a supported shape.  The tied embedding table is the
    # lm_head matrix when there is no output.weight (read by GET_ROWS on the CPU too, but only streamed once).
    fpga = 0.0
    fpga_native = 0.0
    cpu_mat = 0.0
    cpu_list = []
    for name, dims, tn, nbytes in rows:
        if len(dims) != 2 or not name.endswith(".weight"):
            continue
        if name == "token_embd.weight" and has_output:
            continue                       # only GET_ROWS (CPU) uses it
        if tn in ("Q3_K", "Q6_K") and dims[0] % 256 == 0 and dims[0] <= 4608 and dims[1] <= 65536:
            native = nbytes
            if tn == "Q3_K":
                nblk = dims[0] // 256 * dims[1]
                fpga += ((nblk + 7) // 8 + nblk * 7) * 16          # 114 B / block repacked
            else:
                nblk = dims[0] // 256 * dims[1]
                fpga += ((nblk + 7) // 8 + nblk * 13) * 16         # 210 B / block repacked
            fpga_native += native
        elif tn not in ("F32", "F16", "BF16") or max(dims) > 4096:
            cpu_mat += nbytes
            cpu_list.append((name, dims, tn, nbytes))
    print("\nmatrix products on the accelerator: %.1f MB streamed per token (native %.1f MB, repacked arena %.1f MiB)"
          % (fpga / 1e6, fpga_native / 1e6, fpga / 1048576))
    if cpu_list:
        print("matrices that stay on the CPU (%.1f MB):" % (cpu_mat / 1e6))
        for name, dims, tn, nbytes in cpu_list[:12]:
            print("    %-36s %-6s %s  %.1f MB" % (name, tn, dims, nbytes / 1e6))
        if len(cpu_list) > 12:
            print("    ... %d more" % (len(cpu_list) - 12))
    else:
        print("every large matrix of the model can run on the accelerator")
    t_hw = fpga / 1e9 / a.bw * 1e3
    print("\nestimate at %.2f GB/s streaming and %.0f ms CPU per token: %.1f ms + %.1f ms  ->  %.1f tokens/s"
          % (a.bw, a.cpu_ms, t_hw, a.cpu_ms, 1000.0 / (t_hw + a.cpu_ms)))
    print("(CPU ms: attention over the KV cache, convolutions, norms, activation functions, quantization of the "
          "activations and job set-up; measure it with LFM_STATS=1)")


if __name__ == "__main__":
    main()
