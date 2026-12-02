#!/usr/bin/env python3
"""Exercise mmap pinning, page splits, row subranges and both activation lanes."""
import ctypes
import fcntl
import json
import mmap
import os
import struct
import tempfile
from statistics import median
from time import monotonic_ns

REGISTER = 0xC0184C01
SUBMIT = 0x40304C02
STATS = 0x80384C03


def main():
    blocks, rows, offset = 12, 4099, 4080
    packed = bytearray(144 * blocks * rows)
    for row in range(rows):
        for col in range(blocks):
            x = (5 * row + col) % 16
            i = 144 * (row * blocks + col)
            scales_and_mins = b"\x01" * 8 + b"\x11" * 4
            packed[i:i + 144] = struct.pack("<ee", 1, 0.5) + scales_and_mins + bytes([17 * x]) * 128

    activation = ctypes.create_string_buffer(b"".join(
        struct.pack("<f256b16h", 0.25, *([q] * 256), *([16 * q] * 16))
        for q in (1, -2) for _ in range(blocks)
    ))
    start, count = 3, 4095
    left, right = (ctypes.c_float * count)(), (ctypes.c_float * count)()
    measurements = {}
    with tempfile.TemporaryFile() as f, open("/dev/gemv_q4k", "rb+", buffering=0) as dev:
        f.write(bytes(offset))
        f.write(packed)
        f.flush()
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as buf:
            address = ctypes.addressof(ctypes.c_char.from_buffer(buf, offset))
            args = bytearray(struct.pack("<QQII", address, len(packed), 0, 0))
            fcntl.ioctl(dev, REGISTER, args)
            _, _, handle, _ = struct.unpack("<QQII", args)
            for vectors in (1, 2):
                request = struct.pack("<QQQIIIIII", ctypes.addressof(activation),
                                      ctypes.addressof(left), ctypes.addressof(right),
                                      handle, start, blocks, count, vectors, 0)
                durations = []
                for _ in range(7):
                    t = monotonic_ns()
                    fcntl.ioctl(dev, SUBMIT, request)
                    durations.append(monotonic_ns() - t)
                for i in range(count):
                    total = sum((5 * (i + start) + col) % 16 for col in range(blocks))
                    expected = 64 * (total - 0.5 * blocks)
                    if left[i] != expected or (vectors == 2 and right[i] != -2 * expected):
                        raise RuntimeError(f"Incorrect row {i}, vectors={vectors}: {left[i]}, {right[i]}")
                measurements[vectors] = {"submit_ns": durations, "median_ns": median(durations)}
            stats = bytearray(56)
            fcntl.ioctl(dev, STATS, stats)
            names = ("one_vector_jobs", "two_vector_jobs", "weight_bytes", "busy_ns",
                     "dispatch_ns", "pinned_pages", "staged_bytes")
            measurements["driver"] = dict(zip(names, struct.unpack("<7Q", stats)))
    measurements["bytes_per_pass"] = count * blocks * 144
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
