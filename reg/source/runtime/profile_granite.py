#!/usr/bin/env python3
"""Run the same short completion on CPU and FPGA without reprogramming the board."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

CPU_ROOT = Path("/sys/devices/system/cpu")
FREQ_ROOT = CPU_ROOT / "cpu0/cpufreq"


def check_cpu():
    online = (CPU_ROOT / "online").read_text().strip()
    freq = int((FREQ_ROOT / "scaling_cur_freq").read_text())
    governor = (FREQ_ROOT / "scaling_governor").read_text().strip()
    target = (FREQ_ROOT / "scaling_setspeed").read_text().strip()
    if online != "0" or governor != "userspace" or target not in ("299999", "300000") or freq not in (299999, 300000):
        raise RuntimeError(f"Expected CPU 0 only with userspace clock at 300 MHz. Got {online}, {governor}, {target}, {freq}.")
    return {"online": online, "khz": freq, "governor": governor, "target": target}


def request(base, path, timeout, payload=None):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    with urlopen(Request(base + path, data=payload, headers=headers), timeout=timeout) as response:
        return json.load(response)


def run(args, mode, out):
    before = check_cpu()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, GGML_ULTRA96_Q4K="1" if mode == "fpga" else "0", GGML_ULTRA96_Q4K_PROFILE="1", GEMV_Q2K_DISABLE="1")
    if mode == "fpga" and not os.access("/dev/gemv_q4k", os.R_OK | os.W_OK):
        raise RuntimeError("Current user cannot open /dev/gemv_q4k for read and write.")
    cmd = ["taskset", "-c", "0", str(args.server.resolve()), "-m", str(args.model.resolve()),
           "-t", "1", "-tb", "1", "-c", "256", "-np", "1", "-ub", str(args.ubatch),
           "--no-warmup", "--host", "127.0.0.1", "--port", str(port)]
    if args.no_mmap:
        cmd.append("--no-mmap")
    if args.flash_attn:
        cmd.extend(("--flash-attn", args.flash_attn))
    with (out / f"{mode}.log").open("w") as logfile:
        proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}; see {out / (mode + '.log')}")
                try:
                    request(base, "/health", 2)
                    break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise TimeoutError(f"{mode} server did not become ready")
            payload = json.dumps({"prompt": args.prompt, "n_predict": args.n_predict,
                                  "temperature": 0, "ignore_eos": True, "cache_prompt": False}).encode()
            results = []
            for index in range(args.repeat):
                result = request(base, "/completion", args.timeout, payload)
                after = check_cpu()
                memory = {}
                for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    key, _, value = line.partition(":")
                    if key in ("VmRSS", "VmHWM", "VmSwap", "Cpus_allowed_list"):
                        memory[key] = value.strip()
                memory["MemAvailable"] = next(
                    line.partition(":")[2].strip()
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
                results.append({"result": result, "cpu": after, "memory": memory})
                timing = result["timings"]
                print(f"{mode} request {index + 1}: prompt {timing['prompt_per_second']:.3f} tok/s, "
                      f"generation {timing['predicted_per_second']:.3f} tok/s, "
                      f"peak RSS {memory.get('VmHWM', '?')}", flush=True)
            (out / f"{mode}.json").write_text(json.dumps({
                "before": before, "after": after, "command": cmd, "result": result, "requests": results
            }, indent=2))
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("cpu", "fpga", "both"), default="both")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--n-predict", type=int, default=8)
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1, metavar="1-5")
    parser.add_argument("--flash-attn", choices=("on", "off", "auto"))
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--no-mmap", action="store_true",
                        help="Load weights into anonymous memory for a page-pinning comparison.")
    args = parser.parse_args()
    check_cpu()
    args.out.mkdir(parents=True)
    for mode in ("cpu", "fpga") if args.mode == "both" else (args.mode,):
        run(args, mode, args.out)


if __name__ == "__main__":
    main()
