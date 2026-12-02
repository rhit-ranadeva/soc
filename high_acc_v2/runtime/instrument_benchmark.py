"""Record per-item telemetry without changing the course prompts or scoring."""

import sys
from pathlib import Path


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"Unrecognized benchmark source: {path}, {old!r}")
    path.write_text(text.replace(old, new))


def main(benchmark_dir):
    benchmark = benchmark_dir / "benchmark.py"
    replace_once(
        benchmark,
        "def run_suite(",
        """from dataclasses import asdict
import shutil


def server_cpu_seconds(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def run_suite(""",
    )
    replace_once(benchmark, "verbose: bool = False) -> list[ItemResult]:",
                 "verbose: bool = False, *, pid, samples) -> list[ItemResult]:")
    replace_once(benchmark, "            try:\n                r = task.run",
                 "            begin = len(backend.tel.stats)\n"
                 "            cpu_start = server_cpu_seconds(pid)\n"
                 "            try:\n                r = task.run")
    replace_once(benchmark, "            results.append(r)", """            samples.append({
                "task": task.name, "id": item_id, "error": r.error,
                "wall_s": r.wall_s, "server_cpu_s": server_cpu_seconds(pid) - cpu_start,
                "requests": [asdict(s) for s in backend.tel.stats[begin:]],
            })
            results.append(r)""")
    replace_once(benchmark, "    try:\n        with ManagedServer",
                 "    samples = []\n    try:\n        with ManagedServer")
    replace_once(benchmark, "show_output=args.verbose):", "show_output=args.verbose) as server:")
    replace_once(benchmark, "results = run_suite(backend, plan, args.item_timeout, args.verbose)",
                 "results = run_suite(backend, plan, args.item_timeout, args.verbose,\n"
                 "                                pid=server.proc.pid, samples=samples)")
    replace_once(benchmark, '        print(f"wrote {out}", file=sys.stderr)',
                 '        out.with_suffix(".requests.json").write_text(json.dumps(samples, indent=2))\n'
                 '        if server.log_path and server.log_path.exists():\n'
                 '            shutil.copyfile(server.log_path, out.with_suffix(".server.log"))\n'
                 '        print(f"wrote {out}", file=sys.stderr)')
    server = benchmark_dir / "bench" / "server.py"
    replace_once(server, "if self.log_path and exc_type is None:",
                 'if self.log_path and exc_type is None and os.environ.get("KEEP_SERVER_LOG") != "1":')


if __name__ == "__main__":
    main(Path(sys.argv[1]))
