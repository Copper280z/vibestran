"""Shared by the PCG benchmark scripts: commands for pcg_benchmark and vibestran,
measurement, and reading what a run printed.

Measured runs are Linux only: GNU time records wall time and peak RSS, timeout
bounds the run and taskset pins it to CPUS with THREADS OpenMP threads.
"""
import csv
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

CPUS = "0-7"
THREADS = 8
BUDGET_VARIABLE = "VIBESTRAN_PCG_DEVICE_MEMORY_MIB"
USAGE_FORMAT = '{"wall_seconds":%e,"peak_rss_kib":%M}'


def system_files(matrices, case):
    """pcg_benchmark's --matrix/--rhs/--reference arguments for a captured case."""
    return ["--matrix", str((Path(matrices) / f"{case}_K.mtx").resolve()),
            "--rhs", str((Path(matrices) / f"{case}_F.mtx").resolve()),
            "--reference", str((Path(matrices) / f"{case}_u.mtx").resolve())]


def replay_command(binary, matrices, case, backend, *extra):
    """pcg_benchmark replaying a captured case on one backend."""
    return [str(Path(binary).resolve()), "--backend", backend, *system_files(matrices, case),
            *map(str, extra)]


def spill_modes(backend, baseline):
    """resident, plus spill where the binary has a partitioned implementation: Vulkan,
    and CUDA except in the baseline binary, which allocated a complete device system."""
    modes = ["resident"]
    if backend == "vulkan" or (not baseline and backend.startswith("cuda")):
        modes.append("spill")
    return modes


def solver_env(budget_mib=None):
    """The environment with THREADS OpenMP threads and the device budget set only if given."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS)
    env.pop(BUDGET_VARIABLE, None)
    if budget_mib:
        env[BUDGET_VARIABLE] = str(budget_mib)
    return env


def measured(command, resource, timeout):
    """command under GNU time (usage JSON to resource), timeout and taskset."""
    return ["/usr/bin/time", "-f", USAGE_FORMAT, "-o", str(Path(resource).resolve()),
            "timeout", f"{timeout}s", "taskset", "-c", CPUS, *command]


def run_logged(command, stdout, stderr=None, env=None):
    """Run to completion with stdout (and stderr, or stdout when None) in files; the exit status."""
    with open(stdout, "w") as out:
        if stderr is None:
            return subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
        with open(stderr, "w") as err:
            return subprocess.run(command, env=env, stdout=out, stderr=err).returncode


def read_usage(resource):
    """GNU time's wall_seconds and peak_rss_kib, from the JSON line of its output file."""
    return json.loads(next(line for line in Path(resource).read_text().splitlines()
                           if line.startswith("{")))


def samples(text, backend):
    """pcg_benchmark's CSV rows for backend, numbers as floats."""
    lines = [line for line in text.splitlines()
             if line.startswith("backend,n,") or line.startswith(backend + ",")]
    return [{key: value if key == "backend" else float(value) for key, value in row.items()}
            for row in csv.DictReader(lines)]


def accurate(rows, repeats, limit=1e-8, n=None):
    """Every repeat present, with finite relative and estimated errors within limit."""
    def ok(s):
        return all(math.isfinite(s[k]) and s[k] <= limit for k in ("relative_error", "estimated_error")) \
            and (n is None or s["n"] == n)
    return len(rows) == repeats and all(ok(s) for s in rows)


def gpu_cpu_rows(text, prefix=""):
    """(GPU rows, CPU rows) of every partition a run printed."""
    return [(int(g), int(c)) for g, c in
            re.findall(re.escape(prefix) + r"(\d+) GPU rows, (\d+) CPU rows", text)]


def timing(rows):
    """median, min and max of the rows' seconds, or nothing when there are none."""
    seconds = [s["seconds"] for s in rows]
    if not seconds:
        return {}
    return {"median_seconds": statistics.median(seconds), "min_seconds": min(seconds),
            "max_seconds": max(seconds)}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")
