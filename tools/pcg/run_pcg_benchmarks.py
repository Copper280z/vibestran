#!/usr/bin/env python3
"""Replay captured physical PCG systems, preserving failures and raw timings.

Generate decks with tools/decks/pcg_cases.py and capture each with pcg_benchmark
--capture-deck. Magnetic decks must pass the CPU direct time gate first.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from pcg import replay  # noqa: E402

# (captured case, spill budget in MiB)
CASES = [("thermal_interface_1", 1), ("magnetic_winding_1", .25), ("magnetic_motor_1", .25),
         ("magnetic_motor_7", .25), ("magnetic_coil_1", .25)]
BACKENDS = ("cpu", "cpu-pcg", "cuda-pcg", "cuda-pcg-mixed", "vulkan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60,
                        help="seconds for the warmup plus three timed solves")
    parser.add_argument("--cpu-affinity", help="Linux taskset CPU list, e.g. 0-7")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    versions = [("updated", args.binary)]
    if args.baseline:
        versions.insert(0, ("baseline", args.baseline))
    statuses = []
    for version, executable in versions:
        for case, budget in CASES:
            for backend in BACKENDS:
                if version == "baseline" and backend.startswith("cpu"):
                    continue
                for mode in replay.spill_modes(backend, baseline=version == "baseline"):
                    name = f"{version}-physical-{case}-{backend}-{mode}"
                    command = replay.replay_command(executable, args.matrices, case, backend)
                    if args.cpu_affinity:
                        command[:0] = ["taskset", "-c", args.cpu_affinity]
                    if mode == "spill":
                        command += ["--budget-mib", str(budget)]
                    start = time.monotonic()
                    try:
                        with (args.output / f"{name}.csv").open("w") as out, \
                                (args.output / f"{name}.err").open("w") as err:
                            code = subprocess.run(command, stdout=out, stderr=err,
                                                  timeout=args.timeout).returncode
                    except subprocess.TimeoutExpired:
                        code = 124
                    row = {"name": name, "exit": code, "wall_seconds": time.monotonic() - start,
                           "command": command}
                    statuses.append(row)
                    print(name, code, round(row["wall_seconds"], 3), flush=True)
                    replay.save_json(args.output / "physical-status.json", statuses)
    return int(any(row["exit"] != 0 for row in statuses))


if __name__ == "__main__":
    raise SystemExit(main())
