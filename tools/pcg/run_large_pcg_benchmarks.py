#!/usr/bin/env python3
"""Bounded PCG replay of the >=200k-grid physical deck captures.

Each process records its actual solve timing, convergence error, wall time,
and peak host RSS. Failed/timeout runs remain in the JSON output. Initial
screening uses one cold solve; follow successful cases with repeated runs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from pcg import replay  # noqa: E402

# (captured case, spill budget in MiB)
CASES = [("thermal227k_1", 16), ("motor218k_1", 8), ("motor218k_10", 8), ("plate_sc1", 128)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="updated")
    parser.add_argument("--timeout", type=float, default=75)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", help="substring of case/backend/mode name")
    parser.add_argument("--backends", default="cpu,cpu-pcg,cuda-pcg,cuda-pcg-mixed,vulkan")
    parser.add_argument("--successful-from", type=Path,
                        help="repeat only successful configurations from a screening JSON")
    args = parser.parse_args()
    if args.timeout <= 0 or args.repeats < 1 or args.warmups < 0:
        parser.error("invalid timeout or repeat counts")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = args.version == "baseline"
    successful = None
    if args.successful_from:
        successful = {(row["case"], row["backend"], row["mode"])
                      for row in json.loads(args.successful_from.read_text())
                      if row["exit"] == 0 and row["samples"]}
    results = []
    for case, budget in CASES:
        for backend in args.backends.split(","):
            if baseline and backend.startswith("cpu"):
                continue
            for mode in replay.spill_modes(backend, baseline):
                if successful is not None and (case, backend, mode) not in successful:
                    continue
                tag = f"{args.version}-{case}-{backend}-{mode}"
                if args.only and args.only not in tag:
                    continue
                command = replay.replay_command(args.binary, args.matrices, case, backend,
                                                "--warmups", args.warmups, "--repeats", args.repeats,
                                                "--profile")
                if mode == "spill":
                    command += ["--budget-mib", str(budget)]
                resource = args.output / f"{tag}.resources.json"
                output, error = args.output / f"{tag}.log", args.output / f"{tag}.err"
                print("Running", tag, flush=True)
                code = replay.run_logged(replay.measured(command, resource, args.timeout), output, error)
                text = output.read_text()
                rows = replay.samples(text, backend)
                usage = replay.read_usage(resource)
                results.append({"case": case, "backend": backend, "mode": mode,
                                "version": args.version, "exit": code, "timeout_seconds": args.timeout,
                                "warmups": args.warmups, "repeats": args.repeats,
                                "budget_mib": budget if mode == "spill" else 0,
                                "command": command, "samples": rows, **usage,
                                "diagnostic_tail": text[-6000:] + error.read_text()[-6000:]})
                replay.save_json(args.output / f"{args.version}-results.json", results)
                print(tag, "exit", code, usage, rows, flush=True)
    return int(any(row["exit"] != 0 for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
