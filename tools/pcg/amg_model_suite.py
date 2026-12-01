#!/usr/bin/env python3
"""Judge the AMG preconditioner by model class, not by one deck.

A change to the AMG setup is judged by how the iterations of each class of
model grow as it is refined: iterations ~ h^-p, where p = 0 is a
mesh-independent preconditioner and p = 1 is the sqrt(cond) rate of a
preconditioner that only removes high frequencies from a second-order problem.
Failures and timeouts are recorded outcomes, not gaps in the table.

    python3 tools/pcg/amg_model_suite.py list
    python3 tools/pcg/amg_model_suite.py run --binary vibestran --work DIR --results R.jsonl \\
        --backend cuda-pcg --modes constant,rigid [--classes a,b] [--direct] \\
        [--archive DIR] [--manifest M.json --source-commit SHA --source-patch P]
    python3 tools/pcg/amg_model_suite.py report R.jsonl

With --direct, each class's coarsest level (or --verify-levels of them) is
verified against a refined direct solve in full precision: same assembled K and F,
the same equations, finite values, translations and rotations separately against
explicit tolerances, the residual on the assembled K, and strain energy. Reactions
are compared in the F06's printed precision over complete tables. The process
exits nonzero if a required comparison fails, or if a solve fails in a mode named
by --require-solved.

Every level of a class has at least 50000 equations, below which the device
backends use a different preconditioner, and generated decks and outputs are
deleted after each level unless archived, so the suite needs little disk. Run it
on the benchmark machine; levels reach about 1M equations.
"""
import argparse
import gzip
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from common.runs import run_and_measure, sha256, tool_version  # noqa: E402
from decks.amg_classes import CLASSES, H, SCALAR_CLASSES, write_deck  # noqa: E402

# Required agreement with the reference, a direct solve with --refine. Without
# refinement a direct solve carries about cond(K) * eps: 1.1e-6 on solid-thin, where
# the PCG solution was within 6e-10 of the refined answer. The displacement limits
# are the solver's own accuracy target.
TOLERANCES = {
    "translation": 1e-8,   # max |du| / max |u| over T1, T2, T3
    "rotation": 1e-8,      # the same over R1, R2, R3
    "residual": 1e-6,      # ||F - K u|| / ||F||: see verify_against for its floor
    "energy": 1e-8,        # |u'K u - u_ref'K u_ref| / u_ref'K u_ref
    "reaction": 1e-5,      # the F06's SPC forces, in printed precision
}


def add_external_deck(specification):
    """--deck NAME=PATH: one level, a realistic deck rather than a generated family."""
    name, _, source = specification.partition("=")
    text = Path(source).read_text()
    CLASSES[name] = (lambda out, _: out.write(text), [1], "external deck: " + Path(source).name)


def parse_log(text):
    """What a run's debug log says about its AMG solves."""
    solves = re.findall(r"\[amg-pcg\] n=(\d+), nnz=(\d+), setup=([\d.]+) ms, "
                        r"iteration/refinement=([\d.]+) ms, iterations=(\d+), estimated error=([^\s]+)", text)
    hierarchy = re.search(r"\[amg-pcg\] (\d+) levels: .*?operator\+transfer nnz/fine nnz=([\d.]+); "
                          r"operator complexity=([\d.]+), transfer complexity=([\d.]+), grid complexity=([\d.]+)", text)
    if not hierarchy:  # binaries from before these were logged
        hierarchy = re.search(r"\[amg-pcg\] (\d+) levels: .*?operator\+transfer nnz/fine nnz=([\d.]+)", text)
    gpu_rows = re.findall(r"device AMG\] (?:fp32 hierarchy resident: )?(\d+) GPU rows, (\d+) CPU rows", text)
    plan = re.findall(r"device AMG\].*?fixed=(\d+) planned=(\d+) budget=(\d+) bytes", text)
    measured = re.findall(r"device AMG\] planned=\d+ measured=(\d+) bytes", text)
    host = "using host hierarchy" in text
    row_budgets = re.findall(r"row budgets: 50%=(\d+) 75%=(\d+) 90%=(\d+) bytes", text)
    vector_bytes = re.findall(r"(\d+) vector bytes/SpMV", text)
    hierarchy_line = re.search(r"\[amg-pcg\] \d+ levels: .*", text)
    level_nnz = re.findall(r"(\d+)x\d+ \((\d+) nnz(?:, P (\d+) nnz, R (\d+) nnz)?\)",
                           hierarchy_line.group(0) if hierarchy_line else "")
    probes = re.findall(r"cycle probe: valid=(\w+) asymmetry=(\S+) min_energy=(\S+) max_energy=(\S+) "
                        r"contraction=(\S+) last_contraction=(\S+)", text)
    out = {
        "n": int(solves[0][0]) if solves else None,
        "nnz": int(solves[0][1]) if solves else None,
        "solves": len(solves),
        "setup_s": sum(float(s[2]) for s in solves) / 1e3,
        "iterate_s": sum(float(s[3]) for s in solves) / 1e3,
        "iterations": [int(s[4]) for s in solves],
        "estimated_error": max((float(s[5]) for s in solves), default=None),
        "levels": int(hierarchy.group(1)) if hierarchy else None,
        "complexity": float(hierarchy.group(2)) if hierarchy else None,
    }
    if hierarchy and hierarchy.lastindex >= 5:
        out.update(operator_complexity=float(hierarchy.group(3)), transfer_complexity=float(hierarchy.group(4)),
                   grid_complexity=float(hierarchy.group(5)))
    if gpu_rows:
        out["gpu_rows"] = int(gpu_rows[-1][0])
        out["cpu_rows"] = int(gpu_rows[-1][1])
        out["execution"] = "spill" if out["cpu_rows"] else "resident"
    if host:
        out["execution"] = "host"
    if "fp32 hierarchy resident" in text:
        out["fp32_hierarchy"] = True
    if plan:
        out.update(fixed_bytes=int(plan[-1][0]), planned_bytes=int(plan[-1][1]), budget_bytes=int(plan[-1][2]))
    if measured:
        out["measured_bytes"] = int(measured[-1])
    if row_budgets:
        out["row_budgets"] = {"50": int(row_budgets[-1][0]), "75": int(row_budgets[-1][1]), "90": int(row_budgets[-1][2])}
    if vector_bytes:
        out["vector_bytes_per_spmv"] = int(vector_bytes[-1])
    if level_nnz:
        # Host CSR storage of each operator: 8-byte values, 4-byte columns and row pointers.
        csr = lambda rows, nnz: 12 * nnz + 4 * (rows + 1)
        out["level_csr_bytes"] = [{"A": csr(int(r), int(a)), "P": csr(int(r), int(p or 0)), "R": csr(int(r), int(t or 0))}
                                  for r, a, p, t in level_nnz]
    if probes:
        out["cycle_probe"] = {
            "valid": all(p[0] == "true" for p in probes),
            "asymmetry": max(float(p[1]) for p in probes),
            "min_energy": min(float(p[2]) for p in probes),
            "max_energy": max(float(p[3]) for p in probes),
            "contraction": max(float(p[4]) for p in probes),
            "last_contraction": max(float(p[5]) for p in probes),
        }
    return out


def read_table(f06, title):
    """Grid -> six values from every instance of an F06 table, by (subcase order, grid)."""
    values, active, instance = {}, False, -1
    with open(f06) as f:
        for line in f:
            if re.search(r"[A-Z] [A-Z] [A-Z]", line):  # the F06's spaced-out titles
                active = title in line
                if active:
                    instance += 1
            elif active:
                t = line.split()
                if len(t) == 8 and t[0].isdigit():
                    try:
                        values[(instance, int(t[0]))] = [float(x) for x in t[2:]]
                    except ValueError:
                        pass
    return values


def read_displacements(f06):
    return read_table(f06, "D I S P L A C E M E N T")


def relative_difference(a, b):
    """max |a - b| / max |b|; a table's entries must all be in the other's, or it is inf."""
    if set(a) != set(b):
        return math.inf
    top = max((abs(x) for row in b.values() for x in row), default=0.0)
    worst = max((abs(x - y) for g, row in a.items() for x, y in zip(row, b[g])), default=0.0)
    return worst / top if top > 0 else worst


def matrix_market_values(path, columns):
    """The body of a Matrix Market file as an array, in full precision."""
    import numpy as np
    with open(path) as f:
        for line in f:
            if not line.startswith("%"):
                shape = [int(v) for v in line.split()]
                break
        return shape, np.loadtxt(f, ndmin=2).reshape(-1, columns)


class AssembledMatrix:
    """K from --dump-system, for products; lower-triangle or full storage."""

    def __init__(self, path):
        import numpy as np
        shape, entries = matrix_market_values(path, 3)
        self.n = shape[0]
        self.rows, self.cols = entries[:, 0].astype(np.int64) - 1, entries[:, 1].astype(np.int64) - 1
        # Extended where the platform has it: a double product's rounding can pass
        # the residual of an ill-conditioned K. The decimals are parsed as doubles
        # first, since they round-trip only there, and K must not be perturbed.
        self.values = entries[:, 2].astype(np.longdouble)
        with open(path) as f:
            self.symmetric = "symmetric" in f.readline() or not (self.rows < self.cols).any()

    def product(self, x):
        import numpy as np
        x = x.astype(np.longdouble)
        y = np.zeros(self.n, dtype=np.longdouble)
        np.add.at(y, self.rows, self.values * x[self.cols])
        if self.symmetric:
            lower = self.rows != self.cols
            np.add.at(y, self.cols[lower], self.values[lower] * x[self.rows[lower]])
        return y


def load_system(prefix, with_matrix):
    """{subcase: dict} from --dump-system files; the matrix is loaded only if asked for."""
    import numpy as np
    out = {}
    for path in sorted(prefix.parent.glob(prefix.name + "_sc*_K.mtx")):
        stem = str(path)[:-len("_K.mtx")]
        out[stem.rsplit("_sc", 1)[1]] = {
            "k_sha256": sha256(path),
            "f_sha256": sha256(stem + "_F.mtx"),
            "k": AssembledMatrix(path) if with_matrix else None,
            "f": matrix_market_values(stem + "_F.mtx", 1)[1].ravel(),
            "u": matrix_market_values(stem + "_u.mtx", 1)[1].ravel(),
            "dofs": np.loadtxt(stem + "_dofs.txt", dtype=np.int64, ndmin=2),
        }
    return out


def verify_against(system, reference, reactions, reference_reactions):
    """The checks of one run against a direct reference: a list of failures and the measures."""
    import numpy as np
    failures, measures, floors = [], {}, {}
    if set(system) != set(reference) or not system:
        return [f"subcases {sorted(system)} differ from the reference's {sorted(reference)}"], measures
    for sc, run in system.items():
        ref = reference[sc]
        u, u_ref = run["u"], ref["u"]
        if len(u) != len(u_ref) or not np.array_equal(run["dofs"], ref["dofs"]):
            failures.append(f"subcase {sc}: equations differ from the reference's")
            continue
        if run["k_sha256"] != ref["k_sha256"] or run["f_sha256"] != ref["f_sha256"]:
            failures.append(f"subcase {sc}: assembled K or F differs from the reference's")
            continue
        if not np.isfinite(u).all():
            failures.append(f"subcase {sc}: non-finite solution")
            continue
        translations = ref["dofs"][:, 2] <= 3
        difference = np.abs(u - u_ref)
        for name, mask in (("translation", translations), ("rotation", ~translations)):
            top = np.abs(u_ref[mask]).max() if mask.any() else 0.0
            value = float(difference[mask].max() / top) if top > 0 else 0.0
            measures[name] = max(measures.get(name, 0.0), value)
        f = ref["f"].astype(np.longdouble)
        relative_residual = lambda ku: float(np.linalg.norm((f - ku).astype(float)) / np.linalg.norm(ref["f"]))
        ku, ku_ref = ref["k"].product(u), ref["k"].product(u_ref)
        # Even the exact solution rounded to double leaves about eps ||K|| ||u||,
        # which on an ill-conditioned K exceeds any fixed limit, so the reference's
        # own residual sets a floor.
        floors["residual"] = max(floors.get("residual", 0.0), 10 * relative_residual(ku_ref))
        measures["residual"] = max(measures.get("residual", 0.0), relative_residual(ku))
        energy_ref = float(u_ref @ ku_ref)
        measures["energy"] = max(measures.get("energy", 0.0), abs(float(u @ ku) - energy_ref) / abs(energy_ref))
    if not failures:
        if not reference_reactions:
            failures.append("the reference's F06 has no SPC forces")
        measures["reaction"] = relative_difference(reactions, reference_reactions)
        for name, value in measures.items():
            limit = max(TOLERANCES[name], floors.get(name, 0.0))
            if not value <= limit:  # also catches NaN
                failures.append(f"{name} difference {value:.3e} exceeds {limit:.1e}")
    return failures, measures


def run_once(binary, deck, backend, modes, args, dump=False, label=""):
    """One solve. Outputs are returned and deleted; the log can be archived."""
    stem = deck.with_name(f"{deck.stem}-{backend}-{modes}{label}")
    log, f06 = stem.with_suffix(".log"), stem.with_suffix(".f06")
    dump_prefix = stem.with_name(stem.name + "-dump")
    command = [*args.prefix.split(), str(binary), f"--backend={backend}", f"--log-file={log}"]
    if modes == "direct":
        command.append("--refine")
    elif modes != "default":
        command.append(f"--amg-modes={modes}")
    if dump:
        command.append(f"--dump-system={dump_prefix}")
    command += [str(deck), str(f06)]
    env = dict(os.environ)
    env.pop("VIBESTRAN_AMG_PROBE", None)
    if not getattr(args, "no_probe", False):
        env["VIBESTRAN_AMG_PROBE"] = "1"
    if args.budget_mib and modes != "direct":
        env["VIBESTRAN_PCG_DEVICE_MEMORY_MIB"] = str(args.budget_mib)
    outcome, detail, status, wall, peak = run_and_measure(command, env, args.timeout)
    record = {"outcome": outcome, "exit": status, "wall_s": wall, "peak_rss_bytes": peak,
              "command": " ".join(command), "budget_mib": args.budget_mib}
    record["status"] = "ok" if outcome == "solved" else (detail or outcome)
    if log.exists():
        text = log.read_text()
        record.update(parse_log(text))
        if outcome != "solved":
            record["log_tail"] = text[-600:]
    system = load_system(dump_prefix, modes == "direct") if dump and outcome == "solved" else {}
    tables = {}
    if f06.exists():
        tables = {"displacements": read_displacements(f06), "reactions": read_table(f06, "S P C   F O R C E S")}
    if system:
        record["system_sha256"] = {sc: {"k": v["k_sha256"], "f": v["f_sha256"]} for sc, v in system.items()}
    if args.archive:
        archive = args.archive / deck.parent.name
        archive.mkdir(parents=True, exist_ok=True)
        tag = f"{backend}-{modes}{label}"
        keep = [log] + ([f06] if dump else []) + sorted(deck.parent.glob(f"{dump_prefix.name}_*"))
        # Only the reference keeps K and F; the checks above show the others match.
        keep = [p for p in keep if p.exists() and (modes == "direct" or not p.name.endswith(("_K.mtx", "_F.mtx")))]
        for path in keep:
            short = path.name.split("-dump_")[-1] if "-dump_" in path.name else path.suffix.lstrip(".")
            with open(path, "rb") as source, gzip.open(archive / f"{tag}-{short}.gz", "wb", compresslevel=6) as out:
                shutil.copyfileobj(source, out)
    for path in deck.parent.glob(stem.name + "*"):
        path.unlink()
    return record, system, tables


def cmd_list(_):
    for name, (_, levels, kind) in CLASSES.items():
        print(f"{name:20s} {levels} {kind}")


def write_manifest(args):
    """What a baseline needs to be reproduced."""
    manifest = {
        "date": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "source_commit": args.source_commit,
        "source_patch": args.source_patch.name if args.source_patch else None,
        "source_patch_sha256": sha256(args.source_patch) if args.source_patch else None,
        "binary_sha256": sha256(args.binary),
        "suite_sha256": sha256(__file__),
        "tolerances": TOLERANCES,
        "budget_mib": args.budget_mib,
        "prefix": args.prefix,
        "timeout_s": args.timeout,
        "machine": {
            "platform": platform.platform(),
            "cpu": tool_version("sh", "-c", "grep -m1 'model name' /proc/cpuinfo"),
            "gpu": tool_version("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
        },
        "environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "LD_LIBRARY_PATH")},
    }
    if args.build_dir:
        introspect = lambda what: json.loads(tool_version("meson", "introspect", str(args.build_dir), what) or "null")
        manifest["compilers"] = {
            name: {"id": c.get("id"), "version": c.get("version"), "exelist": c.get("exelist")}
            for name, c in (introspect("--compilers").get("host") or {}).items()
        }
        manifest["dependencies"] = [{"name": d.get("name"), "version": d.get("version")} for d in introspect("--dependencies") or []]
        manifest["options"] = {o["name"]: o["value"] for o in introspect("--buildoptions")
                               if o["name"] in ("buildtype", "optimization", "debug", "b_ndebug", "b_lto", "cpp_std", "cpp_args")}
        commands = json.loads((args.build_dir / "compile_commands.json").read_text())
        manifest["compile_flags"] = sorted({" ".join(flag for flag in c["command"].split() if flag.startswith(("-O", "-m", "-f", "-D", "--std", "-std")))
                                            for c in commands if c["file"].endswith("linear_static.cpp")})
        wrap = args.build_dir.parent / "subprojects" / "amgcl.wrap"
        manifest["amgcl_wrap"] = wrap.read_text() if wrap.exists() else None
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")


def cmd_run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    wanted = args.classes.split(",") if args.classes else (list(CLASSES) if not args.deck else [])
    for specification in args.deck:
        add_external_deck(specification)
        wanted.append(specification.split("=")[0])
    unknown = [name for name in wanted if name not in CLASSES]
    if unknown:
        sys.exit(f"unknown classes: {unknown}")
    if args.manifest:
        write_manifest(args)
    modes = args.modes.split(",")
    required = set(args.require_solved.split(",")) if args.require_solved else set()
    problems = []
    with open(args.results, "a") as results:
        for name in wanted:
            levels = [int(v) for v in args.levels.split(",")] if args.levels and CLASSES[name][0] and name in (args.classes or "").split(",") else CLASSES[name][1]
            for index, n in enumerate(levels):
                level_dir = args.work / f"{name}-{n}"
                level_dir.mkdir(parents=True, exist_ok=True)
                deck = level_dir / "deck.bdf"
                start = time.monotonic()
                write_deck(name, n, deck)
                base = {"class": name, "refinement": n, "kind": CLASSES[name][2], "deck_sha256": sha256(deck),
                        "deck_mb": deck.stat().st_size / 1e6, "generate_s": time.monotonic() - start}
                # Scalar classes have no displacements or reactions to compare.
                verify = args.direct and index < args.verify_levels and name not in SCALAR_CLASSES
                reference, reference_tables = {}, {}
                if verify:
                    record, reference, reference_tables = run_once(args.binary, deck, args.direct_backend, "direct", args, dump=True)
                    results.write(json.dumps({**base, **record, "backend": args.direct_backend, "modes": "direct"}) + "\n")
                    results.flush()
                    if record["outcome"] != "solved" or not reference:
                        problems.append(f"{name} n={n}: no direct reference ({record['status'][:100]})")
                        verify = False
                first = None
                for mode in modes:
                    record, system, tables = run_once(args.binary, deck, args.backend, mode, args, dump=verify)
                    solved = record["outcome"] == "solved"
                    if solved and name not in SCALAR_CLASSES and not tables.get("displacements"):
                        problems.append(f"{name} n={n} {mode}: solved, but the F06 has no displacements")
                    if verify and solved:
                        failures, measures = verify_against(system, reference, tables.get("reactions", {}), reference_tables["reactions"])
                        record["comparison"] = {"measures": measures, "failures": failures}
                        problems += [f"{name} n={n} {mode}: {failure}" for failure in failures]
                    if solved and tables.get("displacements"):
                        if first is None:
                            first = tables["displacements"]
                        else:
                            record["difference_from_first_mode"] = relative_difference(tables["displacements"], first)
                    probe = record.get("cycle_probe")
                    if probe and not probe["valid"] and mode in required:
                        problems.append(f"{name} n={n} {mode}: the applied cycle failed its bilinear-form checks: {probe}")
                    if mode in required and not solved:
                        problems.append(f"{name} n={n} {mode}: {record['status'][:100]}")
                    row = {**base, **record, "backend": args.backend, "modes": mode}
                    results.write(json.dumps(row) + "\n")
                    results.flush()
                    print(f"{name} n={n} {mode}: {record['outcome']} n={row.get('n')} iterations={row.get('iterations')} "
                          f"setup={row.get('setup_s')} iterate={row.get('iterate_s')} complexity={row.get('complexity')} "
                          f"execution={row.get('execution')} planned={row.get('planned_bytes')} measured={row.get('measured_bytes')} "
                          f"probe={'valid' if probe and probe['valid'] else probe} "
                          f"comparison={record.get('comparison')}", flush=True)
                shutil.rmtree(level_dir)
    if problems:
        print("\nREQUIRED CHECKS FAILED:", *problems, sep="\n  ", file=sys.stderr)
        sys.exit(1)


def growth(rows):
    """The exponent p of iterations ~ parameter^p from the finest two levels with results."""
    usable = [r for r in rows if r.get("iterations") and r.get("n")]
    if len(usable) < 2:
        return None
    a, b = usable[-2], usable[-1]
    mean = lambda r: sum(r["iterations"]) / len(r["iterations"])
    ratio = b["refinement"] / a["refinement"]
    return math.log(mean(b) / mean(a)) / math.log(ratio) if ratio > 1 and mean(a) > 0 else None


def cmd_report(args):
    rows = [json.loads(line) for line in open(args.results)]
    for r in rows:
        if r["class"] not in CLASSES:
            CLASSES[r["class"]] = (None, [], r.get("kind", H))
    table = {}
    for r in rows:
        if r["modes"] != "direct":
            table.setdefault(r["class"], {}).setdefault(r["modes"], {})[r["refinement"]] = r
    print("| class | modes | equations | iterations (mean per solve) | p | setup s | iterate s | op+transfer complexity | device B/DOF | execution | cycle rate | worst comparison |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, by_mode in table.items():
        for mode, levels in by_mode.items():
            ordered = [levels[k] for k in sorted(levels)]
            join = lambda f: " / ".join(f(r) for r in ordered)
            def iters(r):
                if r["status"] != "ok" and not r.get("iterations"):
                    return r.get("outcome", r["status"].split(":")[0])
                return f"{sum(r['iterations']) / max(1, len(r['iterations'])):.0f}" + ("" if r["status"] == "ok" else "!")
            def bytes_per_dof(r):
                return format(r["planned_bytes"] / r["n"], ".0f") if r.get("planned_bytes") and r.get("n") else "-"
            def rate(r):
                return format(r["cycle_probe"]["last_contraction"], ".3f") if r.get("cycle_probe") else "-"
            def worst(r):
                comparison = r.get("comparison")
                if not comparison:
                    return None
                if comparison["failures"]:
                    return "FAILED"
                return max(comparison["measures"].values(), default=0.0)
            p = growth([r for r in ordered if r["status"] == "ok"])
            comparisons = [v for v in map(worst, ordered) if v is not None]
            shown = "FAILED" if "FAILED" in comparisons else (format(max(comparisons), ".1e") if comparisons else "")
            print(f"| {name} | {mode} | {join(lambda r: str(r.get('n')))} | {join(iters)} | "
                  f"{'' if p is None else format(p, '.2f')} | "
                  f"{join(lambda r: format(r.get('setup_s') or 0, '.2f'))} | "
                  f"{join(lambda r: format(r.get('iterate_s') or 0, '.2f'))} | "
                  f"{join(lambda r: format(r.get('complexity') or 0, '.2f'))} | "
                  f"{join(bytes_per_dof)} | {join(lambda r: r.get('execution') or '-')} | {join(rate)} | {shown} |")
    notes = {name: CLASSES[name][2] for name in table if CLASSES[name][2] != H}
    for name, note in notes.items():
        print(f"\n{name}: {note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    run = sub.add_parser("run")
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    run.add_argument("--results", type=Path, required=True)
    run.add_argument("--backend", default="cuda-pcg")
    run.add_argument("--modes", default="default", help="comma-separated --amg-modes values, or default")
    run.add_argument("--classes")
    run.add_argument("--deck", action="append", default=[], help="NAME=PATH: also run this deck as a class of its own")
    run.add_argument("--levels", help="override the refinement parameters, comma separated")
    run.add_argument("--direct", action="store_true", help="verify the coarsest levels against a direct solve")
    run.add_argument("--verify-levels", type=int, default=1, help="how many of the coarsest levels to verify")
    run.add_argument("--require-solved", help="comma-separated modes whose failure to solve fails the run")
    run.add_argument("--budget-mib", type=int, default=0, help="device memory budget for every PCG run")
    run.add_argument("--archive", type=Path, help="keep logs, full-precision solutions and the reference K and F here, gzipped")
    run.add_argument("--manifest", type=Path, help="write what reproduces this run: source, build, machine, tolerances")
    run.add_argument("--source-commit")
    run.add_argument("--source-patch", type=Path, help="the working-tree patch on top of the commit")
    run.add_argument("--build-dir", type=Path, help="the Meson build directory of the binary, for the manifest")
    run.add_argument("--direct-backend", default="cpu")
    run.add_argument("--prefix", default="", help="command prefix, such as taskset -c 0-7")
    run.add_argument("--timeout", type=float, default=1200)
    run.add_argument("--no-probe", action="store_true", help="skip the bilinear-form probes, for timing whole runs")
    run.set_defaults(func=cmd_run)
    report = sub.add_parser("report")
    report.add_argument("results", type=Path)
    report.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
