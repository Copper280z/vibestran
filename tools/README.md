# tools

Scripts around the solver: deck generators, worked examples, benchmarks and test
drivers. Each runnable script prints its usage with `--help` and runs from any
directory. Paths default to this checkout: the solver is `$VIBESTRAN`, else
`build/vibestran`; MYSTRAN is `$MYSTRAN`, else `MYSTRAN/Binaries/mystran`.

| Directory | What is in it |
|---|---|
| [`decks/`](decks) | Deck generators. Standard library only, each usable on its own. |
| [`magnetic/`](magnetic) | MAGSTAT worked examples (gmsh, solve, plots) and result tools. |
| [`pcg/`](pcg) | Iterative-solver benchmarks: the AMG suite and pcg_benchmark replays. |
| [`testing/`](testing) | Test drivers that meson runs, and the BDF compliance check. |
| [`research/`](research) | Prototypes and reference studies behind past design notes. |
| [`common/`](common) | Shared code: card formatting (`bdf.py`), finding and running the solvers (`runs.py`). |
| [`build_support/`](build_support) | Build helpers called by meson. |

## Deck generators

| Script | Writes |
|---|---|
| `decks/chexa_bar.py N --load-case axial -o bar.bdf` | CHEXA8 bar of about N elements: thermal, axial or bending, with the expected answer. |
| `decks/cquad4_tube.py N --load-case bending -o tube.bdf` | CQUAD4 square-tube cantilever: bending, combined, modal or thermal. |
| `decks/verification_cases.py --out DIR [--n 2]` | SOL 101/103 cases with analytical reference solutions (`--list` names them). |
| `decks/mitc4_plate.py --out DIR [--N 2 4 8 16]` | Choi and Lee (2022) MITC4 clamped plate, regular and distorted. |
| `decks/magnetic_3d.py KIND OUT.bdf` | 3-D MAGSTAT: uniform field, wire loop, coil, simple motor. |
| `decks/magnetic_planar.py KIND OUT.bdf` | 2-D MAGSTAT: uniform field, winding, motor, transient. |
| `decks/amg_classes.py CLASS N OUT.bdf` | The AMG suite's model classes (`list` names them and their levels). |
| `decks/pcg_cases.py DIR` | Small thermal and magnetic decks for PCG profiling. |
| `decks/large_pcg_cases.py --motor M --output DIR` | The ≥200k-grid thermal and motor PCG cases. |
| `decks/tet10_shear_cube.py OUT.bdf --cells N` | CTETRA10 (or `--linear` CTETRA4) cube in uniform shear for large solves; `--check` compares an F06 with the exact answer. |

Other scripts import them: `from decks.magnetic_3d import deck`.

## MAGSTAT examples and tools

These need the venv: `python3 -m venv .venv && .venv/bin/pip install -r tools/magnetic/requirements.txt gmsh matplotlib`.

| Script | Does |
|---|---|
| `magnetic/motor_example.py OUT` | 12-slot, 14-pole motor: mesh, solve, field and curve plots. |
| `magnetic/tubular_example.py OUT` | Tubular linear motor, one pole pitch of an endless stack. |
| `magnetic/tubular_finite_example.py OUT` | Finite tubular motor: three coils sliding along a rod of magnets. |
| `magnetic/cogging_speed.py OUT --rpm ...` | Cogging and eddy-current braking against speed, on the motor above. |
| `magnetic/sweep.py MANIFEST --output DIR` | Solve prepared rotor-angle decks and tabulate scalar results. |
| `magnetic/vtkhdf_check.py VIBESTRAN` | The optional `magnetic_vtkhdf` meson test. |

The three examples take `--deck-only` to write the deck and stop, and `--reuse` to
replot results already in OUT. `magnetic/support.py` holds their shared meshing,
result reading and plotting.

## PCG benchmarks

`pcg/amg_model_suite.py` judges AMG changes by model class; `pcg/amg_budget_study.py`
compares AMG methods at equal device budgets. The `pcg/run_*.py` scripts replay
captured systems through `build/pcg_benchmark` (built from `pcg/pcg_benchmark.cpp`)
or run complete decks, and share `pcg/replay.py`. Measured runs are Linux only
(`taskset`, GNU `time`). PCG_LARGE_DECKS.md and PCG_PERFORMANCE.md give the
commands used for each recorded result.

## Conventions

- A script under `tools/` puts `tools/` on `sys.path` and imports as packages:
  `from common import bdf`, `from decks.pcg_cases import thermal_deck`.
- No machine-specific paths: take paths as arguments, or from `common.runs`.
- Shared code goes in `common/` when more than one directory uses it, or beside
  its users (`magnetic/support.py`, `pcg/replay.py`) when only one does.
