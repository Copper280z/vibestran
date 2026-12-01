# AMG PCG on large decks

This file covers systems of 50,000 equations or more. At that size `cuda-pcg`,
`cuda-pcg-mixed` and `vulkan` precondition CG with algebraic multigrid (AMG), and
`cpu-pcg` uses AMG at every size. Smaller GPU systems use colored IC0 or Jacobi, which
[PCG_PERFORMANCE.md](PCG_PERFORMANCE.md) covers.

- [How to read this file](#how-to-read-this-file): labels, kinds of time, a glossary
- [Summary](#summary): today's defaults, which backend wins, iterations by configuration, open problems
- [Current results by backend](#current-results-by-backend): the tables measured at today's defaults
- [Results by model class](#results-by-model-class): each class and its history, in order
- [Appendix: dated experiments](#appendix-dated-experiments): every experiment as recorded, oldest first
- [Reproduction and retained results](#reproduction-and-retained-results)

## How to read this file

**Every results table has a label line above it**, in italics, saying where, when, on
which backend, under which AMG configuration, and what the time covers:

*Linux workstation, 2026-11-05 · CUDA fp64, resident · drilling (default) · complete deck, one run each*

**Each section says whether its numbers are current**, meaning measured at today's
defaults, or superseded, and by what. The code has changed several times since the first
measurements on 2026-11-02, and a number is only comparable with numbers from the same
configuration.

**Machines.** Unless a label says otherwise, results are from the Linux workstation: Ryzen 7
5700 (eight physical cores, pinned with `taskset -c 0-7` and `OMP_NUM_THREADS=8`), 32 GiB
RAM, TITAN V 12 GiB, driver 580.178.04, CUDA 12.8, Release Meson build. A few results are
from the Mac, an M2 MacBook Air, and say so.

**CPU direct** columns are CHOLMOD on the Linux workstation and Accelerate on the Mac. All were
measured before the vendored LDLᵀ library became the default CPU backend (ee35367, the
evening of 2026-11-06), and none has been re-timed with it.

**Kinds of time:**

| Term | Covers |
|---|---|
| Complete deck | The whole CLI run: parsing, assembly, solve, recovery and output |
| Solver | AMG setup plus iterations and refinement |
| Iterate | Iterations and refinement only |
| ms/iter | Iterate time over iterations, so it includes refinement |
| Replay | `pcg_benchmark` solving a dumped K and F; excludes loading, backend creation and verification |

**Cells such as `634 / 1213 / 2167`** are a suite class's three mesh levels, coarse to
fine, in the order of the Equations column.

**Accuracy.** The fp64 backends accept a solution at an estimated error of 1e-8. CUDA
mixed accepts at 1e-6 from the CLI, so its times are not at the same accuracy. Replays
request 1e-8 on every backend.

### Glossary

- **CG and preconditioning.** Conjugate gradients solves K u = F by improving a guess
  once per iteration. A preconditioner is a cheap approximate inverse of K that CG
  applies every iteration. A better one means fewer iterations, but each costs more.
- **AMG.** Builds smaller copies of K, called coarse levels, by grouping neighbouring
  equations into aggregates. One V-cycle smooths the error on the fine level, moves the
  remaining residual to the next coarser level, repeats down to a level small enough to
  solve exactly, then interpolates the corrections back up. Smoothing removes error that
  varies quickly from grid to grid. The coarse levels remove smooth error, but only the
  kinds of smooth motion they can represent.
- **Near-nullspace modes.** The smooth motions that each aggregate must represent
  exactly: motions K resists weakly. `constant` gives one per degree of freedom, which
  suits a scalar field. `rigid` gives the six rigid-body motions of each aggregate.
  `drilling` adds two patterns of CQUAD4 rotation about the shell normal to `rigid`.
- **Smoother.** The per-level step of the cycle. The GPU cycle uses weighted Jacobi
  (every row from the previous values, so rows can run in any order at once); the CPU
  cycle uses Gauss-Seidel (each row uses values already updated this sweep).
- **Transfers, P and R.** Prolongation P interpolates from a coarse level to a finer
  one; restriction R = P' goes the other way. Either they are stored, or the finest one is
  computed during the solve (see [Computed transfers](#a10-2026-11-05-computed-transfers)).
- **Operator complexity.** The nonzeros of all levels over those of the fine matrix: a
  multiplier on memory and on the work of a cycle.
- **p.** The growth exponent in iterations ~ h^-p, where h is the element size. p = 0
  means iterations don't grow as the mesh is refined, which is the goal.
- **Resident, spill and host.** Resident: the whole hierarchy is on the GPU. Spill: a
  suffix of the fine matrix's rows is computed on the CPU, written "rigid 50%" when half
  the rows stay on the GPU. Host: the hierarchy is on the CPU and only parts run on the
  GPU. The **budget** is the device memory the plan may use.

## Summary

### Current defaults

| What | Default | Since | Override |
|---|---|---|---|
| Where AMG runs | GPU backends at 50,000 equations or more; `cpu-pcg` at every size | 2026-11-02 GPU, 2026-11-06 CPU | Below 50,000, CUDA uses colored IC0 ([PCG_PERFORMANCE.md](PCG_PERFORMANCE.md)) and Vulkan uses CPU direct |
| Structural modes (SOL 101) | `drilling` | 2026-11-05, c364f27 | `--amg-modes=rigid` or `constant`, `PARAM,AMGMODES,...` |
| Thermal and magnetic | Scalar AMGCL hierarchy | from the start | None |
| GPU smoother | l1-Jacobi weights under a certified bound w = 1.9 | 2026-11-03, 4a88395 | None |
| CPU PCG cycle | fp32 cycle, exact symmetric Gauss-Seidel, CG on K in fp64 | 2026-11-06, 08c4298 | None |
| Finest transfers on the GPU | Stored if everything fits, then computed, then spill rows to the CPU | 2026-11-05, c364f27 | None: the plan picks |
| CPU direct | Vendored LDLᵀ | 2026-11-06, ee35367 | `--backend=cpu-eigen` for Accelerate or CHOLMOD |

How each default was chosen is under [A5](#a5-2026-11-03-structural-modes-and-the-model-class-suite)
to [A9](#a9-2026-11-05-drilling-modes).

### Which backend is fastest, by model class

*Linux workstation, 2026-11-06 · CPU PCG and CUDA fp64 at today's AMG defaults; CPU direct is CHOLMOD · complete deck, one run each*

| Deck | Equations | CPU PCG s | CUDA fp64 s | CPU direct s | Fastest |
|---|---:|---:|---:|---:|---|
| shell-membrane-200 | 241,200 | 1.3 | 1.2 | 1.4 | about level |
| solid-hex-26 | 227,448 | 3.2 | 2.5 | 10.9 | CUDA, then CPU PCG |
| thermal-hex-64 | 266,175 | 3.5 | 2.4 | 10.8 | CUDA, then CPU PCG |
| shell-thin-200 | 237,606 | 5.0 | 1.9 | 1.5 | direct |
| stiffened-panel-144 | 250,560 | 5.2 | 2.2 | 2.7 | CUDA, then direct |
| rbe-assembly-128 | 318,726 | 40.1 | 7.1 | 5.4 | direct |
| rover-static | 68,730 | 3.1 | 1.8 | 1.3 | direct |

- **Solids and thermal:** PCG wins, about 3x over direct on the CPU.
- **Membrane shells:** all three are level at this size.
- **Thin shells in bending, RBE assemblies and the rover:** direct wins. CPU PCG is 3.3x
  slower than direct on `shell-thin` and 7.4x on `rbe-assembly`. Beam frames belong here
  too: on `tube-chassis` at 999k equations direct was 3.6x faster than CUDA (2026-11-04,
  [tube-chassis](#tube-chassis)).
- **CUDA against CPU PCG:** CUDA is faster on every deck here, 1.1x to 5.6x, and 1.4x to
  1.5x on the two largest decks measured ([CPU PCG](#cpu-pcg)).
- No backend picks between direct and PCG automatically.

### Iterations at about a million equations, by configuration

Iterations per solve at each class's finest level. The CPU cycle uses Gauss-Seidel and
the GPU cycle Jacobi, so the CPU needs fewer iterations, each costing more.

*Linux workstation · 2026-11-03 constant and rigid, with the smoother bound, CUDA fp64 · 2026-11-05 drilling, CUDA fp64 · 2026-11-06 drilling, CPU PCG*

| Class | Equations | constant | rigid | drilling, CUDA (current) | drilling, CPU PCG (current) |
|---|---:|---:|---:|---:|---:|
| solid-hex | 806,880 | 949 | 41 | 41 | 28 |
| solid-tet10 | 693,576 | 2030 | 67 | 67 | 44 |
| solid-contrast | 806,880 | 1624 | 98 | 98 | 59 |
| solid-thin | 924,480 | fails | 3457 | 3457 | 2369 |
| shell-thin | 955,206 | times out | 567 | 626 | 407 |
| shell-thick | 955,206 | 521 | 35 | 35 | 24 |
| shell-membrane | 962,400 | 710 | 2167 | 38 | 27 |
| shell-cylinder-cd | 994,752 | 11460 | 1452 | 395 | 220 |
| shell-foundation | 964,800 | 6380 | 130 | 133 | 87 |
| stiffened-panel | 998,784 | fails | 1413 | 1416 | 756 |
| cubic-lattice | 876,408 | 115 | 160 | 160 | 115 |
| tube-chassis | 998,934 | fails | 4624 | 4624 | 2410 |
| rbe-assembly | 938,886 | 29154 | 4234 | 2186 | 1992 |
| rover-complete | 60,606 | 3749 | 329 | 379 | |
| rover-static | 68,730 | 3465 | 404 | 390 | |
| thermal-hex | 1,009,899 | 283 | | | 239 |

`tube-chassis`'s constant and rigid are from 2026-11-04. `drilling` differs from `rigid` only on grids with a CQUAD4, so solids and beams run the
same hierarchy under both. Thermal decks always use the scalar hierarchy, which is
`constant`. The rover rows are means of the two subcases where the source gives a mean.

### Open problems

- **Classes that still take thousands of iterations:** `solid-thin`, `tube-chassis`,
  `rbe-assembly` and `stiffened-panel`, whose iterations grow at p = 1.14. `shell-thin`
  is flat with refinement but stays near 600 on the GPU.
- **The scalar hierarchy calls almost every coupling weak** on Q1 hexahedra
  (`eps_strong = 0.08`), so `thermal-hex` grows at p = 0.97 and `magnetic-coil` takes
  thousands of iterations ([thermal-hex](#thermal-hex)).
- **Unstructured meshes:** drilling modes cut the unstructured all-quad deck's
  iterations about ninefold, but they still grow with refinement ([A9](#a9-2026-11-05-drilling-modes)).
- **Memory:** rigid and drilling need about twice constant's device memory, and 4.1 to
  5.4 GiB more host memory on the largest decks.
- **Not re-measured:** CPU direct with the vendored LDLᵀ; Vulkan and CUDA mixed at
  today's defaults on most classes; anything on the Mac except the MYSTRAN validation run.
- **No automatic choice between direct and PCG**, so the decks where direct wins need
  `--backend=cpu` by hand.
- **CPU PCG** has no fp64 fallback for its fp32 cycle, and one CG run stops at 10,000
  iterations.
- Saved for later in [TODO.md](TODO.md): fp32 coarse levels with shared column lists on
  CUDA and Vulkan, and replacing Vulkan's small-system fallback to CPU direct.

## Current results by backend

### CUDA fp64

*Linux workstation, 2026-11-05 · CUDA fp64; stored with no budget, computed with the budget set just under the stored plan · drilling (default) · one run each, largest level of each class*

Every class at today's defaults, with transfers stored (the plan's first choice) and
computed (what it falls back to when the stored plan doesn't fit):

| Class | Equations | Iterations, stored / computed | Plan MiB, stored to computed | ms/iter, stored to computed |
|---|---:|---:|---:|---:|
| solid-hex | 806,880 | 41 / 41 | 1870 to 1249 (-33%) | 11.74 to 13.29 (+13%) |
| solid-tet10 | 693,576 | 67 / 67 | 1881 to 1314 (-30%) | 9.83 to 11.38 (+16%) |
| solid-contrast | 806,880 | 98 / 98 | 2085 to 1457 (-30%) | 9.50 to 11.18 (+18%) |
| solid-thin | 924,480 | 3457 / 3457 | 1541 to 1057 (-31%) | 6.06 to 7.72 (+27%) |
| shell-thin | 955,206 | 626 / 626 | 1042 to 628 (-40%) | 3.86 to 4.67 (+21%) |
| shell-thick | 955,206 | 35 / 35 | 1036 to 622 (-40%) | 6.20 to 7.10 (+15%) |
| shell-membrane | 962,400 | 38 / 38 | 1030 to 612 (-41%) | 5.88 to 6.51 (+11%) |
| shell-cylinder-cd | 994,752 | 395 / 395 | 1402 to 971 (-31%) | 5.69 to 7.46 (+31%) |
| shell-foundation | 964,800 | 133 / 133 | 1050 to 632 (-40%) | 4.37 to 5.17 (+18%) |
| stiffened-panel | 998,784 | 1416 / 1417 | 1241 to 783 (-37%) | 4.41 to 5.20 (+18%) |
| cubic-lattice | 876,408 | 160 / 160 | 927 to 546 (-41%) | 3.22 to 3.17 (-2%) |
| tube-chassis | 998,934 | 4624 / 4635 | 680 to 509 (-25%) | 2.72 to 3.35 (+23%) |
| rbe-assembly | 938,886 | 2186 / 2188 | 1872 to 1250 (-33%) | 7.01 to 8.48 (+21%) |
| rover-complete | 60,606 | 379 / 379 | 79 to 54 (-32%) | 0.41 to 0.48 (+17%) |
| rover-static | 68,730 | 390 / 390 | 90 to 61 (-32%) | 0.44 to 0.50 (+14%) |

ms/iter includes about 70 ms per solve of refinement, so it understates the true
per-iteration cost of computing; see the [kernel profile](#kernel-profile).

The two largest decks, against CPU PCG:

*Linux workstation, 2026-11-06 · CUDA fp64 and CPU PCG, default budget · drilling (default) · one run each*

| Deck | Backend | Complete s | Setup s | Iterate s | Iterations | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|
| solid-hex-70 (4,234,440 equations, 335M nonzeros) | CPU PCG | 63.3 | 27.4 | 13.6 | 36 | 19.6 |
| | CUDA fp64 | 45.9 | 20.5 | 3.4 | 50 | 17.6 |
| shell-membrane-1258 (9,502,932 equations, 244M nonzeros) | CPU PCG | 53.5 | 20.0 | 13.8 | 28 | 21.2 |
| | CUDA fp64 | 35.9 | 13.8 | 3.0 | 36 | 18.4 |

The two backends' displacements agree to 8e-10 and 2e-8 of the largest value, within the
F06's printed precision. At the default budget both decks are resident with computed
transfers: before computed transfers they spilled 2.18M and 8.08M rows to the CPU
([A10](#a10-2026-11-05-computed-transfers)).

Complete-deck times per class at today's modes are only in the drilling study
([A9](#a9-2026-11-05-drilling-modes)). They predate the 2026-11-06 work outside the solver,
which took solid-hex-70 from 94.4 s to 45.9 s.

### Vulkan

Not measured across the classes at today's defaults. What exists:

- 2026-11-05, computed transfers in the same plan sizes as CUDA: shell-membrane 5.51 to
  6.08 ms/iter and solid-hex 10.47 to 10.55 ms/iter, with CUDA's iterations.
- 2026-11-04, with `rigid` and the stored plan: Vulkan reproduces CUDA's iterations and
  is 3% to 9% slower with the fine rows on the device, and 10% to 25% slower with its
  hierarchy on the host ([A7](#a7-2026-11-04-equal-budget-crossover-and-the-rigid-default)).
- `tube-chassis` at 999k equations, 2026-11-04 with `rigid` ([tube-chassis](#tube-chassis)).
- Devices without fp64 can't use the modes and run the scalar path.

### CUDA mixed

Not measured at today's defaults. With `rigid` on 2026-11-04 it was 8% to 14% faster than
fp64 on `rbe-assembly` and `shell-membrane` and 2.5% faster on `shell-thin`, but 1.6%
slower on `solid-hex`, all at its looser 1e-6 target. Its fp32 hierarchy needs more device
memory than fp64, not less, since refinement still needs the fp64 fine operator
([A7](#a7-2026-11-04-equal-budget-crossover-and-the-rigid-default)).

### CPU PCG

*Linux workstation, 2026-11-06 · CPU PCG, 8 threads · drilling (default) · iterate time, one run each, largest level of each class*

Both cycles in fp32. The Jacobi column is a prototype of the same code, kept to show what
Gauss-Seidel buys:

| Class | Equations | Jacobi iterations | Gauss-Seidel iterations (current) | Jacobi iterate s | Gauss-Seidel iterate s (current) |
|---|---:|---:|---:|---:|---:|
| shell-membrane | 962,400 | 38 | 27 | 1.33 | 1.08 |
| shell-thick | 955,206 | 35 | 24 | 1.23 | 0.93 |
| solid-hex | 806,880 | 41 | 28 | 2.49 | 2.06 |
| solid-tet10 | 693,576 | 67 | 44 | 3.65 | 3.26 |
| solid-contrast | 806,880 | 98 | 59 | 6.03 | 4.85 |
| thermal-hex | 1,009,899 | 283 | 239 | 7.74 | 7.46 |
| shell-foundation | 964,800 | 133 | 87 | 4.45 | 3.32 |
| cubic-lattice | 876,408 | 160 | 115 | 3.86 | 3.28 |
| shell-thin | 955,206 | 626 | 407 | 20.27 | 14.78 |
| shell-cylinder-cd | 994,752 | 395 | 220 | 17.42 | 10.67 |
| stiffened-panel | 998,784 | 1350 | 756 | 48.62 | 30.66 |
| solid-thin | 924,480 | 3673 | 2369 | 174.92 | 143.35 |
| tube-chassis | 998,934 | 4407 | 2410 | 90.59 | 54.88 |
| rbe-assembly | 938,886 | 2357 | 1992 | 128.45 | 125.80 |

Complete decks at about 240k equations are in [Which backend is fastest](#which-backend-is-fastest-by-model-class),
and the two largest decks under [CUDA fp64](#cuda-fp64). Why the cycle is built this way,
thread scaling, time outside the solver and verification are in
[A11](#a11-2026-11-06-cpu-pcg).

### CPU direct

No direct timings at today's defaults: every direct column in this file is CHOLMOD or
Accelerate, before the vendored LDLᵀ became the default. The direct numbers that exist are
in the [backend comparison](#which-backend-is-fastest-by-model-class) (2026-11-06),
[tube-chassis](#tube-chassis) (2026-11-04) and the physical decks of 2026-11-02
([A1](#a1-2026-11-02-first-amg-on-the-physical-decks) to [A4](#a4-2026-11-02-amg-engine-rewrite-and-factor-reuse)).

### Thermal and magnetic

Thermal and magnetic solves use the scalar hierarchy, which the structural changes from
2026-11-03 on didn't touch. Its smoother gained the certified bound on 2026-11-03, which
barely changes scalar fields. The latest GPU timings for the physical thermal deck and the
nonlinear motor are therefore the engine rewrite's of 2026-11-02
([A4](#a4-2026-11-02-amg-engine-rewrite-and-factor-reuse)). The latest iteration counts
are under [thermal-hex](#thermal-hex) and [magnetic classes](#magnetic-motor-and-magnetic-coil).

## Results by model class

`tools/pcg/amg_model_suite.py` generates each class at three mesh sizes and judges an AMG
setup by how iterations grow with refinement within a class. Tuning on one deck overfits.
Each section below describes the class, then lists its results in date order. Unless the
Backend column says otherwise, iterations and times are CUDA fp64, resident. The
"constant" and "rigid" rows of 2026-11-03 come in two kinds: "before bound", measured
first, and the rows after the certified smoother bound, which superseded them the same
day.

### solid-hex

A 4:1:1 CHEXA8 steel bar, clamped at one end with a shear load on the other. n = 17 / 26 /
40 cells across, 66k / 227k / 807k equations; also n = 65 (3.40M) and n = 70 (4.23M).

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 100000 / fail | |
| 11-03 | rigid, before bound | CUDA | 39 / 40 / 36 | iterate 0.5 s, complexity 2.4-2.5 |
| 11-03 | constant | CUDA | 407 / 617 / 949 | solver 5.5 s, plan 941 MiB |
| 11-03 | rigid | CUDA | 41 / 41 / 41 | solver 4.1 s, plan 1870 MiB |
| 11-04 | constant / rigid | CUDA | 949 / 41 | complete 19.14 / 18.03 s |
| 11-05 | drilling | CUDA | 41 | 11.74 ms/iter stored, 13.29 computed |
| 11-06 | drilling | CPU PCG | 28 | iterate 2.06 s |

- Rigid is flat with refinement (p = -0.25) and so barely notices spilling: at half its
  rows on the CPU it ties constant ([A7](#a7-2026-11-04-equal-budget-crossover-and-the-rigid-default)).
  On the GPU it repays its slower setup within the first solve ([Phases](#phases)).
- At 3.40M and 4.23M equations rigid stays flat (52 and 50 iterations) while constant
  grows (1534 and 1654), so rigid wins at 4.23M even with 49% of its rows on the CPU
  ([Large decks](#large-decks-at-the-cards-own-limit)).
- solid-hex-70 at the default budget, 2026-11-05: 210 to 67 ms/iter and 101.7 to 94.4 s
  complete with computed transfers; 2026-11-06: 45.9 s on CUDA and 63.3 s on CPU PCG after
  the work outside the solver ([CUDA fp64](#cuda-fp64)).
- solid-hex-26, 227k equations, 2026-11-06: CPU PCG 3.2 s, CUDA 2.5 s, CHOLMOD 10.9 s.
- CUDA mixed with constant was 10% slower than fp64 (21.08 s and 1648 iterations against
  19.14 s and 949), and 1.6% slower with rigid.
- The CPU thread-scaling and outside-the-solver measurements use solid-hex-40
  ([A11](#a11-2026-11-06-cpu-pcg)).

### solid-tet10

The same bar in CTETRA10, six tetrahedra per cell (Kuhn's split). n = 8 / 12 / 19, 55k /
180k / 694k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 6155 / 22693 | |
| 11-03 | rigid, before bound | CUDA | 63 / 60 / 57 | iterate 0.6 s, complexity 2.5-2.8 |
| 11-03 | constant | CUDA | 686 / 1019 / 2030 | solver 9.9 s, plan 865 MiB |
| 11-03 | rigid | CUDA | 69 / 68 / 67 | solver 5.9 s, plan 1881 MiB |
| 11-04 | constant / rigid | CUDA | | complete 15.44 / 11.59 s |
| 11-05 | drilling | CUDA | 67 | 9.83 ms/iter stored, 11.38 computed |
| 11-06 | drilling | CPU PCG | 44 | iterate 3.26 s |

- The smoother bound costs rigid up to 13% here. A tighter certified estimate took the
  largest level from 67 iterations to 59 but setup from 5.1 s to 11.2 s, so it wasn't
  adopted.
- Rigid wins at every equal budget, even with its hierarchy on the host.

### solid-hex20

The same bar in CHEXA20, added on 2026-11-06 (89894a5): n = 10 / 15 / 24, 55k / 179k /
706k equations. Its tip deflection matches the hex8 and tet10 classes and beam theory with
shear. No results are recorded in this file.

### solid-contrast

The CHEXA8 bar as a 10^6:1 stiffness checkerboard of a fixed pattern. n = 17 / 26 / 40,
66k / 227k / 807k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | fail / fail | |
| 11-03 | rigid, before bound | CUDA | 70 / 71 / 98 | iterate 0.9 s, complexity 2.8-2.9 |
| 11-03 | constant | CUDA | 596 / 889 / 1624 | solver 8.5 s, plan 919 MiB |
| 11-03 | rigid | CUDA | 70 / 71 / 98 | solver 6.2 s, plan 2085 MiB |
| 11-05 | drilling | CUDA | 98 | 9.50 ms/iter stored, 11.18 computed |
| 11-06 | drilling | CPU PCG | 59 | iterate 4.85 s |

### solid-thin

A thin plate meshed with two layers of flat hexahedra. n = 80 / 160 / 320, 58k / 232k /
924k equations. Only the in-plane size is refined, so the elements' aspect ratio improves
from 12.5 to 3.1 as the mesh refines, and iterations fall: this is not an h-refinement.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | fail / fail | |
| 11-03 | rigid, before bound | CUDA | 16873 / 4856 / 2820 | iterate 17 s, complexity 1.9-2.2 |
| 11-03 | constant | CUDA | fail / fail / fail | plan 832 MiB |
| 11-03 | rigid | CUDA | 17138 / 6106 / 3457 | solver 23.6 s, plan 1541 MiB |
| 11-05 | drilling | CUDA | 3457 | 6.06 ms/iter stored, 7.72 computed |
| 11-06 | drilling | CPU PCG | 2369 | iterate 143.35 s |

- This class showed that a plain direct solve isn't a safe reference: PCG was 5.8e-10 from
  an extended-precision answer and CHOLMOD 1.1e-6. The suite's reference is now a direct
  solve with `--refine` ([A6](#a6-2026-11-03-certified-smoother-bound-and-the-priority-0-baseline)).
- Its K is ill-conditioned enough that even an accurate solution has a relative residual
  of 8.9e-6 (rigid) or 9.0e-6 (CPU PCG), so the reference's own residual sets the floor of
  the 1e-6 limit.
- The smoother bound costs rigid 26% here.
- On CPU PCG at 58,320 equations it took 13,126 iterations in 44 s, the hardest deck found
  for that backend.

### shell-thin

A clamped 1 m square CQUAD4 steel plate, 1 mm thick (t/L = 0.001), under a uniform
transverse load. n = 100 / 200 / 400, 59k / 238k / 955k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 29598 / 58023 | |
| 11-03 | rigid, before bound | CUDA | 723 / 612 / 567 | iterate 2.0 s, complexity 2.7 |
| 11-03 | constant | CUDA | 39413 / 69161 / timeout | timed out at 150 s |
| 11-03 | rigid | CUDA | 722 / 612 / 567 | solver 3.0 s, plan 826 MiB |
| 11-04 | constant | CUDA | 100000, fails | 258 s, error 1.18e-8 against 1e-8 |
| 11-04 | rigid | CUDA | | complete 8.00 s resident, 24.80 s on the host |
| 11-05 | rigid | CUDA | 722 / 612 / 567 | complete 8.0 s |
| 11-05 | drilling | CUDA | 736 / 664 / 626 | complete 9.0 s; 3.86 ms/iter stored, 4.67 computed |
| 11-06 | drilling | CPU PCG | 407 | iterate 14.78 s |

- **Constant never solves it** on CUDA fp64 or Vulkan, at any budget: three runs each
  ended at 100,000 iterations with an estimated error of 1.18e-8. CUDA mixed, at its
  looser target, passes at 6.5e-7 in 50,000 iterations and 115 s against rigid's 7.8 s.
  This was the deciding failure against `constant` as a default.
- **Rigid fixed it, and drilling costs it a little.** Rigid took it from tens of
  thousands of iterations to about 600, flat with refinement. Drilling modes target
  in-plane (membrane) action and add 10% to 13% to the time of bending-dominated decks
  like this one ([A9](#a9-2026-11-05-drilling-modes)).
- **Direct wins at 238k equations** (2026-11-06): CHOLMOD 1.5 s, CUDA 1.9 s, CPU PCG
  5.0 s complete. At 400 to 600 iterations this class needs far more than thick shells
  or membranes (24 to 38, across both backends), and a flat 2D mesh is a favourable case
  for a direct factorization.
- With a fixed smoother weight of 4/3 instead of the certified estimate it takes 1133
  iterations instead of 723. The bound itself cost constant 19% to 33% here.

### shell-thick

The same plate 0.1 m thick (t/L = 0.1). n = 100 / 200 / 400, 59k / 238k / 955k
equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 145 / 243 | |
| 11-03 | rigid, before bound | CUDA | 30 / 31 / 35 | iterate 0.2 s, complexity 2.8 |
| 11-03 | constant | CUDA | 147 / 252 / 521 | solver 1.7 s, plan 445 MiB |
| 11-03 | rigid | CUDA | 30 / 31 / 35 | solver 1.3 s, plan 820 MiB |
| 11-05 | rigid | CUDA | 30 / 31 / 35 | complete 6.1 s |
| 11-05 | drilling | CUDA | 30 / 31 / 35 | complete 6.7 s; 6.20 ms/iter stored, 7.10 computed |
| 11-06 | drilling | CPU PCG | 24 | iterate 0.93 s |

### shell-membrane

A 1 mm square CQUAD4 sheet, 10 mm thick (t/L = 10), with ν = 0, in tension. This is the
deck behind the first AMG measurements: `plate262k.bdf` is this class at 1.58M equations.
n = 100 / 200 / 400, 61k / 241k / 962k equations; also n = 1258 (9.50M) and n = 1320
(10.46M).

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 202 / 353 | |
| 11-03 | rigid, before bound | CUDA | 634 / 1213 / 2167 | iterate 6.7 s, complexity 2.8 |
| 11-03 | constant | CUDA | 206 / 358 / 710 | solver 2.1 s, plan 460 MiB |
| 11-03 | rigid | CUDA | 634 / 1213 / 2167 | solver 7.8 s, plan 813 MiB |
| 11-04 | constant / rigid | CUDA | | complete 6.78 / 12.45 s resident; 6.76 / 38.50 s at rigid 50% |
| 11-05 | rigid | CUDA | 634 / 1213 / 2167 | complete 12.4 s |
| 11-05 | drilling | CUDA | 30 / 28 / 38 | complete 6.5 s; 5.88 ms/iter stored, 6.51 computed |
| 11-06 | drilling | CPU PCG | 27 | iterate 1.08 s |

At 9.50M equations (n = 1258), default budget:

| Date | Modes | Backend | Execution | Iterations | Complete s |
|---|---|---|---|---:|---:|
| 11-04 | constant | CUDA | resident | 2160 | 103.8 |
| 11-04 | rigid | CUDA | 98% of rows on the GPU | 4248 | 192.1 |
| 11-05 | drilling, stored transfers | CUDA | 8.08M rows on the CPU | 36 | 68.0 |
| 11-05 | drilling, computed transfers | CUDA | resident | 36 | 60.1 |
| 11-06 | drilling | CUDA | resident | 36 | 35.9 |
| 11-06 | drilling | CPU PCG | | 28 | 53.5 |

- **Rigid made this class worse, and drilling fixed it.** Constant had 202 / 353
  iterations; rigid had 634 / 1213 / 2167, growing at p = 0.84. On 2026-11-05 at n = 400:
  t/L made no difference, freezing bending still left 1658 iterations, and freezing the
  drilling rotation left 34 with the same answer. Drilling modes give the coarse levels
  that rotation, and iterations stay at 28 to 38 at every size.
- ν = 0 helps constant here. AMGCL's weak-coupling filter, which harms rotations, helps
  nearly decoupled fields: removing it (threshold 0) took constant from 120 / 199
  iterations to 459 / 833 at n = 48 / 96, worse than rigid's 331 / 625.
- plate262k (1.58M equations), 2026-11-03: constant 902 iterations in 3.43 s, rigid 2556
  in 12.27 s; solver 4.1 s against 14.0 s, plans 715 and 1292 MiB. Its scalar-era GPU
  history is under [physical decks](#physical-decks).
- With drilling modes the hierarchy plan grows 27% on this all-CQUAD4 deck (852 to
  1080 MB at 962k), and at 9.50M equations peak host memory goes from 16.0 to 19.2 GiB.
- At 10.46M equations (n = 1320, 2026-11-04): constant 130.0 s and 2702 iterations
  resident; rigid 493.6 s and 3825 iterations at 70% of its rows on the GPU.

### shell-cylinder-cd

A closed thin cylinder, pinched at one end, with its grids in a cylindrical displacement
frame. A ring held only radially at mid-length is a partial constraint in that frame, so
the solver eliminates it through MPCs. n = 72 / 144 / 288, 62k / 249k / 995k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 4258 / 5269 | |
| 11-03 | rigid, before bound | CUDA | 580 / 833 / 1451 | iterate 7.2 s, complexity 1.8 |
| 11-03 | constant | CUDA | 3751 / 5764 / 11460 | solver 49 s, plan 873 MiB |
| 11-03 | rigid | CUDA | 581 / 1159 / 1452 | solver 9.0 s, plan 1178 MiB |
| 11-05 | rigid | CUDA | 581 / 1159 / 1452 | complete 14.8 s |
| 11-05 | drilling | CUDA | 429 / 431 / 395 | complete 10.4 s; 5.69 ms/iter stored, 7.46 computed |
| 11-06 | drilling | CPU PCG | 220 | iterate 10.67 s |

The smoother bound took rigid's middle level from 833 to 1159 iterations (39%), while its
neighbours barely moved (580 to 581, 1451 to 1452). Grids' CD frames need no transform for
the modes, since the solver's equations are in basic axes whatever a grid's CD.

### shell-foundation

A CQUAD4 plate on grounded CELAS2 springs, so it has no rigid-body nullspace to speak of.
n = 100 / 200 / 400, 61k / 242k / 965k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 1969 / 7077 | |
| 11-03 | rigid, before bound | CUDA | 104 / 101 / 131 | iterate 0.5 s, complexity 2.7 |
| 11-03 | constant | CUDA | 1982 / 7671 / 6380 | solver 16 s, plan 453 MiB |
| 11-03 | rigid | CUDA | 106 / 100 / 130 | solver 1.7 s, plan 833 MiB |
| 11-05 | rigid | CUDA | 106 / 100 / 130 | complete 6.6 s |
| 11-05 | drilling | CUDA | 106 / 101 / 133 | complete 7.2 s; 4.37 ms/iter stored, 5.17 computed |
| 11-06 | drilling | CPU PCG | 87 | iterate 3.32 s |

### stiffened-panel

A 2 mm CQUAD4 skin with offset CBAR stringers and frames of a fixed pattern. n = 72 / 144 /
288, 63k / 251k / 999k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 100000 / fail | |
| 11-03 | rigid, before bound | CUDA | 309 / 644 / 1412 | iterate 5.4 s, complexity 3.0-3.7 |
| 11-03 | constant | CUDA | 100000 / fail / fail | plan 504 MiB |
| 11-03 | rigid | CUDA | 309 / 645 / 1413 | solver 6.7 s, plan 957 MiB |
| 11-05 | rigid | CUDA | 309 / 645 / 1413 | complete 11.6 s |
| 11-05 | drilling | CUDA | 350 / 643 / 1416 | complete 13.1 s; 4.41 ms/iter stored, 5.20 computed |
| 11-06 | drilling | CPU PCG | 756 | iterate 30.66 s |

- Iterations grow at p = 1.14, and drilling modes don't help: something else limits it.
- At 251k equations (2026-11-06): CUDA 2.2 s, CHOLMOD 2.7 s, CPU PCG 5.2 s complete.
- On CPU PCG, reordering rows breadth-first made it worse (408 iterations).

### cubic-lattice

A volume-filling rigid-jointed CBAR lattice between nearest neighbours, with no
diagonals and 1 m bays, under a lateral load carried by member bending. The parameter
grows the domain at a fixed bay length, so this measures size scaling, not h-refinement.
n = 21 / 33 / 52, 61k / 229k / 876k equations. It was named `space-frame` when measured,
and the stored results and the scripts under `benchmarks/pcg/` use that name. It is not
a space frame, whose triangulated members carry mostly axial load, so it isn't evidence
about those structures; see [tube-chassis](#tube-chassis) for that.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | 80 / 97 | |
| 11-03 | rigid, before bound | CUDA | 133 / 147 / 160 | iterate 0.5 s, complexity 7.5-8.0 |
| 11-03 | constant | CUDA | 79 / 97 / 115 | solver 0.7 s, plan 414 MiB |
| 11-03 | rigid | CUDA | 134 / 148 / 160 | solver 1.9 s, plan 927 MiB |
| 11-04 | constant / rigid | CUDA | | complete 4.66 / 5.92 s resident |
| 11-05 | drilling | CUDA | 160 | 3.22 ms/iter stored, 3.17 computed |
| 11-06 | drilling | CPU PCG | 115 | iterate 3.28 s |

Constant wins this class at every budget: rigid is 1.27x slower resident and 2.7x with its
hierarchy on the host. Its operator complexity of 7.5 to 8 is the highest of any class,
which is why the old memory estimate of four times the fine nonzeros could fall short.

### tube-chassis

`cubic-lattice` is not what a beam model usually looks like, so `tube-chassis` adds one:
a rigid-jointed, triangulated frame of 182 square and round tubes, with the proportions of
a Locost (wheelbase 88 in, 42 in wide, 12 in from floor to top rail) and a tube layout of
its own, since the book's coordinates are not published. It is not a replica: it has more
triangulation than the book's frame and double wishbones at the rear in place of a live
axle. 39 tubes (21%) lie on an axis, all of them cross-members, and joints have 2 to 9
tubes. Each corner is a rigid upright (RBE2) on six pinned links, one of them a 40 kN/m
spring. Wheel forces for braking into a corner over a bump are applied at the contact
patches, and three statically determinate supports stand in for the masses, so they cannot
stiffen the frame. The parameter is frame elements per metre of tube: 135 / 540 / 2170,
62k / 249k / 999k equations.

The model behaves physically. Reactions balance the wheel forces, and its torsional
stiffness at the frame is 6935 N m/deg, identical at 10, 20 and 80 elements per metre. That
is above the 2000 N m/deg or so reported for a book chassis and within the 4000 to 6000+
reported for stiffened ones, as builders' figures from varied test setups, which fits its
extra triangulation.

*Linux workstation, 2026-11-04 · CUDA fp64, resident, with the probes on; CPU direct is CHOLMOD · rigid · complete deck, from the suite*

| Equations | Elements per m | Element length | Direct s | Rigid s | Rigid iterations | Constant |
|---:|---:|---:|---:|---:|---:|---|
| 62k | 135 | 7.4 mm | 0.42 | 0.90 | 729 | fails, error 1.2e-2 |
| 249k | 540 | 1.9 mm | 1.35 | 3.12 | 1671 | fails, error 7.7e-3 |
| 999k | 2170 | 0.46 mm | 5.29 | 19.1 | 4624 | fails, error 1.6e-3 |

Rigid agrees with the refined direct solve to 1.6e-12 or better in displacement. Constant
is not defeated by the support or the springs: at 249k equations it still fails with stiff
links in place of the springs, with the rear pickups clamped as on a torsion rig and wheel
loads at the front only, and with both, where rigid takes 1531 to 1671 iterations.

At equal budgets at 999k equations, constant fails at every budget on all three backends,
including mixed's looser target, and times out with both on the host, so rigid meets the
criteria by default.

*Linux workstation, 2026-11-04 · 999k equations, forced budgets, no probes · rigid · complete deck, single runs*

| Backend | Resident | 90% | 75% | 50% | Host |
|---|---:|---:|---:|---:|---:|
| CUDA fp64 | 15.7 | 16.7 | 24.4 | 46.2 | 166.7 |
| Vulkan | 17.2 | 19.3 | 25.6 | 47.2 | 203.6 |
| Mixed (1e-6 target) | 12.5 | 12.5 (fp32) | 12.5 (fp32) | 42.7 | 154.4 |

Later results: 2026-11-05 drilling (the same hierarchy, no CQUAD4) 4624 iterations,
2.72 ms/iter stored and 3.35 computed; 2026-11-06 CPU PCG 2410 iterations, iterate 54.88 s.

Three limits apply. A real chassis model uses a few elements per tube, about 1000 to 10000
equations, which is below the 50000 where AMG starts, so it goes to a direct solve and none
of this applies to it. To reach AMG the class must divide tubes into elements far shorter
than their 25 mm width, which a CBAR does not need: one element already represents a tube
exactly, so refinement changes the system and not the answer. And a direct solve wins at
every size here, 3.6x over rigid at 999k equations, because chains of elements cause almost
no fill. A deck dominated by beams is better sent to `--backend=cpu`.

### rbe-assembly

Sixteen CHEXA8 blocks on a clamped CQUAD4 plate. Each block's base is an RBE2 spider to one
plate grid and its load an RBE3 from a reference grid, so the reduced system mixes 3- and
6-DOF grids and has dense rows. n = 64 / 128 / 192, 55k / 319k / 939k equations.

| Date | Modes | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | constant, before bound | CUDA | fail / fail | |
| 11-03 | rigid, before bound | CUDA | 1409 / 2616 / 4260 | iterate 29 s, complexity 2.2-2.6 |
| 11-03 | constant | CUDA | 19343 / 12880 / 29154 | solver 133 s, plan 923 MiB |
| 11-03 | rigid | CUDA | 1413 / 2614 / 4234 | solver 33 s, plan 1820 MiB |
| 11-04 | constant / rigid | CUDA | | complete 147.80 / 47.78 s resident; 147.71 / 182.49 s at rigid 50% |
| 11-05 | rigid | CUDA | 1413 / 2614 / 4234 | complete 47.5 s |
| 11-05 | drilling | CUDA | 826 / 1988 / 2186 | complete 33.8 s; 7.01 ms/iter stored, 8.48 computed |
| 11-06 | drilling | CPU PCG | 1992 | iterate 125.80 s |

- Iterations grow at p = 1.19 by the refinement parameter. Drilling modes help (the plate
  is CQUAD4), but it still takes thousands.
- Spilling hurts in proportion to iterations: at 4279 iterations, rigid goes from 3 times
  faster than constant resident to 24% slower at half its rows. Rigid's Vulkan run with
  its hierarchy on the host timed out at 300 s (CUDA 256 s), the only budget where rigid
  failed and constant solved.
- At 319k equations (2026-11-06): CHOLMOD 5.4 s, CUDA 7.1 s, CPU PCG 40.1 s complete.
- The plan grows only 3% with drilling modes, since the solids carry no extra columns.

### Rover decks

Realistic shell assemblies from the WebMesh editor: CQUAD4, RBE2, RBE3, CBUSH and CONM2,
with two subcases. The complete rover has 60,606 equations and the four-wheel rover
(`rover-static`) 68,730. Both are above the 50,000-equation AMG threshold but small enough
that budgets must be forced.

*Linux workstation, 2026-11-03 · per subcase · "before" is the previous binary, identical to `constant` before the smoother bound · iterate time from the solver log*

| Deck | Equations | Before: iterations | Rigid: iterations | Before: iterate s | Rigid: iterate s | Rigid complexity |
|---|---:|---:|---:|---:|---:|---:|
| Complete rover, CUDA | 60,606 | 6867 / 9041 | 331 / 332 | 1.82 / 2.39 | 0.119 / 0.119 | 2.5 |
| Complete rover, Vulkan | 60,606 | 6891 / 7432 | 331 / 332 | 2.77 / 3.03 | 0.191 / 0.172 | 2.5 |
| Four-wheel rover, CUDA | 68,730 | 2933 / 2930 | 398 / 411 | 0.80 / 0.80 | 0.150 / 0.153 | 2.6 |
| Four-wheel rover, Vulkan | 68,730 | 2933 / 2930 | 398 / 411 | 1.14 / 1.13 | 0.230 / 0.232 | 2.6 |

Rigid displacements of both subcases match CHOLMOD within the F06's printed precision,
7.9e-9 or better.

| Date | Modes | Backend | Complete rover | Four-wheel rover |
|---|---|---|---|---|
| 11-03 | constant | CUDA | 3749 iterations (mean), solver 2.0 s, 34 MiB | 3465 iterations, solver 2.0 s, 39 MiB |
| 11-03 | rigid | CUDA | 329 iterations, solver 0.44 s, 62 MiB | 404 iterations, solver 0.55 s, 70 MiB |
| 11-04 | constant / rigid | CUDA | complete 7.94 / 6.30 s resident | complete 8.02 / 6.59 s resident |
| 11-05 | rigid / drilling | CUDA | 330 / 379 iterations, complete 6.4 / 6.7 s | 398 / 390 iterations, complete 6.5 / 6.7 s |
| 11-06 | drilling | CUDA | | complete 1.8 s |
| 11-06 | drilling | CPU PCG | | complete 3.1 s (CHOLMOD 1.3 s) |

- Rigid meets the equal-budget criteria on both rovers and constant does not
  ([Realistic decks](#realistic-decks)).
- Most of a rover run used to be outside the solver: `MpcHandler::build` took 2.28 s per
  subcase, cut to 3 ms on 2026-11-06, and the CUDA run went from 6.5 s to 1.8 s.
- Gauss-Seidel lost on the rover on CPU PCG: 0.88 s against Jacobi's 0.75 s, with 229
  iterations against 390 at twice the time per iteration, probably because its numbering
  leaves few rows that can run at once.

### thermal-hex

CHEXA8 conduction across a 100:1 conductivity interface, with hot and cold ends, from
`tools/decks/pcg_cases.py`. n = 40 / 64 / 100, 66k / 266k / 1.0M equations. Thermal
solves always use the scalar hierarchy.

| Date | Configuration | Backend | Iterations | Finest-level time |
|---|---|---|---|---|
| 11-03 | scalar, before bound | CUDA | 122 / 200 / 308 | complexity 1.04-1.09 |
| 11-03 | scalar | CUDA | 117 / 197 / 283 | |
| 11-06 | scalar | CPU PCG | 239 | iterate 7.46 s |

- **The scalar hierarchy barely coarsens here.** It grows at p = 0.97 with operator
  complexity 1.04 to 1.09. On a uniform Q1 hexahedral Laplacian the off-diagonal ratios are
  0, 1/16 and 1/32, below `eps_strong = 0.08`, so nearly every coupling counts as weak and
  the coarse levels barely exist. A threshold of 0.04 took 65k equations from 126
  iterations to 22 on the host cycle. The membrane shows the threshold is class-dependent,
  so it needs the magnetic classes checked before it changes.
- At 266k equations (2026-11-06): CUDA 2.4 s, CPU PCG 3.5 s, CHOLMOD 10.8 s complete.

### magnetic-motor and magnetic-coil

`magnetic-motor` is a planar motor of quads at 50 A, n = 256 / 512 / 1024. `magnetic-coil`
is a tetrahedral coil, n = 32 / 40 / 48. Both use the scalar hierarchy.

| Date | Configuration | Backend | magnetic-motor, mean per solve | magnetic-coil, per solve |
|---|---|---|---|---|
| 11-03 | scalar, before bound | CUDA | 79 / 112 / 147 | 1991 / 2601 / 3273 |
| 11-03 | scalar | CUDA | 79 / 112 / 147 | 1990 / 2597 / 3253 |

On CPU PCG (2026-11-06) Gauss-Seidel won on the coil and tied on the motor; counts aren't
recorded.

### Physical decks

These were the first large decks, measured on 2026-11-02 under the scalar hierarchy, which
was then the only one:

| Deck | GRID nodes | Elements | Free equations |
|---|---:|---:|---:|
| Full radial magnetic motor | 218,579 | 436,258 CTRIA3 | 225,529 |
| Thermal conduction with internal heat generation | 226,981 | 216,000 CHEXA8 | 219,539 |
| Existing structural plate | 263,169 | 262,144 CQUAD4 | 1,575,936 |

The motor comes from `Magnetic_Validation/mesh_study.py` with `tri:0.225`: the full
12-slot, 14-pole machine, nonlinear steel B–H data, permanent magnets, 24 winding regions
and three phase circuits. The benchmark keeps the full geometry and materials, selecting
one rated zero-angle operating point from the generator's 78-position sweep. Phase
currents are 2.58819, 7.07107 and −9.65926 A. The existing `PARAM,AIRGAP,BAND` setting is
retained; its internal air-gap remeshing accounts for the equation count exceeding the
input GRID count. The first and tenth Newton tangent systems are replayed with their actual
assembled right-hand sides, and the complete nonlinear deck is also run.

The motor's individual direct tangent factorizations take 0.29–0.50 seconds, plus
approximately 25 ms per right-hand side. The complete nonlinear CPU analysis takes 16.72
seconds, including assembly, 11 Newton iterations, circuit responses and output.

The thermal case is a 60×60×60 physical conduction mesh with a 100:1 conductivity
interface, prescribed hot/cold faces and a localized 1000 W/m³ heat source crossing that
interface. It extends the repository's thermal generator. The structural case is the
existing `plate262k.bdf`, unchanged, which is `shell-membrane` at 1.58M equations. All
replay loads come from FE assembly; none use manufactured right-hand sides.

Latest results for each, all scalar hierarchy:

*Linux workstation, 2026-11-02 · after the engine rewrite (A4) · complete deck, single runs; CPU direct is CHOLMOD*

| Deck | CPU direct | CUDA resident | CUDA, 90% of rows | Mixed resident | Vulkan resident | Vulkan, 90% of rows |
|---|---:|---:|---:|---:|---:|---:|
| Thermal | 10.02 | 3.63 | 3.62 | 3.60 | 3.87 | 3.78 |
| Full nonlinear motor | 16.72 | 14.88 | 15.66 | 14.54 | 15.88 | 17.14 |
| Plate | 26.71 | 19.62 | 20.50 | 19.05 | 20.24 | 21.20 |

The plate's GPU replay went from 23.384 s on the first resident CUDA AMG to 6.479 s after
the first AMG changes, then 6.443 s to 4.294 s with the engine rewrite, at 872 iterations.
Under structural modes it is the plate262k row under [shell-membrane](#shell-membrane).
The whole sequence is in [A1](#a1-2026-11-02-first-amg-on-the-physical-decks) to
[A4](#a4-2026-11-02-amg-engine-rewrite-and-factor-reuse).

## Appendix: dated experiments

Every experiment as it was recorded, oldest first. Each opens with its status. The per-class
results above are drawn from these.

### A1. 2026-11-02: first AMG on the physical decks

**Status: superseded.** The first AMG for large systems, measured on the physical decks.
A2 to A4 replaced its spill path and engine, and structural decks have used structural
modes since 2026-11-03.

What changed:

- Large systems use diagonally equilibrated smoothed-aggregation multigrid instead of
  IC0/Jacobi alone. The AMGCL 1.5.0 dependency is pinned by a Meson wrap. The original fp64
  matrix and compensated refinement decide acceptance.
- Resident CUDA/Vulkan keep the hierarchy and Krylov operations on the GPU. Only the small
  coarse problem (at most 256 equations) is factored on the CPU; there is no full-system CPU
  direct fallback in these replay measurements.
- Spill mode retains a fixed fine-matrix row prefix on the GPU. Host rows run concurrently
  with the device product; the coarse hierarchy and vectors are in host RAM. Each V-cycle
  needs multiple fine products, so vectors can cross PCIe several times per PCG iteration.
  Matrix tiles are not repeatedly copied.
- Vulkan SpMV now assigns eight lanes per CSR row and sixteen rows per workgroup, with three
  reduction stages instead of six. This avoids wasting a whole 64-thread group on the
  motor's approximately eight entries per row.
- CUDA uses full CSR for these products, eliminating the separate transpose SpMV required
  by symmetric-lower storage. Small resident systems retain the previously optimized colored
  IC0 path.
- The optional energy-progress cutoff is disabled by default. It stopped some slowly
  converging magnetic solves prematurely; final acceptance is unchanged.

*Linux workstation, 2026-11-02 · replay · scalar AMG · seconds including setup, preconditioner construction, transfers, iterations and refinement; resident: median of three solves, no warmup; spill: single bounded runs*

| System | CPU direct | CUDA fp64 resident | CUDA mixed resident | Vulkan resident | CUDA fp64 spill | Vulkan spill |
|---|---:|---:|---:|---:|---:|---:|
| Thermal | 6.719 | 0.365 | 0.381 | 0.505 | 2.678 | 2.284 |
| Motor, first tangent | 0.543 | 0.409 | 0.438 | 0.740 | 2.812 | 3.021 |
| Motor, late tangent | 0.533 | 0.298 | 0.280 | 0.445 | 1.820 | 2.016 |
| Plate | 11.893 | 6.480 | 6.254 | 8.349 | 67.553 | 69.150 |

CPU direct medians are the retained three-solve baseline on the Linux workstation. All entries reach
the unchanged accuracy target. Mixed CUDA spill uses the same fp64 hybrid AMG path: thermal
2.386 s, first motor 2.863 s, late motor 1.859 s, plate 66.590 s. The resident mixed path
uses an fp32 preconditioner with an fp64 operator and reductions. Its speed relative to fp64
varies; it is not uniformly faster on this TITAN V.

Forced budgets are 16 MiB thermal, 8 MiB motor, 128 MiB plate. These exercise real row
partitioning and vector transfers over PCIe, but the decks themselves fit in the card's
physical 12 GiB. They are not measurements of exhausting physical VRAM or system RAM.
Driver/library allocations are outside the budget estimate. The full matrix, hierarchy and
work arrays must still fit in host RAM.

The CPU PCG of the time (incomplete Cholesky) took 1.862 s for thermal, 27.638/22.989 s for
the motor tangents, and timed out on the plate at the 75-second process limit.

**Profiles.** Before AMG, the plate CUDA profile spent 56.4% of GPU kernel time in
triangular solves, 21.8% in transpose SpMV, and 12.5% in normal SpMV. A sampled triangular
kernel had 12.5% active-warp occupancy and 71.16% of sustained DRAM throughput (80 blocks,
256 threads/block). These are kernel-level measurements, not whole-program utilization.
They support the utilization and memory diagnosis; the TITAN V's fp64 arithmetic rate was
not the missing fix. The large `cudaMemcpy` API time in that resident trace largely waited
for queued GPU work and should not be read as PCIe transfer time.

In the updated plate profile, 87.5% of kernel time is SpMV. A sampled fine-grid SpMV reaches
61.15% active-warp occupancy and 90.33% of sustained DRAM throughput. This is a different
kernel from the original triangular solve; the comparison reflects the algorithm change,
not a tuning of that triangular kernel.

On the profiled motor spill solve, actual CUDA host/device copies total 0.329 s for
4.085 GB, while the first-to-last-copy interval is 2.881 s. Vulkan GPU batches occupy
0.366 s in a 2.813 s activity interval, versus 0.368 s in 0.623 s when resident. Thus the
remaining spill gap is mostly outside GPU work and actual PCIe-copy duration, in the
host-side hierarchy/products and coordination. These are instrumented trace intervals, not
benchmark solve times or whole-program occupancy.

The initial plate resident CUDA implementation took 23.384 s; the updated median is
6.479 s. Vulkan and spill paths that previously failed or timed out now converge. Thermal
is a tradeoff: the previous specialized IC0/Jacobi resident times were 0.144 s CUDA and
0.269 s Vulkan, faster than AMG's 0.365/0.505 s. Thermal remains much faster than CPU
direct. A cheap adaptive preconditioner selection policy is still needed to preserve that
advantage.

On the forced-spill plate, setup is about 1.3 s but iterations/refinement take about 66 s
over 872 iterations. Better data placement alone has not closed the gap: iteration count
and repeated host-memory products dominate. Bounded experiments with a larger exact coarse
solve, graph reordering, stronger host smoothing, physical rigid-body modes and alternate
interpolation settings did not produce a sufficiently faster accurate replacement and were
not integrated.

**Complete decks.** All 18 GPU analyses pass, including parsing, assembly, all nonlinear
solves, postprocessing and output.

*Linux workstation, 2026-11-02 · complete deck, single runs, 240 s cap; CPU direct is the retained baseline*

| Deck | CPU direct | CUDA fp64 resident | CUDA fp64 spill | CUDA mixed resident | CUDA mixed spill | Vulkan resident | Vulkan spill |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thermal | 10.02 | 3.90 | 5.66 | 3.83 | 5.42 | 4.07 | 6.02 |
| Full nonlinear motor | 16.72 | 18.19 | 50.36 | 16.91 | 39.70 | 20.50 | 52.82 |
| Plate | 26.71 | 21.70 | 81.25 | 21.22 | 82.03 | 23.71 | 85.77 |

These use the CLI defaults: CUDA fp64 and Vulkan target 1e-8; experimental mixed CUDA
retains its 1e-6 default. The replay table above requests 1e-8 for every backend. No CLI
default was loosened.

All six motor outputs have identical geometry and element order to CPU direct, converge in
11 Newton iterations, and use no B–H extrapolation. Independent comparisons of magnetic
potential, B/H fields, probes, circuit linkages and inductances have maximum relative
difference 4.88e-12 across all datasets and modes. Torque differs by at most 3.38e-14
relative (CPU: 4.89736534 Nm). All-NaN open-winding quantities remain unavailable in both
outputs and are not counted as accuracy measurements.

**Tests.** The complete suite passes on the Mac. On the Linux workstation, unit, integration,
CLI/end-to-end, CUDA and Vulkan tests pass; the Python VTK output test is skipped because
its optional module is unavailable. New tests cover material-interface flux, equation units
differing by twelve orders of magnitude, both symmetric storage formats,
non-workgroup-multiple sizes, zero loads, and device budgets smaller than a vector. The
existing diagnostics test was updated because Vulkan's automatic large-system path now
selects fp64 AMG; no mathematical acceptance criterion was relaxed. Cppcheck's new AMG
backend-hook unused-function findings are false positives: the third-party template library
invokes those hooks, exercised by the mathematical tests. They have narrow inline
suppressions; a similar suppression marks the Vulkan coarse output as mutable because a
recorded GPU copy writes it. Final `ninja cppcheck` completes on both hosts with no errors
and no new unsuppressed findings (19 existing unused-function warnings on the Mac and 59 unique
existing remote warnings).

### A2. 2026-11-02: host-based row-residency sweep

**Status: superseded** by A3's device-owned spill. Solver code is unchanged from A1.

The same four physical matrices at 50%, 75% and 90% of fine-matrix rows on the GPU. All 108
solves (36 configurations, three repeats each) pass the unchanged 1e-8 target; maximum
independent relative infinity-norm solution error against CPU direct is 1.856e-09. Every
repeat reports the expected GPU/CPU row counts. Fractions are rounded down to whole rows.

*Linux workstation, 2026-11-02 · replay · scalar AMG, host hierarchy with a GPU row prefix · median seconds of three solves including setup, transfers, hierarchy building, iterations and refinement; no warmup*

| System | Backend | 50% GPU rows | 75% GPU rows | 90% GPU rows |
|---|---|---:|---:|---:|
| Thermal | CUDA fp64 | 1.573 | 1.036 | 0.768 |
| Thermal | CUDA mixed | 1.566 | 1.040 | 0.787 |
| Thermal | Vulkan | 1.711 | 1.153 | 0.961 |
| Motor, first tangent | CUDA fp64 | 2.383 | 1.841 | 2.178 |
| Motor, first tangent | CUDA mixed | 2.432 | 1.838 | 2.151 |
| Motor, first tangent | Vulkan | 3.176 | 2.108 | 2.533 |
| Motor, late tangent | CUDA fp64 | 1.565 | 1.205 | 1.189 |
| Motor, late tangent | CUDA mixed | 1.564 | 1.206 | 1.192 |
| Motor, late tangent | Vulkan | 1.745 | 1.417 | 1.441 |
| Plate | CUDA fp64 | 58.590 | 53.123 | 48.071 |
| Plate | CUDA mixed | 58.799 | 53.609 | 48.619 |
| Plate | Vulkan | 64.098 | 56.363 | 63.000 |

For the plate, moving from 50% to 90% reduces CUDA fp64 time by 18.0% and Vulkan time by
1.7%. Both still use 872 iterations at every fraction. Vulkan is fastest at 75%; its 90%
median is 11.8% slower than at 75%. The three Vulkan plate samples at 90% are
59.412–63.320 seconds, versus 56.214–56.894 seconds at 75%. Unlike the first motor tangent,
this slowdown does not come from additional iterations; this sweep does not identify its
cause. These spill times remain well above the retained 11.893-second CPU-direct and
6.480/8.349-second resident CUDA/Vulkan controls.

The byte budgets are computed from the actual full CSR after exact-zero removal, using the
original equation-order row prefix. They include that prefix's values, column indices and
row pointers, a complete input vector, a prefix output vector, and the selector's 64 KiB
reserve. They are not measurements of total device allocation or percentages of the card's
12 GiB.

| System | 50% budget (MiB) | 75% budget (MiB) | 90% budget (MiB) |
|---|---:|---:|---:|
| Thermal | 35.799 | 53.014 | 63.343 |
| Motor, both tangents | 12.614 | 17.812 | 21.247 |
| Plate | 217.063 | 319.299 | 381.075 |

The budget for `r` GPU rows is `12*nnz_prefix + 4*(r+1) + 8*(n+r) + 65536` bytes. Runtime
row-count verification guards against differences between this calculation and the actual
solver's sparsity/layout. Raw results also record the nonzero fraction, exact bytes,
individual samples, iterations, errors, file/binary hashes, peak host RSS and commands.

**More GPU rows do not guarantee fewer seconds.** The first motor tangent takes 440 CUDA
iterations at 75% but 524 at 90%, while keeping the same accuracy target. The late tangent
has little further gain above 75%. Changing the partition changes the floating-point
summation path; the recorded iteration counts distinguish this from a pure bandwidth
comparison.

These remain hybrid AMG solves: the coarse hierarchy and vector operations stay in host RAM
at all three fractions. A fully resident solve also moves those operations onto the GPU, so
the fully resident results are a different execution mode, not simply the 100% endpoint of
this sweep. Each fine product transfers the full input vector plus the GPU output prefix:
`8*(n+r)` bytes. Increasing resident rows reduces CPU matrix work but increases the
output-vector transfer; 90% residency does not mean only 10% of vector traffic crosses PCIe.
CUDA mixed uses the same fp64 hybrid path here; its resident fp32 preconditioner is not
used. Physical VRAM was not exhausted.

`ninja cppcheck` completes with no errors or new findings. The same 19 existing
unused-function warnings remain on the Mac. No solver code or mathematical acceptance criteria changed
for this sweep.

### A3. 2026-11-02: device-owned spill

**Status: superseded** by A4, which kept this design and sped it up.

Large CUDA/Vulkan spill solves keep PCG vectors, reductions, smoothing updates,
restriction/prolongation and the coarse AMG operators on the GPU. Only the small terminal
coarse factor/solve remains on the CPU. The fine matrix is partitioned after reserving this
working state. CPU rows download the unique input entries they reference and upload only
their output rows; the GPU prefix runs concurrently with the CPU product. Couplings across
the partition remain exact. Initial and refinement CG solves reuse one workspace with their
original tolerances, removing four duplicate full-size vectors.

All 176 replay solves pass: 108 row-controlled solves, 36 resident controls, 24 old-version
equal-budget controls and eight calibration solves. All use 1e-8 acceptance and independent
reference checks; the maximum relative infinity-norm solution error is 1.856e-9. No
tolerance was loosened.

*Linux workstation, 2026-11-02 · replay · scalar AMG · median seconds of three solves, no warmup, including setup, hierarchy construction, transfers and refinement*

| System | Backend | 50% GPU rows | 75% GPU rows | 90% GPU rows | Resident |
|---|---|---:|---:|---:|---:|
| Thermal | CUDA fp64 | 0.873 | 0.417 | 0.379 | 0.361 |
| Thermal | CUDA mixed | 0.884 | 0.410 | 0.378 | 0.381 |
| Thermal | Vulkan | 1.040 | 0.615 | 0.556 | 0.540 |
| Motor, first tangent | CUDA fp64 | 0.865 | 0.778 | 0.538 | 0.410 |
| Motor, first tangent | CUDA mixed | 0.866 | 0.781 | 0.539 | 0.406 |
| Motor, first tangent | Vulkan | 1.143 | 0.925 | 0.770 | 0.595 |
| Motor, late tangent | CUDA fp64 | 0.578 | 0.447 | 0.315 | 0.288 |
| Motor, late tangent | CUDA mixed | 0.578 | 0.444 | 0.322 | 0.277 |
| Motor, late tangent | Vulkan | 0.756 | 0.675 | 0.573 | 0.446 |
| Plate | CUDA fp64 | 28.719 | 15.817 | 7.896 | 6.416 |
| Plate | CUDA mixed | 28.717 | 15.761 | 7.882 | 6.126 |
| Plate | Vulkan | 31.215 | 17.237 | 9.341 | 8.169 |

At 90%, plate solve times are 7.896 s CUDA / 9.341 s Vulkan, compared with 48.071 / 63.000 s
in A2. Both are faster than the retained 11.893 s CPU-direct median. At 50%, substantial CPU
matrix work remains and both GPU paths are still slower than CPU direct. The plate keeps 872
iterations at all three fractions. Motor iteration counts can vary with the partition and
reduction order; individual counts are retained rather than assuming every timing change is
bandwidth alone.

**Matching row fractions does not match total GPU memory.** The new method reserves GPU
vectors and hierarchy storage before placing the fine matrix. The byte budgets below come
from the production planner; calibration is separate from the repeated timings. CUDA mixed
uses the same fp64 spill path and budgets as CUDA fp64. Its unbudgeted resident path retains
fp32 AMG.

| System | Backend | 50% budget (MiB) | 75% budget (MiB) | 90% budget (MiB) |
|---|---|---:|---:|---:|
| Thermal | CUDA fp64 | 57.362 | 73.112 | 82.561 |
| Thermal | Vulkan | 60.851 | 76.600 | 86.050 |
| Motor, first tangent | CUDA fp64 | 50.138 | 54.210 | 56.282 |
| Motor, first tangent | Vulkan | 54.231 | 58.303 | 60.375 |
| Motor, late tangent | CUDA fp64 | 50.472 | 54.543 | 56.616 |
| Motor, late tangent | Vulkan | 54.594 | 58.666 | 60.738 |
| Plate | CUDA fp64 | 569.570 | 659.799 | 714.020 |
| Plate | Vulkan | 598.083 | 688.312 | 742.533 |

The A2 executable was also rerun at each new 90% budget. With that budget it places 100% of
the fine rows on the GPU but retains host vectors and a host hierarchy. This isolates the
benefit of using the available budget for the rest of the solver:

| System | Backend | Old, same budget (s) | New, 90% rows (s) | Speedup |
|---|---|---:|---:|---:|
| Thermal | CUDA fp64 | 0.744 | 0.379 | 1.96× |
| Thermal | Vulkan | 0.931 | 0.556 | 1.67× |
| Motor, first tangent | CUDA fp64 | 2.100 | 0.538 | 3.90× |
| Motor, first tangent | Vulkan | 2.107 | 0.770 | 2.73× |
| Motor, late tangent | CUDA fp64 | 1.174 | 0.315 | 3.72× |
| Motor, late tangent | Vulkan | 1.377 | 0.573 | 2.40× |
| Plate | CUDA fp64 | 44.008 | 7.896 | 5.57× |
| Plate | Vulkan | 59.898 | 9.341 | 6.41× |

The budget accounts for solver arrays and a 64 KiB allowance; it is not a hard cap on
driver/context/library allocation. In the CUDA 90% plate trace, Nsight records a 722.11 MiB
peak of device/device-static allocations versus a 714.02 MiB solver budget. Those events
include existing library storage and temporary allocations but exclude driver/context memory
and pinned host RAM. Physical 12 GiB VRAM was not exhausted in these tests.

**Profiles.** Paired Nsight Systems traces of the plate compare the old and new CUDA paths
at the same 714.02 MiB solver budget. These are instrumented single runs, kept separate from
the timing medians:

| Measurement | Old, fine rows 100% | New, fine rows 90% |
|---|---:|---:|
| Host/device copy volume, including setup | 88.44 GB | 11.80 GB |
| Actual host/device copy duration | 6.781 s | 0.936 s |
| Sum of GPU kernel durations | 3.410 s | 4.737 s |
| First-to-last-kernel interval | 41.093 s | 7.481 s |

The new GPU performs more of the solve, and the long gaps between its work shrink.
Device-to-device copies are excluded from PCIe totals. API wait time is not counted as
transfer time. Sparse products across all AMG levels account for 88.9% of new CUDA kernel
time. One sampled fine-product kernel reaches 89.00% active-warp occupancy and 86.99%
sustained DRAM throughput; these are kernel counters, not whole-program utilization.

At 90%, the fine operator transfers 3.179 MB/product (239,772 input entries and 157,594
output rows), versus 23.954 MB in the earlier 90% path. Vulkan GPU batches occupy 6.440 s in
an 8.805 s first-to-last-batch interval. Input gathering uses the actual sparsity graph while
row ownership remains an original-equation-order prefix; no couplings are dropped or
approximated.

**Complete decks.** All 18 complete GPU analyses pass. Spill budgets are the measured 90%
budgets rounded up to integer MiB; the motor uses the larger budget of the two captured
tangents. Actual residency can vary with the hierarchy during other Newton steps.

*Linux workstation, 2026-11-02 · complete deck including parsing, assembly, nonlinear iteration and output, single runs; CPU direct is the retained baseline*

| Deck | CPU direct | CUDA resident | CUDA spill | Mixed resident | Mixed spill | Vulkan resident | Vulkan spill |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thermal | 10.02 | 3.84 | 3.92 | 3.80 | 3.77 | 3.99 | 4.04 |
| Full nonlinear motor | 16.72 | 18.21 | 18.81 | 16.73 | 17.31 | 20.46 | 22.75 |
| Plate | 26.71 | 21.58 | 23.00 | 21.45 | 23.10 | 24.15 | 25.55 |

All six motor outputs retain identical geometry, converge in 11 Newton iterations, and use no
B–H extrapolation. Independent field/circuit comparisons have maximum relative error
4.934e-12; torque differs by at most 3.011e-14. Unavailable all-NaN winding quantities are
checked for matching masks and excluded from numeric error maxima. Complete CLI runs keep
their existing defaults (1e-8 stable CUDA/Vulkan; 1e-6 experimental mixed); matrix replays
explicitly request 1e-8 for all three backends.

CUDA Compute Sanitizer memcheck reports zero errors on the first motor at 90% residency. All
28 PCG and 19 Vulkan tests pass on the Linux workstation. The added partition test checks
independently assembled interface fluxes, nonlocal couplings, exact budget selection and
descriptor limits. `ninja cppcheck` reports no errors on the Mac or on the Linux workstation. The Mac's
findings match the preceding 19 unused-function warnings; the Linux workstation reports 101 findings,
none in the new spill implementation. cuDSS source and behavior are unchanged.

**Limits.** If the GPU cannot hold the vectors and coarse hierarchy plus the exchange
workspace, the solver retains the host-based AMG fallback. Very small budgets still pass
correctness tests but do not receive the speedups above. The full matrix/hierarchy
construction and refinement must fit host RAM. This change does not add disk-backed assembly
or solving beyond system RAM.

### A4. 2026-11-02: AMG engine rewrite and factor reuse

**Status: current engine.** The device engines described here are today's. Its thermal and
motor numbers are the latest for the scalar hierarchy. Its plate numbers are superseded for
structural decks by the structural modes of A5 on.

Headline: the 1.58-million-equation plate solves in 4.29 s CUDA / 4.82 s Vulkan resident and
5.38 / 5.72 s with 90% of its fine-matrix rows on the GPU, against 6.44 / 8.28 s and
7.95 / 9.41 s before. Independent solution error stays below 1.86e-9 at the unchanged 1e-8
target. The complete nonlinear motor now runs faster than CPU direct on every GPU backend.

The hierarchy is still AMGCL 1.5.0's smoothed aggregation with SPAI-0 smoothing
(coarse_enough 256), but AMGCL now only builds it. Each backend runs its own V-cycle and CG:

- **Zero-guess cycle.** The first pre-smoothing step of every level starts from zero, so it
  is a diagonal scaling rather than a product: one fewer sparse product per level and cycle.
  Iterates match AMGCL's own amg + cg to rounding
  (`PcgAmgTest.ZeroGuessVcycleIsAmgclsPreconditioner`); iteration counts are unchanged.
- **CUDA.** All CG scalars stay in device memory, with deterministic fixed-grid reductions.
  Residual, smoothing and accumulation are fused into SpMV epilogues, with 4–32 lanes per row
  chosen from the average row length. One iteration is a captured CUDA graph, launched eight
  times per host poll when resident and once per iteration when spilling. CPU rows run in a
  captured host node on a side branch.
- **Vulkan.** Pre-recorded command buffers are replayed, with device-side CG state and
  specialised SpMV pipelines. Subgroup reduction is used where the device supports relative
  shuffles; otherwise shared memory. Pipelines are cached per context. Spill solves split the
  recording at each fine product so the CPU rows run between submissions.
- **Factor reuse.** `factor()` on the CUDA PCG, CUDA mixed and Vulkan backends (n ≥ 50,000)
  returns a factor that keeps the equilibrated matrix, hierarchy and device workspace across
  right-hand sides. `refactor()` with an unchanged pattern keeps the aggregates and transfer
  operators and recomputes only the Galerkin operators, smoothers and coarse inverse
  (AMGCL's rebuild). A new pattern, or a rebuilt hierarchy needing more than twice the
  iterations of its fresh build, builds again. The nonlinear motor builds once and rebuilds
  values for the other 11 tangents.
- **CUDA spill ordering.** The gather of CPU-row inputs runs before the fork to the CPU
  branch. As its own branch it waited for SMs behind the large prefix product, so the CPU
  rows effectively ran after that product instead of alongside it. On the plate at 90% this
  cut the CPU-callback gaps from 4.24 s to 2.19 s and the solve from 7.58 s to 5.50 s.
- **Refinement.** The compensated residual and ‖K‖∞ are evaluated row-parallel.
  Lower-triangular storage uses a transposed index built once per refinement. Every row is
  summed in the serial order, so results are bitwise identical; on the plate, 243 ms of
  serial work becomes about 130 ms.

*Linux workstation, 2026-11-02 · replay · scalar AMG · median seconds of three solves, affinity 0–7, eight threads, no warmup, setup and refinement included · arrows: commit f13d5cc → this change, same session*

Row fractions use the production planner's exact 50/75/90% budgets. The logged GPU/CPU split
of every repeat is checked against the target.

| System | Backend | 50% GPU rows | 75% GPU rows | 90% GPU rows | Resident |
|---|---|---:|---:|---:|---:|
| Thermal | CUDA fp64 | 0.880 → 0.609 | 0.417 → 0.265 | 0.377 → 0.193 | 0.360 → 0.192 |
| Thermal | CUDA mixed | | | | 0.402 → 0.180 |
| Thermal | Vulkan | 1.019 → 0.665 | 0.570 → 0.339 | 0.551 → 0.304 | 0.500 → 0.278 |
| Motor, first tangent | CUDA fp64 | 0.869 → 0.618 | 0.780 → 0.455 | 0.539 → 0.356 | 0.471 → 0.199 |
| Motor, first tangent | CUDA mixed | | | | 0.440 → 0.220 |
| Motor, first tangent | Vulkan | 1.136 → 0.698 | 0.937 → 0.567 | 0.781 → 0.485 | 0.603 → 0.359 |
| Motor, late tangent | CUDA fp64 | 0.568 → 0.414 | 0.464 → 0.307 | 0.317 → 0.207 | 0.287 → 0.145 |
| Motor, late tangent | CUDA mixed | | | | 0.296 → 0.132 |
| Motor, late tangent | Vulkan | 0.781 → 0.487 | 0.633 → 0.398 | 0.543 → 0.321 | 0.429 → 0.259 |
| Plate | CUDA fp64 | 28.816 → 20.916 | 15.801 → 11.236 | 7.945 → 5.385 | 6.443 → 4.294 |
| Plate | CUDA mixed | | | | 6.163 → 4.269 |
| Plate | Vulkan | 30.981 → 21.330 | 17.361 → 11.610 | 9.407 → 5.723 | 8.283 → 4.824 |

CUDA mixed spills through the fp64 engine, so its spill times are CUDA fp64's. The 50% plate
remains bound by the CPU rows: about 5.9 ms per product for 788k rows, close to host memory
bandwidth, plus 12.7 MB of transfers. The plate keeps 872 iterations (mixed resident: 1016).
All 72 timed configurations, old and new, pass the 1e-8 reference check; the maximum
reference error is 1.856e-9. The new code's fixed device state is the same for CUDA and
Vulkan, so their row budgets now coincide (plate 90%: 677.98 MiB).

Factor reuse on the late motor tangent (median of five runs):

| Backend | Solve, with setup | Factor solve | Same-pattern refactor + solve |
|---|---:|---:|---:|
| CUDA fp64 | 0.149 | 0.106 | 0.123 |
| Vulkan | 0.279 | 0.150 | 0.177 |

The refactored hierarchy is built from the first tangent's aggregates and needs 277
iterations, against 279 for a fresh one. Each further plate right-hand side takes 3.69 s
CUDA / 3.95 s Vulkan.

Measured and rejected (plate, CUDA resident, single runs; 4.44 s with the defaults):

| Variant | Time (s) |
|---|---:|
| Node block aggregation, block size 6 | 5.96 |
| Block 6 with a rigid-body near-nullspace | 14.80 |
| Block size 3 | 23.10 |
| Spectral radius estimate | 4.88 |
| eps_strong 0.02 | 9.66 |
| First inner tolerance 1e-10 | 4.58 |
| First inner tolerance 1e-12 | 4.37 |
| Correction tolerance 1e-2 | 5.04 |
| Correction tolerance 1e-4 | 5.28 |
| Blocking-sync poll wait while spilling, 90% | 5.53 (vs 5.50) |

Block size 2 failed coarse Cholesky. The 1e-12 first tolerance is within noise of 1e-8 and
was not adopted.

*Linux workstation, 2026-11-02 · complete deck, single runs; spill budgets are the new 90% budgets rounded up to whole MiB (78, 52 and 678) · arrows: A3's runs → this change*

| Deck | CPU direct | CUDA resident | CUDA spill | Mixed resident | Mixed spill | Vulkan resident | Vulkan spill |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thermal | 10.02 | 3.84 → 3.63 | 3.92 → 3.62 | 3.80 → 3.60 | 3.77 → 3.59 | 3.99 → 3.87 | 4.04 → 3.78 |
| Full nonlinear motor | 16.72 | 18.21 → 14.88 | 18.81 → 15.66 | 16.73 → 14.54 | 17.31 → 14.99 | 20.46 → 15.88 | 22.75 → 17.14 |
| Plate | 26.71 | 21.58 → 19.62 | 23.00 → 20.50 | 21.45 → 19.05 | 23.10 → 20.56 | 24.15 → 20.24 | 25.55 → 21.20 |

The six motor runs converge in 11 Newton iterations. Compared with CPU direct, their fields
and circuits have maximum relative error 2.357e-12, and torque differs by at most 3.065e-14.
All pass `tools/pcg/verify_pcg_motor_outputs.py` at 1e-8.

New tests cover the zero-guess cycle, same-pattern and changed-pattern refactor,
multi-column factor solves, and far-off-diagonal transposed entries in the parallel
residual. CUDA and Vulkan factor tests run resident, with about half the fine rows on the
CPU (13 MiB) and with the host-hierarchy fallback (1 MiB). `unit_tests` (680), `cuda_tests`
and `vulkan_tests` pass on the Linux workstation. Run concurrently with the GPU suites, `unit_tests`
exceeds meson's 60 s limit; alone it takes 37 s. The suite passes on the Mac. `ninja cppcheck`
reports no errors: 18 existing unused-function findings on the Mac, and 101 findings on the Linux
workstation, the same count as before this change. The Linux workstation's build also analyses the CUDA and
CHOLMOD code, which the Mac's Accelerate build compiles out. The earlier Vulkan AMG test's
8 MiB budget fell below the fixed device state and so tested the host fallback; it now uses
13 MiB.

### A5. 2026-11-03: structural modes and the model-class suite

**Status: superseded the same day by A6** for its numbers, which predate the certified
smoother bound; its p column also predates refinement-parameter exponents. The design it
introduced is current. Before this, every solve used the scalar configuration,
`--amg-modes=constant`, so all timings in A1 to A4 are `constant`.

Three changes were each necessary; none pays off alone:

- **A stable smoother.** SPAI-0 weights a_ii / sum a_ij^2 suit a scalar Laplacian, but on a
  system many small couplings keep the denominator small while lambda_max grows. On a
  hexahedral bar m lambda_max reached 2.9, above the limit of 2, so the smoother amplified
  high frequencies. The V-cycle was then indefinite (eigenvalues of M A down to -0.67), and
  CG needs it positive definite. The replacement is `l1_jacobi_weights()`, m_i = w / g_i with
  g_i = sum_j |a_ij|; see the certified bound in A6. Engines needed no change: they read a
  per-level diagonal.
- **Rigid-body modes on aggregates of whole grid points.** Modes come from the reduced index
  and grid positions, in basic axes (K is assembled in basic axes whatever the grid's CD),
  and K * mode vanishes on free-free models of every element family and RBE tested. AMGCL's
  block aggregation needs uniform blocks, which a partial SPC breaks, so `ModeAggregation`
  groups by the model's grids.
- **P smoothed with the whole matrix.** AMGCL's filter lumps weak couplings into the
  diagonal. That keeps the constant vector but not a rotation, because the lumped row gains
  sum a_ij (B_j - B_i), which grows with the lever arm. On the bar this alone took 79
  iterations to 33.

*Linux workstation, 2026-11-03 · CUDA fp64, resident · constant and rigid, before the smoother bound · iterate seconds; constant ran only the two coarsest levels, within 120 s each; p from the two finest rigid levels*

| Class | Equations | Constant iterations | Rigid iterations | p | Rigid iterate s | Rigid op. complexity |
|---|---|---:|---:|---:|---:|---:|
| solid-hex | 66k / 227k / 807k | 100000 / fail | 39 / 40 / 36 | -0.25 | 0.04 / 0.1 / 0.5 | 2.4-2.5 |
| solid-tet10 | 55k / 180k / 694k | 6155 / 22693 | 63 / 60 / 57 | -0.11 | 0.1 / 0.2 / 0.6 | 2.5-2.8 |
| solid-contrast (10^6:1) | 66k / 227k / 807k | fail / fail | 70 / 71 / 98 | 0.76 | 0.1 / 0.2 / 0.9 | 2.8-2.9 |
| solid-thin (flat hexahedra) | 58k / 232k / 924k | fail / fail | 16873 / 4856 / 2820 | -0.79 | 6.8 / 6.9 / 17 | 1.9-2.2 |
| shell-thin (t/L 0.001) | 59k / 238k / 955k | 29598 / 58023 | 723 / 612 / 567 | -0.11 | 0.2 / 0.5 / 2.0 | 2.7 |
| shell-thick (t/L 0.1) | 59k / 238k / 955k | 145 / 243 | 30 / 31 / 35 | 0.17 | 0.01 / 0.04 / 0.2 | 2.8 |
| shell-foundation | 61k / 242k / 965k | 1969 / 7077 | 104 / 101 / 131 | 0.38 | 0.03 / 0.1 / 0.5 | 2.7 |
| shell-cylinder-cd | 62k / 249k / 995k | 4258 / 5269 | 580 / 833 / 1451 | 0.80 | 0.2 / 1.1 / 7.2 | 1.8 |
| stiffened-panel | 63k / 251k / 999k | 100000 / fail | 309 / 644 / 1412 | 1.14 | 0.1 / 0.7 / 5.4 | 3.0-3.7 |
| rbe-assembly | 55k / 319k / 939k | fail / fail | 1409 / 2616 / 4260 | 0.90 | 0.5 / 5.6 / 29 | 2.2-2.6 |
| **shell-membrane (t/L 10)** | 61k / 241k / 962k | **202 / 353** | **634 / 1213 / 2167** | 0.84 | 0.2 / 1.1 / 6.7 | 2.8 |
| **cubic-lattice** | 61k / 229k / 876k | **80 / 97** | **133 / 147 / 160** | 0.19 | 0.04 / 0.1 / 0.5 | 7.5-8.0 |

**The last two rows regress** under rigid; see [shell-membrane](#shell-membrane) for the
cause, which drilling modes (A9) later fixed. The rover results of this day are under
[Rover decks](#rover-decks), and the scalar hierarchy's separate problem under
[thermal-hex](#thermal-hex).

**Device memory.** The hierarchy holds more, so fewer equations stay resident. At 8.49 GB of
usable TITAN V memory (planned bytes per equation at about 1M equations; the capacity is a
linear extrapolation):

| Class | Constant B/DOF | Rigid B/DOF | Rigid resident capacity |
|---|---:|---:|---:|
| Shells | 502 | 885-907 | about 9.5M DOF (17M with constant) |
| Cubic lattice | 495 | 1109 | about 7.7M DOF (17M with constant) |
| RBE assembly | not measured | 2032 | about 4.2M DOF |
| Solid hexahedra | not measured | 2416 | about 3.5M DOF |
| CTETRA10 | not measured | 2840 | about 3.0M DOF |

A 15.4M-equation stress deck would no longer be fully resident with rigid modes: it would
spill by default, and stays resident with `constant`.

### A6. 2026-11-03: certified smoother bound and the Priority 0 baseline

**Status: current** for the smoother and for the suite's acceptance checks. Its iteration
counts are current for every class without CQUAD4 grids. Shell classes have used drilling
modes since A9.

The script and manifest (commit, compiler flags and dependency versions, and the hashes of
the binary and the working-tree patch) are in `benchmarks/pcg/amg-baseline-20261103/`.
Per-run results with deck and matrix hashes, commands and budgets, the patch, the logs, the
full-precision solutions and the reference K and F stay in `~/pcg-perf/baseline-20261103/`
on the Linux workstation: the repository holds no binaries or test data. Timings are single runs, and
failures and timeouts are recorded as outcomes.

**A certified smoother bound, on every hierarchy.** A V(1,1) cycle with R = P', A_c = P'A P
of full rank, rho(M A) < 2 on every level and an SPD coarse solve is SPD, with the
eigenvalues of B A in (0, 1]. For SPD A and g_i = sum_j |a_ij|, rho(G^-1 A) <= 1, so any
diagonal M with m_i <= w / g_i has rho(M A) <= w. The bound `kAmgSmootherBound` is w = 1.9,
and the weights respect it for any matrix:

- Rigid: w = min(1.9, (4/3) / rho), with rho from the power iterations. They now only tune
  w, so a wrong estimate cannot break stability. The 2 x 2 matrix on which they report 0.5
  for a true 1 would otherwise give rho(M A) = 2.67.
- Constant: SPAI-0, limited to 1.9 / g_i. On a diagonally dominant row SPAI-0 is already
  below that, so scalar fields barely change.

Other rules were measured and not adopted. w = 4/3 (rho = 1, no estimate) costs about 50%
more iterations: shell-thin 723 to 1133, solid-hex 39 to 60. A limit of 1.98 gains almost
nothing over 1.9. A tighter certified estimate from the squared iteration matrix recovers
iterations but costs setup: on the largest CTETRA10 deck it took 67 iterations to 59 and
setup from 5.1 s to 11.2 s.

*Linux workstation, 2026-11-03 · CUDA fp64, resident · constant and rigid, before and after the bound · iterations per solve: the coarsest two levels before, all three now; "fail" means the iteration limit was reached*

| Class | Constant before | Constant now | Rigid before | Rigid now |
|---|---:|---:|---:|---:|
| solid-hex | 100000 / fail | 407 / 617 / 949 | 39 / 40 | 41 / 41 / 41 |
| solid-tet10 | 6155 / 22693 | 686 / 1019 / 2030 | 63 / 60 | 69 / 68 / 67 |
| solid-contrast | fail / fail | 596 / 889 / 1624 | 70 / 71 | 70 / 71 / 98 |
| solid-thin | fail / fail | fail / fail / fail | 16873 / 4856 | 17138 / 6106 / 3457 |
| shell-thin | 29598 / 58023 | 39413 / 69161 / timeout | 723 / 612 | 722 / 612 / 567 |
| shell-thick | 145 / 243 | 147 / 252 / 521 | 30 / 31 | 30 / 31 / 35 |
| shell-membrane | 202 / 353 | 206 / 358 / 710 | 634 / 1213 | 634 / 1213 / 2167 |
| shell-cylinder-cd | 4258 / 5269 | 3751 / 5764 / 11460 | 580 / 833 | 581 / 1159 / 1452 |
| shell-foundation | 1969 / 7077 | 1982 / 7671 / 6380 | 104 / 101 | 106 / 100 / 130 |
| stiffened-panel | 100000 / fail | 100000 / fail / fail | 309 / 644 | 309 / 645 / 1413 |
| cubic-lattice | 80 / 97 | 79 / 97 / 115 | 133 / 147 | 134 / 148 / 160 |
| rbe-assembly | fail / fail | 19343 / 12880 / 29154 | 1409 / 2616 | 1413 / 2614 / 4234 |
| Complete rover (mean of subcases) | 7954 | 3749 | 332 | 329 |
| Four-wheel rover (mean of subcases) | 2932 | 3465 | 404 | 404 |
| thermal-hex | 122 / 200 | 117 / 197 / 283 | | |
| magnetic-motor (mean per solve) | 79 / 112 | 79 / 112 / 147 | | |
| magnetic-coil (per solve) | 1991 / 2601 | 1990 / 2597 / 3253 | | |

The bound helps the scalar hierarchy far more than it costs: solids go from failing or tens
of thousands of iterations to hundreds or low thousands, at no memory cost. It costs
iterations where SPAI-0 was above the limit yet happened to work: shell-thin +19-33% and
the four-wheel rover +18%. On the rigid hierarchy the cost is up to 13% on CTETRA10 and 26%
on solid-thin, and 39% at one cylinder level, whose neighbours do not move (580 to 581
coarser, and 1451 to 1452 finer).

**Why `constant` is not robust.** It needs less memory and wins some classes, but it fails
solid-thin at every level and stiffened-panel above the coarsest, where it needs 100000
iterations, and shell-thin at 955k equations exceeded the 150 s limit.

*Linux workstation, 2026-11-03 · CUDA fp64, resident · constant and rigid, with the bound · solver seconds (setup plus iterations) and planned device memory, finest level of each class*

| Class | Equations | Constant s | Rigid s | Constant MiB | Rigid MiB |
|---|---:|---:|---:|---:|---:|
| solid-hex | 807k | 5.5 | 4.1 | 941 | 1870 |
| solid-tet10 | 694k | 9.9 | 5.9 | 865 | 1881 |
| solid-contrast | 807k | 8.5 | 6.2 | 919 | 2085 |
| solid-thin | 924k | fail | 23.6 | 832 | 1541 |
| shell-thin | 955k | timeout | 3.0 | - | 826 |
| shell-thick | 955k | 1.7 | 1.3 | 445 | 820 |
| shell-membrane | 962k | 2.1 | 7.8 | 460 | 813 |
| shell-membrane (plate262k) | 1.58M | 4.1 | 14.0 | 715 | 1292 |
| shell-cylinder-cd | 995k | 49 | 9.0 | 873 | 1178 |
| shell-foundation | 965k | 16 | 1.7 | 453 | 833 |
| stiffened-panel | 999k | fail | 6.7 | 504 | 957 |
| cubic-lattice | 876k | 0.7 | 1.9 | 414 | 927 |
| rbe-assembly | 939k | 133 | 33 | 923 | 1820 |
| Complete rover (both subcases) | 61k | 2.0 | 0.44 | 34 | 62 |
| Four-wheel rover (both subcases) | 69k | 2.0 | 0.55 | 39 | 70 |

Rigid solved all 39 structural runs; constant solved 33, failed 5 and timed out once. Rigid
is at worst 3.6 times slower than constant here and needs about twice the memory. These are
resident times; A7 compares the two under memory pressure.

**The applied cycle is tested, not only its parts.** `test_amg_vcycle.cpp` forms B
explicitly on small assembled systems, with and without modes, in basic, shifted, rotated
and millimetre coordinates: a partly constrained solid, a 10^6:1 material interface, a
partly constrained shell, offset stiffeners, a solid and shell coupled by RBE2 and RBE3, and
lines of bars, whose modes lose rank on an aggregate. It checks R = P', the Galerkin product,
SPD coarse operators, rho(M A) <= 1.9 on each level, B symmetric, and the eigenvalues of B A
in (0, 1]. Unbounded SPAI-0 fails these checks. Larger systems use bilinear-form probes.
`VIBESTRAN_AMG_PROBE=1` logs them, and the suite ran them on every hierarchy: all valid,
with relative asymmetry at most 1.1e-12 and ||E||_A at most 0.973. Three things are not
checked directly: the device cycles, which are tied to the host cycle by iteration count;
the fp32 cycle of the mixed hierarchy, which has only unit tests; and Vulkan and mixed
precision in this baseline, which also have only unit tests.

Rotating a deck can change iterations, by up to 2.1 times on lines of bars, because the
point graph uses each block's largest entry, which depends on the axes.

**Every hierarchy has a plan.** After it is built, against the memory free at that moment,
each hierarchy is planned from its exact storage as resident, fine-row spill or host. The
earlier estimate, four times the fine nonzeros, could skip this, and a cubic lattice's
matrix-plus-transfer complexity reaches 8. Across the 86 device runs, the memory measured
after the first solve was within +48 / -21 MiB of the plan, up to 2.1 GiB. The headroom is
now at least 256 MiB, because a fraction of free memory alone fails on a nearly full device:
with about 100 MiB reported free, 39 MiB allocations failed on the TITAN V. An allocation
probe before the buffers turns a race with another process into a change of plan. Starting a
device context takes about 300 MiB, so below that the backend does not start and says so.
The CUDA tests hold real device memory to force each transition. Vulkan plans the same way,
without the probe, and a failed buffer there is a reported error.

**Acceptance now means something.** `tools/pcg/amg_model_suite.py` requires complete matching
equations and reactions, an identical assembled K and F (by hash), finite values, and
explicit limits, separately for translations and rotations, on strain energy, on the
residual and on reactions. It exits nonzero when a required check fails.
`tools/pcg/test_amg_model_suite.py` feeds it wrong answers.

The first run of these checks failed solid-thin and stiffened-panel against a plain direct
solve. An extended-precision refinement showed the PCG solutions were right, 5.8e-10 and
4.8e-13 from the refined answer, and the direct solve wrong, by 1.1e-6 and 1.9e-8. Agreement
"to F06 precision" could not have shown this. The reference is now a direct solve with
`--refine`. Against it, every solved run at the coarsest levels agrees within the 1e-8
limit: at worst 1.7e-9 for constant and 4.3e-11 for rigid on displacements. On an
ill-conditioned K even an accurate solution has a large residual (8.9e-6 relative for rigid
on solid-thin), so the reference's own residual sets the floor of that limit.

Growth exponents now come from the refinement parameter, and classes that are not
h-refinement say so: cubic-lattice grows its domain at fixed bay length, and solid-thin's
aspect ratio improves as it refines. rbe-assembly's p is 1.19 by this measure.

### A7. 2026-11-04: equal-budget crossover and the rigid default

**Status: superseded for shell decks** by drilling modes (A9), and for spill behaviour by
computed transfers (A10). The `rigid`-against-`constant` verdicts stand. The tube-chassis
study of the same day is under [tube-chassis](#tube-chassis).

Rigid needs about twice the device memory, so resident times alone flatter it.
`tools/pcg/amg_budget_study.py` runs both methods at identical absolute budgets: both resident,
rigid at 90, 75 and 50% of its fine rows, rigid's fixed state not fitting, and neither
fitting. The scripts and manifest are in `benchmarks/pcg/amg-budget-20261104/`; every
sample, log, the patch and the binaries stay in `~/pcg-perf/budget-20261104/` on
the Linux workstation. `report` on those files reproduces the tables here.

Criteria, fixed before the measurements: a default must solve every class at every budget
where either method solves, and at equal budgets stay within 2x of the better method's
complete-deck time and 4x of its solver time. Budget conditions where neither solves within
the limit are reported and do not count.

All 498 runs, phase timings included, recorded the execution their budget predicted, once
the two tool defects noted below were corrected. Every solved complete deck agreed with its
class's first solved run to at most 8e-7 of the largest displacement, at the F06's printed
precision. Timeouts were 300 s, and 1200 s for the large decks.

#### About a million equations

*Linux workstation, 2026-11-04 · CUDA fp64 · constant and rigid, with the bound, stored transfers · complete-deck seconds, median of the samples; `n` is the number of samples behind the rigid cell, and a cell with no `n` is one run*

Constant stays resident in every column but the last, so its time is one state repeated.

| Class | Method | Both resident | Rigid 90% | Rigid 75% | Rigid 50% | Rigid on host | Both on host |
|---|---|---:|---:|---:|---:|---:|---:|
| solid-hex | constant | 19.14 | 19.08 | 19.08 | 19.15 | 19.15 | 94.40 |
| | rigid | 18.03 (n=6) | 18.07 | 18.56 | 19.17 (n=6) | 20.27 (n=6) | 20.32 |
| solid-tet10 | constant | 15.44 | 15.36 | 15.36 | 15.45 | 15.43 | 121.82 |
| | rigid | 11.59 (n=6) | 11.71 | 12.22 | 13.34 (n=6) | 15.20 (n=6) | 15.23 |
| shell-thin | constant | fails | fails | fails | fails | fails | timeout |
| | rigid | 8.00 (n=3) | 8.21 | 10.78 | 15.04 | 24.80 | 24.80 |
| rbe-assembly | constant | 147.80 | 147.80 | 147.77 | 147.71 | 147.80 | timeout |
| | rigid | 47.78 | 59.44 | 97.03 (n=4) | 182.49 (n=6) | 256.48 | 256.48 |
| shell-membrane | constant | 6.78 | 6.76 | 6.79 | 6.76 | 6.79 | 28.95 |
| | rigid | 12.45 (n=6) | 13.21 (n=6) | 22.60 | 38.50 (n=6) | 77.26 | 77.26 |
| cubic-lattice | constant | 4.66 | 4.64 | 4.61 | 4.68 | 4.61 | 7.68 |
| | rigid | 5.92 (n=6) | 5.92 (n=6) | 6.25 | 6.95 (n=6) | 12.25 | 12.25 |

Every pair's rigid / constant ratio of complete-deck time was within 2% of its cell's
median, so these verdicts do not rest on noise:

| Cell | Median | Verdict |
|---|---:|---|
| solid-hex both resident | 0.94 | rigid |
| solid-hex rigid 50% | 1.00 | tie |
| solid-hex rigid on host | 1.06 | constant |
| solid-tet10 both resident | 0.75 | rigid |
| solid-tet10 rigid 50% | 0.86 | rigid |
| solid-tet10 rigid on host | 0.98 | rigid |
| rbe-assembly rigid 75% | 0.66 | rigid |
| rbe-assembly rigid 50% | 1.24 | constant |
| shell-membrane both resident | 1.84 | constant |
| shell-membrane rigid 90% | 1.96 | constant |
| shell-membrane rigid 50% | 5.70 | constant |
| cubic-lattice both resident | 1.27 | constant |
| cubic-lattice rigid 90% | 1.28 | constant |
| cubic-lattice rigid 50% | 1.48 | constant |

Constant fails shell-thin deterministically: three runs at 100000 iterations and 258 s,
each ending with an estimated error of 1.18e-8 against the 1e-8 target.

Spilling costs in proportion to the iterations, since each one pays the gather and the host
product. At 41 iterations solid-hex barely notices losing half its rows; at 4279
rbe-assembly goes from 3 times faster than constant to 24% slower. Neither method meets the
criteria:

- Constant fails or times out on shell-thin at every budget and times out on rbe-assembly on
  the host. It is 3.1x slower on rbe-assembly when both are resident, and 4.6x and 8.0x
  slower on the solids when both are on the host. A6 adds solid-thin and stiffened-panel
  failures.
- Rigid solves every cell, but is up to 11.4x slower complete and 33x in the solver on
  shell-membrane, and 2.7x and 11.7x on cubic-lattice with its hierarchy on the host.

#### Realistic decks

The two rover shell assemblies are small enough that their budgets are forced. Rigid meets
the criteria on both and constant does not. These budgets are near one MiB of granularity,
so "50%" holds 55 and 54% of the rows.

*Linux workstation, 2026-11-04 · CUDA fp64 · constant and rigid · complete-deck seconds*

| Deck | Method | Both resident | Rigid 50% | Rigid on host | Both on host |
|---|---|---:|---:|---:|---:|
| rover-complete | constant | 7.94 | 7.93 | 7.95 | 24.00 |
| | rigid | 6.30 | 6.59 | 7.17 | 7.18 |
| | paired ratio | 0.79 | 0.83 | 0.90 | |
| rover-static | constant | 8.02 | 8.01 | 8.04 | 24.93 |
| | rigid | 6.59 | 7.10 | 7.83 | 7.76 |
| | paired ratio | 0.82 | 0.88 | 0.97, tie | |

#### Phases

*Linux workstation, 2026-11-04 · `pcg_benchmark --structural-deck`, CUDA fp64 · constant and rigid · seconds, n = 5*

The retained solve has a different right-hand side, and the refactor scales K to D K D,
which the unchanged rigid modes fit only approximately.

| Class | Budget | Method | Factor | First solve | Retained solve | Refactor | Refactored solve |
|---|---|---|---:|---:|---:|---:|---:|
| solid-hex | resident | constant | 1.01 | 4.57 | 6.85 | 0.66 | 4.56 |
| | | rigid | 3.91 | 0.48 | 0.54 | 2.74 | 0.49 |
| | rigid 50% | rigid | 3.94 | 1.62 | 1.72 | 2.69 | 1.62 |
| solid-tet10 | resident | constant | 1.15 | 8.60 | 7.95 | 0.74 | 7.51 |
| | | rigid | 5.45 | 0.67 | 0.73 | 4.25 | 0.66 |
| | rigid 50% | rigid | 5.54 | 2.36 | 2.52 | 4.22 | 2.35 |
| shell-membrane | resident | constant | 0.42 | 1.76 | 1.75 | 0.24 | 1.72 |
| | | rigid | 1.14 | 6.67 | 6.92 | 0.65 | 6.28 |
| | rigid 50% | rigid | 1.16 | 32.69 | 33.91 | 0.64 | 30.77 |
| cubic-lattice | resident | constant | 0.43 | 0.29 | 0.33 | 0.30 | 0.29 |
| | | rigid | 1.40 | 0.53 | 0.57 | 0.94 | 0.51 |
| | rigid 50% | rigid | 1.39 | 1.53 | 1.63 | 0.95 | 1.51 |

On the solids rigid repays its setup within the first solve when resident. At 50% of the
rows the first solve breaks even on solid-hex and still pays on solid-tet10, and every later
solve is about 3 to 13 times faster. A retained factor would widen this, but SOL 101 still
sets up again for each subcase.

#### Large decks at the card's own limit

*Linux workstation, 2026-11-04 · CUDA fp64, no forced budget: the backend's own limit, 80% of the memory the card reports free, 8181 to 8202 MiB with the desktop's 1.4 GiB in use · constant and rigid, stored transfers · two pairs, except one pair at shell-membrane 1320 · "49% spill" means 49% of the fine rows stay on the GPU*

Solid-hex 70 and shell-membrane 1320 were limited by host memory, since rigid's RSS
approaches the 26 GiB this study allows.

| Deck | Equations | Method | Execution | Complete s | Solver s | Iterations | Measured MiB | Peak VRAM | Peak RSS MiB |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| solid-hex 65 | 3.40M | constant | resident | 93.0 | 34.6 | 1534 | 4028 | 4352 | 12304 |
| | | rigid | resident | 78.2 | 19.1 | 52 | 8044 | 8368 | 16454 |
| solid-hex 70 | 4.23M | constant | resident | 119.0 | 46.1 | 1654 | 5048 | 5372 | 15282 |
| | | rigid | 49% spill | 105.2 | 31.7 | 50 | 8242 | 8566 | 20602 |
| shell-membrane 1258 | 9.50M | constant | resident | 103.8 | 59.1 | 2160 | 4778-4805 | 5101-5129 | 11033 |
| | | rigid | 98% spill | 192.1 | 146.9 | 4248 | 8224 | 8547 | 16056 |
| shell-membrane 1320 | 10.46M | constant | resident | 130.0 | 80.3 | 2702 | 5274 | 5598 | 12311 |
| | | rigid | 70% spill | 493.6 | 443.7 | 3825 | 8238 | 8562 | 17848 |

- The forced budgets predicted these runs. The crossover moves toward rigid with size on
  solids, because its iterations stay flat (41, 52, 50) while constant's grow (949, 1534,
  1654): 49% of the rows wins by 12% at 4.2M equations where 50% tied at 0.8M. Membrane
  does not improve: 3.8x at 70% of the rows.
- Peak VRAM was measured bytes plus 323 or 324 MiB in all 14 runs, from 3.9 to 8.0 GiB. That
  overhead is a constant, and no transient showed at 200 ms sampling. Measured bytes exceeded
  the plan by 17 to 70 MiB, at most 1.5%.
- Allocation never failed and the device never ran out: the 20% headroom keeps about 2 GiB in
  reserve. Nothing here tests the behavior at physical exhaustion.
- Host memory is a real limit: rigid uses 4.1 to 5.4 GiB more RSS than constant here.

#### Other backends

Screens on solid-hex, shell-thin, shell-membrane and rbe-assembly, with five pairs on both
resident and rigid 50% for solid-hex and shell-membrane.

*Linux workstation, 2026-11-04 · rigid / constant complete-deck ratio, paired where repeated*

| Cell | CUDA fp64 | Vulkan fp64 | CUDA mixed |
|---|---:|---:|---:|
| solid-hex both resident | 0.94 | 0.96 | 0.87 |
| solid-hex rigid 50% | 1.00 | 1.01 | 0.91 |
| shell-membrane both resident | 1.84 | 1.85 | 1.79 |
| shell-membrane rigid 50% | 5.70 | 5.61 | 6.18 |
| rbe-assembly both resident | 0.32 | 0.32 | 0.33 |
| rbe-assembly rigid 50% | 1.24 | 1.29 | 1.44 |

- Vulkan fp64 reproduces CUDA fp64, 3 to 9% slower with fine rows on the device. Rigid's host
  runs are 10 to 25% slower, so it times out on rbe-assembly on the host at 300 s (CUDA
  256 s). That is the only budget at which rigid fails where constant solves.
- Mixed accepts a solution at an estimated error of 1e-6 where fp64 asks for 1e-8, so its
  times are not at the same accuracy as the other two columns' and only its ratios compare.
  This changes one verdict. Constant's shell-thin, which fp64 misses at 1.18e-8, passes on
  mixed at 6.5e-7, in 50000 iterations and 115 s against rigid's 7.8 s at 6.0e-8: from
  failure to 14.8x slower.
- Mixed needs more device memory than fp64, not less, because the fp32 hierarchy adds to the
  fp64 fine operator refinement needs. Plans in MiB on solid-hex: constant 1366 against 941,
  rigid 1985 against 1870. Below the fp32 plan it uses fp64, so a constant mixed solve can be
  resident at budgets its fp32 hierarchy could not fit.
- At that looser target mixed is 8 to 14% faster than fp64 on rbe-assembly and shell-membrane
  and 2.5% faster with rigid on shell-thin. On solid-hex it is 10% slower with constant
  (21.08 s and 1648 iterations against 19.14 s and 949) and 1.6% slower with rigid, so fp32
  gives no general speedup here.

#### The decision

`rigid` became the structural default on 2026-11-04 (6a2aab0), by decision after these
results and not because it passed: neither method meets the criteria on the synthetic
classes. Constant does not solve shell-thin on CUDA fp64 or Vulkan and times out on
rbe-assembly with both on the host. Rigid's failures are slowness on shell-membrane and
cubic-lattice, apart from its Vulkan timeout on rbe-assembly with its fixed state on the host,
the one budget where it fails and constant solves. Rigid meets the criteria on both realistic
rover decks, and constant does not.

The costs are about twice the device memory, 4.1-5.4 GiB more host memory on the large decks,
and up to 11.4x complete-deck time on membrane-like decks under memory pressure.
`--amg-modes=constant` or `PARAM,AMGMODES,CONSTANT` selects the scalar hierarchy for such
decks. At the time nothing changed below 50000 equations, on the CPU backends (CPU PCG
was still incomplete Cholesky), or on Vulkan devices without fp64, which cannot use the
modes.

#### Limits of this study

- Clear-cut cells were not repeated, including constant's host failures and rigid's host
  runs on membrane, frame and rbe. The rbe-assembly 75% cell had 3 pairs and shell-thin both
  resident had 2.
- Phases exclude rbe-assembly, whose constant solves would pass the 300 s limit, and
  shell-thin, which constant does not solve.
- Mixed and Vulkan were not run on the large decks.
- Per-level A/P/R bytes in the results are CSR estimates from the logged nonzeros, not device
  measurements. Transfers are the logged vector bytes per SpMV.
- No selection policy exists yet, so no selection overhead was measured.

Two defects in the study tool itself gave false alarms and were corrected: a mixed solve's
plan needs a second run under its fp32 plan to find its fp64 plan, and a spilled run logs
the partition it chose rather than what staying resident would need. The first mixed attempt,
which stopped there, is kept in `cuda-pcg-mixed/first-attempt/`; `stage4.sh` replaces the
mixed part of `stage3.sh`.

Measuring phases also exposed that `factor()` ignored the near-nullspace on CUDA, mixed and
Vulkan, so a retained factor silently ran constant. Tests on each backend now check a factored
and refactored solve against the host's iteration count. Logs now flush each second, since a
run killed at its time limit otherwise left an empty log.

### A8. 2026-11-04: tube chassis

Moved to [tube-chassis](#tube-chassis), since it concerns that class alone.

### A9. 2026-11-05: drilling modes

**Status: current.** `drilling` has been the structural default since 2026-11-05 (c364f27),
by decision after these results, accepting their cost on bending-dominated decks.

`--amg-modes=drilling` (`PARAM,AMGMODES,DRILLING`) adds two columns to the rigid-body modes:
a uniform rotation about the shell normal, and one that alternates in sign between
neighbouring grids. A CQUAD4's membrane strain depends only on differences of drilling
rotation, and on a rectangle both patterns leave those strains at zero, so only the drilling
penalty resists them. An aggregate carries a column only where it isn't zero and isn't in the
span of the columns before it, so grids with no CQUAD4 pay nothing. A model with no CQUAD4
gets exactly the rigid-body modes. Neither column changes the solution, which refinement
accepts against the assembled stiffness. `--amg-modes=rigid` leaves the columns out.

Scripts are in `benchmarks/pcg/amg-drilling-20261105/`, and results and logs are in
`~/pcg-perf/drilling-20261105/` on the Linux workstation.

*Linux workstation, 2026-11-05 · CUDA fp64, no budget, stored transfers · rigid and drilling · iterations at the suite's three levels; complete-deck seconds at the largest, one run each, before the 2026-11-06 work outside the solver*

| Class | Equations | Rigid iterations | Drilling iterations | Rigid s | Drilling s |
|---|---|---|---|---:|---:|
| shell-membrane | 61k / 241k / 962k | 634 / 1213 / 2167 | **30 / 28 / 38** | 12.4 | **6.5** |
| shell-cylinder-cd | 62k / 249k / 995k | 581 / 1159 / 1452 | **429 / 431 / 395** | 14.8 | **10.4** |
| rbe-assembly | 55k / 319k / 939k | 1413 / 2614 / 4234 | **826 / 1988 / 2186** | 47.5 | **33.8** |
| stiffened-panel | 63k / 251k / 999k | **309** / 645 / **1413** | 350 / **643** / 1416 | **11.6** | 13.1 |
| shell-foundation | 61k / 242k / 965k | 106 / **100 / 130** | 106 / 101 / 133 | **6.6** | 7.2 |
| shell-thin | 59k / 238k / 955k | **722 / 612 / 567** | 736 / 664 / 626 | **8.0** | 9.0 |
| shell-thick | 59k / 238k / 955k | 30 / 31 / 35 | 30 / 31 / 35 | **6.1** | 6.7 |

The solid and beam classes have no CQUAD4, so both options run the same hierarchy. Every
class's coarsest level agrees with a refined direct solve.

Decks outside the suite, at about a million equations unless noted:

*Linux workstation, 2026-11-05 · CUDA fp64, no budget, stored transfers · rigid and drilling · complete deck, one run each*

| Deck | Rigid iterations | Drilling iterations | Rigid s | Drilling s |
|---|---:|---:|---:|---:|
| Sheet, elements randomly reversed, in-plane load | 1809 | **33** | 11.6 | **6.3** |
| Sheet, 5% of cells split into triangles, in-plane load | 1773 | **33** | 11.8 | **6.6** |
| Sheet, half quads and half triangles, in-plane load | 1347 | **45** | 12.2 | **8.5** |
| Sheet, 32x32 checkerboard of quads and triangles, in-plane load | 4597 | **392** | 22.0 | **9.9** |
| Sheet, 8x8 checkerboard of quads and triangles, in-plane load | 3640 | **1299** | 19.5 | **13.3** |
| Unstructured all-quad, in-plane load, 64k / 252k / 988k | 834 / 1799 / 3786 | **125 / 226 / 402** | 19.9 | **8.7** |
| Unstructured all-quad, transverse load | **363** | 467 | **7.8** | 9.0 |
| Unstructured quads and triangles, in-plane load, 227k / 902k | 1431 / 3511 | **361 / 1834** | 19.7 | **16.4** |
| Unstructured quads and triangles, transverse load | 383 | 384 | **9.6** | 11.0 |
| Unstructured triangles, in-plane load | 43 | 43 | 11.0 | 11.0 |
| Closed cylinder, axial load, 576 around (two-colourable) | 1993 | **498** | 17.2 | **10.8** |
| Closed cylinder, axial load, 577 around (not two-colourable) | 1987 | **495** | 17.3 | **10.8** |
| Rover complete, 61k | **330** | 379 | **6.4** | 6.7 |
| Rover four-wheel, 69k | 398 | **390** | **6.5** | 6.7 |

`shell-membrane` at 9.5M equations, under the planner's default budget, goes from 4248
iterations in 189 s to 36 in 69 s, with peak host memory from 16.0 to 19.2 GiB. The larger
hierarchy puts 7.78M fine rows on the CPU instead of 88k, and it is still faster.

What this shows:

- **Membrane action on regular meshes gains the most.** Iterations stay nearly flat with
  refinement there. On the unstructured all-quad mesh they fall about ninefold but still
  grow, so the two patterns don't capture everything on an irregular mesh.
- **Bending-dominated decks pay.** They get no gain and spend about 10-13% more time, with
  up to 29% more iterations on the unstructured all-quad deck.
- **Memory.** The hierarchy's plan grows 27% on an all-CQUAD4 deck (852 to 1080 MB on
  `shell-membrane` at 962k), and 3% on `rbe-assembly`, whose solids carry no extra columns.
- **Where triangles meet quads.** Neither pattern has a best set of grids. On the
  checkerboards, leaving the alternating column off grids that touch a triangle gives 432
  and 285 iterations against 1299 and 392. On the scattered and half decks it gives 232 and
  75 against 33 and 45. Both columns on every CQUAD4 grid is the simpler rule and beats
  rigid on all of them, so that is what's implemented.
- **It doesn't help `stiffened-panel`,** which is limited by something else.

### A10. 2026-11-05: computed transfers

**Status: current.** Planned automatically since c364f27. The per-class table is under
[Current results: CUDA fp64](#cuda-fp64).

A hierarchy with modes builds its finest transfer as `P = (I - M A) T`, where `T` is the
tentative prolongation from each patch of grids, `A` the fine matrix and `M` the smoother's
weights, and `R = P^T`. A device already holds `A` and `M`, so it can hold `T` instead of
`P` and `R`:

```text
restriction    y -= A (M y)        f_coarse = T^T y
prolongation   w = T e             x += w - M (A w)
```

This is the same preconditioner in less memory, for one more product with `A` each way.
Patches keep `T` as one dense block of values, a row per equation, stored once for `T` and
`T^T` and without column indices (`AmgTentative`). The AMGCL scalar hierarchy filters `A`
when it smooths, so it isn't of this form and keeps its stored transfers, which covers all
thermal and magnetic solves.

No option selects this. The plan takes the first of these that fits the device budget:

1. Everything resident with stored transfers, which is fastest.
2. Everything resident with computed transfers.
3. Computed transfers with a suffix of the fine rows on the CPU.
4. The host hierarchy.

Mixed precision tries the fp32 hierarchy with stored then computed transfers before that
list. The log reports the kind on the plan line, and `pcg_benchmark` as
`computed_transfers`. Only placement differs, so plans remain free to change with memory
without changing the method. A refactor smooths the finest `P` again, because a stored `P`
left with old values would be a different operator from one computed from the new `A`.

Scripts are in `benchmarks/pcg/amg-computed-transfers-20261105/`, results and logs in
`~/pcg-perf/implicit-20261105/` on the Linux workstation.

Where it matters is decks that used to spill:

*Linux workstation, 2026-11-05 · CUDA fp64, default budget · drilling · stored transfers before, computed now; complete deck before the 2026-11-06 work outside the solver*

| Deck | Equations | CPU rows | ms/iter | Iterate s | Complete deck s |
|---|---:|---:|---:|---:|---:|
| shell-membrane-1258 | 9,502,932 | 8.08M to 0 | 290 to 82 | 10.45 to 2.94 | 68.0 to 60.1 |
| solid-hex-70 | 4,234,440 | 2.18M to 0 | 210 to 67 | 10.50 to 3.35 | 101.7 to 94.4 |

With budgets for a share of the fine rows on the GPU, plan MiB and ms/iter:

| Deck | 100% | 90% | 75% | 50% |
|---|---:|---:|---:|---:|
| shell-membrane-1258 | 6236, 82 | 5971, 98 | 5573, 171 | 4910, 289 |
| solid-hex-70 | 6795, 67 | 6432, 87 | 5861, 170 | 4908, 312 |

The old plan couldn't reach 50% of the rows of shell-membrane-1258 on this card. On
solid-hex-70 it held 49% in 8242 MiB at 210 ms/iter; computed transfers at 50% are slower,
312 ms/iter, because five products reach the CPU rows per iteration instead of three, but
need 4908 MiB, below the 6268 MiB of the old plan's fixed state alone.

The one measured loss is a deck that only just spilled. shell-membrane-1258 with `rigid`
needed just 0.39M CPU rows with stored transfers, and computing them instead took it from
31.5 to 40.5 ms/iter and from 187 to 225 s for the deck, measured with the prototype.
Computing is preferred anyway, since keeping every row on the GPU gains far more on the decks
above.

Host memory rises by the patches, about 3% on these two decks (19.2 to 19.9 GiB and 20.6 to
21.2 GiB of peak RSS). Stored plans hold them too, since a refactor needs `T`.

Vulkan on the same card, in the same plan sizes: shell-membrane 5.51 to 6.08 ms/iter and
solid-hex 10.47 to 10.55 ms/iter, with the same iterations.

#### Kernel profile

*Linux workstation, 2026-11-05 · CUDA fp64, `nsys --cuda-graph-trace=node`, one iteration in the middle of a solve, computed transfers*

| Part of the iteration | shell-membrane-400, us | solid-hex-40, us |
|---|---:|---:|
| Five products with the fine `A` | 2883 (68%) | 6636 (76%) |
| Level 1 products | 443 (10%) | 1281 (15%) |
| `T` | 231 (5%) | 119 (1%) |
| `T^T` | 146 (3%) | 93 (1%) |
| Fine `M` scalings | 78 (2%) | 66 (1%) |
| CG vector operations | 181 (4%) | 154 (2%) |
| Everything else, coarser levels | 288 (7%) | 341 (4%) |
| Total | 4250 | 8690 |

With stored transfers the same iteration of shell-membrane-400 takes 3525 us, so the true
per-iteration cost there is +21%, not the +11% in the per-class table, whose ms/iter also
holds about 70 ms per solve outside the iterations, in refinement.

Nothing here was wasted. Between kernels the graph has gaps of 0.3-1.4 us, 14-17 us per
iteration. The fine product reads 12 bytes per nonzero at about 480 GB/s on the shell and
570 GB/s on the solid, against the card's rated 652 GB/s, so it is limited by memory
bandwidth and not by the kernel. `T^T` with 8, 16 or 32 threads per coarse equation takes
the same time to within noise. The new kernels hold no large share, and the product modes
they added cost the same as the old ones.

That bandwidth limit says where the rest of the time is: less to read per nonzero. A
measurement of the same product in other formats, on matrices from these hierarchies, is in
`~/pcg-perf/nnz-20261105/` on the Linux workstation and shows the gain depends on the level. Rows of a
coarse patch share one column list, so fp32 values with shared columns take about 37% of the
memory and 53% of the time of CSR on the unstructured and rover decks. On the fine `K`,
shared or 16-bit indices save 15-25% of the memory but at most 7% of the time on those decks.
The uniform synthetic meshes show much more, up to 29%, because their rows repeat one pattern
throughout, so they overstate what a real mesh would gain.

### A11. 2026-11-06: CPU PCG

**Status: current.** The per-class and cross-backend results are under
[Current results: CPU PCG](#cpu-pcg) and [Which backend is fastest](#which-backend-is-fastest-by-model-class).

`--backend=cpu-pcg` was Eigen's CG with incomplete Cholesky, which was slow because of its
iterations rather than its time per iteration, so threading it would not have helped. Since
2026-11-06 (08c4298) it is CG on K in fp64, preconditioned by the same AMG hierarchy as the
GPU backends through a cycle built for the CPU in `src/solver/amg_cpu.hpp`. Incomplete
Cholesky is gone.

Incomplete Cholesky, before the change, on the decks of the backend comparison (complete
deck, stopped at 240 s): shell-membrane-200 18.9 s, solid-hex-26 17.5 s, thermal-hex-64
5.1 s, rover-static 40.6 s, and timeouts on shell-thin-200, stiffened-panel-144 and
rbe-assembly-128.

Below the old 50000-equation threshold AMG was equal or better on all 18 decks tried, so
there is no size switch. Direct is often still the fastest at small sizes and on thin shells.

#### Why the cycle is built this way

**Bytes read.** This Ryzen 7 5700 saturates its memory at about 35-40 GB/s by 2-4 threads,
so threads help the kernels only as far as they read less.

*Linux workstation, 2026-11-06 · CPU PCG on solid-hex-40 · drilling · seconds*

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Complete deck s | 40.5 | 23.9 | 15.3 | 11.2 | 11.3 |
| Iterate s | 5.23 | 3.05 | 2.16 | 2.07 | 2.46 |

Past 8, the extra threads share the same cores; an earlier 16-thread run took 2.99 s to
iterate and 11.8 s in all. When measured, nothing capped the default, which is OpenMP's 16
unless `OMP_NUM_THREADS` is set. Since then `configure_threads` in `main.cpp` uses the
physical core count unless `OMP_NUM_THREADS` is set. Since iterations hardly change, the cycle runs entirely in
fp32 and stores one column list for consecutive rows with identical columns, which took about
30% off iterating before the change below. CG and the final accuracy check stay in fp64
against K. Rows share a list only when their columns really match: 1.8-2.0 rows per list on
hex and the rover, 1.02 on `shell-membrane-200`, where a uniform mesh cancels entries to
exact zero, and 1.0 on thermal decks, which have one equation per grid.

**Gauss-Seidel.** The GPU cycle smooths with weighted Jacobi, which updates every row from
the previous values, so that rows can run in any order at once. Gauss-Seidel uses each new
value as soon as it exists, and reduces error faster per sweep, but a CPU has few enough
threads to afford the ordering it needs. Here it is exact Gauss-Seidel in a thread-shareable
order: rows are split into 16 blocks of equal nonzeros; rows with no coupling to another
block's remaining rows go first, in parallel; the rest are coloured by block with at most 4
colours, each a stage; and what's left repeats with half the blocks. With M = D + L in that
order, M + M' - A = D is positive definite whatever the order is, so the symmetric sweep is a
valid preconditioner for CG, with eigenvalues of BA in (0, 1] and no weight to tune. A test
forms the cycle on small models to check this. An iteration costs more, 74 ms against 61 ms
on `solid-hex-40`, which the fewer iterations more than repay. The residual after a forward
sweep needs only the upper half of the product, which keeps that cost down. An earlier
hybrid, Gauss-Seidel inside a block and Jacobi between, lost the gain: 44-50 iterations on
hex against 29 for serial Gauss-Seidel and 41 for Jacobi.

Gauss-Seidel also won on the magnetic coil, tied on the motor, and lost on one deck found:
the rover took 0.88 s against 0.75 s, with 229 iterations against 390 at twice the time per
iteration, probably because its numbering leaves few rows that can run at once. Reordering
rows breadth-first gained little on most decks and made the panel worse (408 iterations), so
it was dropped. Flexible CG gained nothing either.

No deck tried has failed in a way that points to fp32, so there is no fp64 fallback. The
hardest found are `solid-thin` at 58320 equations, 13126 iterations in 44 s, and MYSTRAN's
`hemisphere with cutout 4e-4`, 33475 equations and about 11900 iterations in 22 s on the Mac,
where direct takes 0.5 s. Both reached their accuracy, though one CG run stops at 10000
iterations, so a harder deck would be rejected.

The solution doesn't depend on the thread count, bit for bit: blocks are fixed, and dot
products sum the blocks in a fixed order.

#### Time outside the solver

Assembly and recovery were most of a deck, on every backend.

*Linux workstation, 2026-11-06 · CPU PCG on solid-hex-40 · seconds per stage, before and after this change*

| Stage | Before, s | After, s |
|---|---:|---:|
| Assemble K | 1.33 | 0.69 |
| `build_csr` | 1.59 | 0.63 |
| Linear solve | 8.0 | 7.1 |
| `recover_results` | 4.03 | 0.57 |
| `recover_forces` | 4.59 | 0.71 |
| Complete deck | 20.9 | 11.2 |

- `build_csr` is a parallel stable counting sort, and `merge_from` moves each chunk's
  triplets rather than copying them.
- Element recovery and grid forces run in chunks of 512 elements and merge in chunk order, so
  results are in element order and the same to the bit whatever the thread count.
- `MpcHandler::build` factored a dense matrix of every kept row for each row whose pivot
  appeared in an earlier row, which is quartic in the rows, and took 2.28 s per subcase on
  the rover. Only the rows a new row can reach through shared pivot columns decide its rank,
  which took it to 3 ms. Judging a row's rank on its own block also fixes a defect: a stiff
  row with nothing in common could raise the rank threshold and move the dependent to the
  wrong term.
- Thermal assembly is threaded the same way, and a QVOL, QBDY1, QBDY2 or QVECT naming every
  element no longer searches the model for each.
- Assembly reserved space for every triplet in a builder it never used, about 12.6 GB of
  untouched address space on hex-70, which is gone.

The GPU backends gained the same: solid-hex-70 went from 94.4 s to 45.9 s,
shell-membrane-1258 from 60.1 s to 35.9 s and the rover from 6.5 s to 1.8 s.

#### Verification

- The model-class suite solved all 48 levels of 16 classes, and all 13 comparisons against a
  refined direct solve passed on the structural classes, the worst being a residual of
  9.0e-6 on solid-thin, whose limit is 1e-6 with a floor for its conditioning. The rest were
  2.9e-8 or less.
- All 23 e2e cases pass on `--backend=cpu-pcg`.
- On MYSTRAN's 573 validation decks, run on the Mac, AMG completes every deck direct does
  except two, and rejects those with an error. Both load a direction with no stiffness, so
  `K u = F` has no solution as the deck stands. `RBE3 26` loads grids held only by a CQUAD8,
  which is ignored as unsupported. Accelerate's direct solve leaves those rows at zero and
  warns, with a relative residual of 0.89, CHOLMOD on Linux stops with an error, and
  incomplete Cholesky returned a residual near 1e149. In `AUTOSPC reaction forces` a moment
  drives a rigid in-plane rotation, since `PARAM,K6ROT` is ignored. Direct warns and returns
  displacements of order 1e9 that differ between Mac and Linux, and incomplete Cholesky also
  fails. Validation records number 1656 failures against direct's 1648. Of the 8 extra, 5 are
  checks `RBE3 26` passed on direct, 1 is a reaction `AUTOSPC reaction forces` reports on
  direct, and 2 are shear forces of about 1e-15 against an expected zero. Failures on both
  differ only by noise near zero.
- Rows with no stiffness get a unit diagonal, and a singular coarsest level uses a
  pseudo-inverse, so a deck that only has unloaded singular directions still solves, on
  every AMG backend.

#### Limits

- Times are one run each, and rbe-assembly, solid-thin and tube-chassis still take thousands
  of iterations. Direct took 5.4 s against 40.1 s on `rbe-assembly-128`.
- Setup is now the largest part of a hex deck: on solid-hex-40 AMGCL's matrix products are
  about 20% of the run's CPU time and Eigen's QR about 10%. The cycle's own preparation is
  7.3 s on hex-70 and the fp64 hierarchy stays in memory during iterating, so there is room
  to cut both.

Scripts are in `benchmarks/pcg/cpu-pcg-20261106/`, and results stay in
`~/pcg-perf/cpucycle-20261106/` on the Linux workstation.

## Reproduction and retained results

The repository holds scripts, manifests and small JSON records; logs, matrices, decks and
full outputs stay on the Linux workstation.

| Experiment | In the repository | On the Linux workstation |
|---|---|---|
| A1, first AMG | [deck counts, generation commands and hashes](benchmarks/pcg/large-decks-20261102.json), [samples, failures and logs](benchmarks/pcg/titan-v-large-20261102.json), [motor comparisons](benchmarks/pcg/titan-v-large-motor-accuracy-20261102.json), [AMG record and profiles](benchmarks/pcg/titan-v-amg-20261102.json), [full motor verification](benchmarks/pcg/titan-v-amg-motor-accuracy-20261102.json) | `/tmp/vibestran-pcg-20261102/large`; plate input at `measurements/plate262k.bdf` in that checkout; baseline checkout `/tmp/vibestran-pcg-baseline-20261102` |
| A2, row residency | [sweep and controls](benchmarks/pcg/titan-v-row-residency-20261102.json) | |
| A3, device-owned spill | [replays, budgets, commands and analyses](benchmarks/pcg/titan-v-device-spill-20261102.json), [profiler counters and GPU tests](benchmarks/pcg/titan-v-device-spill-profile-20261102.json), [motor comparisons](benchmarks/pcg/titan-v-device-spill-motor-accuracy-20261102.json) | `/tmp/vibestran-pcg-20261102/large/device-spill-validation-20261102`; earlier executable under `baseline-row-residency/` |
| A4, engine rewrite | [samples, baselines, experiments, analyses and motor comparisons](benchmarks/pcg/titan-v-amg-engine-20261102.json) | |
| A5, model-class suite | `benchmarks/pcg/amg-model-suite-20261103.json` | |
| A6, smoother bound | `benchmarks/pcg/amg-baseline-20261103/` | `~/pcg-perf/baseline-20261103/` |
| A7, equal budgets | `benchmarks/pcg/amg-budget-20261104/` | `~/pcg-perf/budget-20261104/` |
| Tube chassis | `benchmarks/pcg/chassis-20261104/` | `~/pcg-perf/chassis-20261104/` |
| A9, drilling modes | `benchmarks/pcg/amg-drilling-20261105/` | `~/pcg-perf/drilling-20261105/` |
| A10, computed transfers | `benchmarks/pcg/amg-computed-transfers-20261105/` | `~/pcg-perf/implicit-20261105/`; format study `~/pcg-perf/nnz-20261105/` |
| A11, CPU PCG | `benchmarks/pcg/cpu-pcg-20261106/` | `~/pcg-perf/cpucycle-20261106/` |


### The model-class suite

On the Linux workstation:

```bash
python3 tools/pcg/amg_model_suite.py run --binary build/vibestran --work /tmp/amg-suite --results r.jsonl --modes rigid,constant --direct --require-solved rigid
python3 tools/pcg/amg_model_suite.py report r.jsonl
```

### Replays and complete decks of 2026-11-02

Generate the motor using the repository's Gmsh environment (measured with Gmsh 4.15.2), then
prepare the static operating point and thermal deck:

```sh
.venv/bin/python Magnetic_Validation/mesh_study.py decks build/pcg-large-cases --mesh tri:0.225
python3 tools/decks/large_pcg_cases.py \
  --motor build/pcg-large-cases/tri_0.225/motor.bdf --output build/pcg-large-cases
```

Build in `build` with `ninja` and `ninja pcg_benchmark`. On the Linux workstation, with the
CUDA/cuDSS library directories on `LD_LIBRARY_PATH`, capture physical systems and run the
bounded replay:

```sh
export OMP_NUM_THREADS=8
for name in thermal227k motor218k; do
  timeout 120s taskset -c 0-7 build/pcg_benchmark \
    --capture-deck build/pcg-large-cases/$name.bdf \
    --capture-prefix build/pcg-large-cases/$name
done
timeout 180s taskset -c 0-7 build/vibestran --backend=cpu \
  --dump-system=build/pcg-large-cases/plate plate262k.bdf build/pcg-large-cases/plate.f06
python3 tools/pcg/run_large_pcg_benchmarks.py --binary build/pcg_benchmark \
  --matrices build/pcg-large-cases --output build/pcg-large-results/screen \
  --backends cpu,cuda-pcg,cuda-pcg-mixed,vulkan --timeout 120
python3 tools/pcg/run_large_pcg_benchmarks.py --binary build/pcg_benchmark \
  --matrices build/pcg-large-cases --output build/pcg-large-results/repeated \
  --successful-from build/pcg-large-results/screen/updated-results.json \
  --backends cuda-pcg,cuda-pcg-mixed,vulkan --only resident --repeats 3 --timeout 120
```

The screening script returns nonzero if any configuration fails, while retaining every
result and continuing through the suite. For the baseline executable use
`--version baseline --backends cuda-pcg,vulkan`; its benchmark adapter must read the same
physical RHS/reference and map the original Vulkan headroom setting to the requested budget,
as in the preserved baseline checkout.

The row-residency sweep (A2):

```sh
OMP_NUM_THREADS=8 python3 tools/pcg/run_pcg_residency_benchmarks.py \
  --binary build/pcg_benchmark --matrices build/pcg-large-cases \
  --output build/pcg-large-results/row-residency --repeats 3 --timeout 300
```

Device-owned spill (A3):

```sh
OMP_NUM_THREADS=8 python3 tools/pcg/run_device_spill_benchmarks.py \
  --binary build/pcg_benchmark --matrices build/pcg-large-cases \
  --output build/pcg-large-results/device-spill --repeats 3 --timeout 300
```

Use `--baseline PATH` to include equal-budget controls from a preserved earlier executable.
`tools/pcg/run_large_pcg_analyses.py --spill-budgets FILE` accepts a JSON mapping from case to
backend to integer MiB for complete analyses. `tools/pcg/verify_pcg_motor_outputs.py` compares
HDF5 physics outputs with CPU direct. `build/pcg_benchmark --factor` and
`--refactor-from FILE` time factor reuse.

For complete-deck runs, use `build/vibestran --backend=BACKEND deck.bdf result.f06` under the
same affinity and timeout. Set `VIBESTRAN_PCG_DEVICE_MEMORY_MIB` to the case budget for spill
runs, and unset it for resident runs. The complete-deck sequence (240-second limit per
process):

```sh
OMP_NUM_THREADS=8 python3 tools/pcg/run_large_pcg_analyses.py \
  --binary build/vibestran --decks build/pcg-large-cases \
  --plate plate262k.bdf --output build/pcg-large-results/analyses
```
