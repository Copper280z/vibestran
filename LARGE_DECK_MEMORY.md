# Solving decks larger than memory allows today

Status (2026-11-29): assembly no longer limits the size of a
deck, the AMG setup holds a third less and is faster, and what limits a deck now is
measured. An 8M-element deck of linear tetrahedra solves on the 31 GB Linux workstation in
74 s and 19 GiB. The target, 8M CTETRA10s, does not: it needs a different finest level
(section 5, with a prototype's numbers). Decks that fit in memory today give the same
results to the bit and run 7 to 9% faster with `cpu-pcg`.

## 1. The target

`tools/generate_tet10_shear_cube.py --cells 110` writes a 1 m cube of 7 986 000
CTETRA10s in uniform shear: 10.8M grids, 32.4M equations, and a stiffness matrix of
2.8e9 nonzeros (1.42e9 in its lower triangle, 17 GB as CSR). Its exact answer is
u = (gamma y, 0, 0) at every mesh size, which `--check` compares an F06 with.

The machine is the 31 GB Ryzen 7 5700 with the 12 GB TITAN V. The matrix does not fit on
the card at any precision, so this is a job for `cpu-pcg`.

On `main`, `cpu-pcg` takes about 22.7 KB of memory per CTETRA10 (1.4, 3.7, 8.6 and
21.6 GiB at 48k, 162k, 384k and 998k elements). The largest cube that fits is about
1.2M elements, and 8M would need about 170 GB.

## 2. Where the memory goes

Measured at 384 000 elements (1.59M equations, `--cells 40`) from resident memory sampled
through the run and a heap profile (valgrind massif) of a smaller run, then scaled by 20.3
to 8M. GiB at 384k, GB at 8M.

| Held | 384k | 8M | When |
|---|---:|---:|---|
| Model as parsed | 0.3 | 4.3 | whole run |
| Freed by the parser but still resident | 0.5 | 11 | until trimmed |
| Element triplets and their sorted copy | 5.3 | 119 | assembly only, on `main` |
| K, lower triangle, fp64 | 0.76 | 16.6 | whole solve |
| AMG's equilibrated full copy of K, fp64 | 1.5 | 32.7 | whole solve |
| Fine transfers P and R, fp64 | 1.4 | 30.4 | from setup on |
| Coarser levels and their transfers, fp64 | 1.4 | 31 | from setup on |
| A P, the intermediate of the Galerkin product | 2.1 | 43 | setup only |
| The cycle's fp32 copy of every level | 2.0 | 42.6 | from setup on |
| Refinement's index of K by column | 0.5 | 11.3 | during refinement |
| Peak (during refinement) | 8.6 | 175 | |

Three things stand out.

- The AMG keeps the hierarchy twice: in fp64 as AMGCL built it, and in fp32 for the cycle.
- The first coarse operator has 64% of the fine matrix's nonzeros (operator complexity
  1.72). Smoothed aggregation in 3D couples every aggregate to about 114 others, and each
  coupling is a 6 x 6 block of rigid-body modes.
- K itself is 17 GB at 8M. With a second full copy in fp32 for Gauss-Seidel (11 GB of
  values), the fine level alone passes the machine's memory before any coarse level.

## 3. What is done

**Assembly by windows of rows** (`detail::assemble_element_csr`, commit 645fa2c). A model
whose triplets fit a quarter of physical memory is assembled as before. A larger one is
assembled a window of rows at a time: each window's triplets fit an eighth of memory, an
element is formed once for each window that holds one of its rows, and the windows' rows
are joined. The matrix is the same bit for bit, which the tests check on the builder and
on a mixed model with RBE2-tied parts at several window sizes and thread counts.
`VIBESTRAN_ASSEMBLY_MEMORY_MIB` sets the limits.

When a model is assembled by windows, freed heap memory is returned to the system
afterwards (`malloc_trim`): the parser frees several times what the model keeps, and glibc
holds on to it.

`cpu-pcg`, 8 pinned cores, against the binary from `main`; OP2 files identical in every
case:

| Cube | Binary | Seconds | Assembly peak GiB | Run peak GiB |
|---|---|---:|---:|---:|
| 48k | `main` | 3.15 | | |
| 48k | branch (one pass) | 3.18 | | |
| 384k | `main` | 28.88 | 6.2 | 8.6 |
| 384k | branch (one pass) | 28.84 | 6.2 | 8.6 |
| 384k | branch, forced to 2 GiB windows | 29.6 | 2.9 | 8.3 |
| 998k | `main` | 78.0 | 14.8 | 21.6 |
| 998k | branch (4 windows by default) | 79.2 | 6.4 | 21.6 |

The 48k and 384k times are medians of three alternating runs, and their differences are
inside the run-to-run variation of the solve. Windows cost 1.2 s at 998k elements (1.5%):
the first pass over the elements, elements formed for two windows, and the copy that
joins the windows.

The run peak barely moves because the solve is the peak at every size. That is what the
rest of this document is about.

**An AMG setup that holds less.** Three changes to how `cpu-pcg` builds and keeps its
hierarchy, none of which changes a value in it (`tests/unit/test_amg_products.cpp` compares
every product with the old code's, bit for bit, and the OP2 files below are identical).

- The Galerkin operator R (A P) is formed without all of A P (`amg_galerkin`). A row of
  A P is read by the coarse rows from the first to the last that R couples to it, so rows
  are formed in blocks as coarse rows first need them and freed after the last that does.
  On a mesh numbered with any locality only a few blocks are alive at once; with none,
  all are, as before, and nothing is computed twice either way.
- P = (I - M A) T is formed from A directly (`amg_smoothed_product`), not from a copy of A
  holding I - M A.
- A solve that is not kept for refactoring (`CpuPCGSolverBackend::solve`, which every
  SOL 101 subcase uses) releases each fp64 level as soon as the fp32 cycle has read it,
  and the equilibrated matrix's column indices, which conjugate gradients read through
  shared lists. `factor()` keeps everything, as it must to refactor.

Both products now also give the same values at any thread count. AMGCL switches to a
product that sums in another order above 16 threads.

The setup got faster as well, because the large arrays of the products and of the cycle
are no longer zeroed on one thread before the threads fill them (`UnsetVector`).

`cpu-pcg`, 8 pinned cores, before and after these three changes (both with assembly by
windows); medians of three alternating runs, OP2 files identical:

| Deck | Seconds | AMG setup s | Solve-phase peak GiB | While iterating GiB |
|---|---:|---:|---:|---:|
| 48k CTETRA10 | 3.15 to 2.88 | 1.67 to 1.43 | | |
| 384k CTETRA10 | 28.9 to 26.4 | 15.9 to 13.5 | 8.6 to 6.1 | 8.1 to 4.4 |
| 2.06M CTETRA4 | 19.8 to 18.4 | 8.6 to 7.3 | 6.2 to 5.0 | 5.6 to 3.1 |
| 7.99M CTETRA4 | 81.6 to 74.3 | 37 to 31 | 23.6 to 19.1 | 21.7 to 11.8 |

At 384k CTETRA10s and 2M CTETRA4s the run's peak is now the one-pass assembly (6.2 and
6.5 GiB), which gives way to windows when memory is short.

**An 8M-element deck runs on this machine**: the same cube in four-node tetrahedra
(`--linear --cells 110`, 4.1M equations), in 74.3 s and 19.1 GiB, assembled in 5 windows.
On `main` its triplets and their sorted copy would be 18.6 GiB beside the 8.5 GiB resident
after reading the deck, before the solve's 19; that was not run, so as not to push the
workstation into swap.

Also on the branch: the CUDA backends ported to cuDSS 0.8 (the workstation was upgraded
on 2026-11-20 and they no longer compiled), and the generator.

## 4. What the present method can still give up

These keep the algorithm and its results too. Where the memory of the 8M-element CTETRA4
solve is now, above the 4.6 GiB of the model and K:

| When | GiB | Held |
|---|---:|---|
| Hierarchy complete | 12.4 | K equilibrated 2.0, P and R of the finest level 3.5, the first coarse operator 4.3, the rest 2.5 |
| Cycle being built | 14.5 | the above, less what has been released, plus the fp32 copy of the level being read |
| Iterating | 7.2 | K equilibrated 1.4, its lists 0.2, the fp32 cycle 5.4, vectors 0.2 |

The first coarse operator of a linear-tetrahedron mesh has 2.1 times the nonzeros of K
(387M against 182M): each aggregate carries six rigid-body modes and couples to about 70
others, where a grid's three equations couple to about 15 grids.

| Change | Saves GiB at 8M CTETRA4 | Of |
|---|---:|---|
| Hand each level to the cycle as soon as the next operator exists, not once the hierarchy is complete | about 2 | the peak |
| Read a level into the cycle a block of rows at a time, without a renumbered copy | about 1 | the peak |
| Apply the finest P and R from T and A, as the GPU cycle does (`AmgTentative`); changes the cycle's rounding | about 1.8 | iterating, and 3.5 of the peak with the first row |
| Find refinement's rows of K by column without an 8-byte index per entry | 0.7 | refinement |

They do not reach 8M CTETRA10s, where K alone is 17 GB.

## 5. Proposal: a matrix-free quadratic level over the existing AMG

A quadratic tetrahedron's shape functions include the linear ones. So a CTETRA10 mesh has
a natural coarse level that needs no aggregation: the same mesh in linear tetrahedra on
its corner grids. The transfer P interpolates each midside grid from the two corners of
its edge, and the coarse operator P'KP is exactly the linear mesh's stiffness matrix. This
is p-multigrid, and it changes the memory in two ways.

- The coarse operator has 7% of the fine matrix's nonzeros, not 64%, and the existing AMG
  takes it from there as an ordinary 4.1M-equation problem.
- The fine level is only ever multiplied by a vector. A product can be formed element by
  element from the grids' coordinates, so K is never stored: the fine level costs a few
  vectors.

### 5.1 Convergence: prototype

`pmg_prototype.py` (scipy, on matrices dumped with `--dump-system`) runs conjugate
gradients on the shear cube with a two-level cycle: one smoothing step on the quadratic
level before and after an exact solve of the linear level. Iterations to a relative
residual of 1e-8:

| Cells per side | Equations | `cpu-pcg` today | l1-Jacobi | Chebyshev 2 | Chebyshev 3 |
|---:|---:|---:|---:|---:|---:|
| 6 | 6 585 | 33 | 27 | 20 | 18 |
| 10 | 27 777 | 34 | 27 | 20 | 17 |
| 14 | 73 161 | 37 | 27 | 20 | 17 |
| 18 | 151 953 | 38 | 27 | 20 | 17 |

The count does not grow with the mesh. l1-Jacobi is the smoother the GPU cycle already
uses, with the same weights; it takes three fine products an iteration, against five and
seven for Chebyshev of degree 2 and 3, so it is also the cheapest here (81 products, 100,
119).

In the solver the linear level would get one cycle of the existing AMG, not an exact
solve. With the coarse correction scaled down to stand for a cycle that leaves part of the
coarse error:

| Coarse error left by the cycle | Iterations at 14 cells | at 18 cells |
|---|---:|---:|
| none (exact solve) | 27 | 27 |
| 30% | 30 | 29 |
| 50% | 33 | 33 |
| 70% | 39 | 38 |

So about 30 to 40 iterations, three fine products each: roughly 100 to 120 products for a
solve, whatever the mesh size. The prototype is one deck with one load, on a mesh of
straight-edged elements with good shapes; the model-class suite has to confirm it.

A first implementation in the solver has since been measured on harder meshes, and the
proposal is not ready as it stands. Thin walls are not the difficulty: flat plates up to a
length of 400 thicknesses and a half cylinder of radius 50 thicknesses converge in fewer
iterations than `cpu-pcg`. Curved element edges on a slender part are. A coil of square
wire takes 2 to 4 times the iterations of the same mesh with straight edges once an
element spans 7 to 15 degrees of arc, and stops converging near 30, where `cpu-pcg` is
indifferent to the curvature. A rotation of the corner grids, interpolated to midside
grids that lie off their edges' chords, is not a rigid rotation, so the linear level
cannot represent the motions a slender part moves by. Elements stretched 10 to 1 do not
converge either. The transfer has to reproduce rigid rotations on curved edges, and the
smoother has to cope with stretched elements, before any of section 5.5 is built.

### 5.2 The fine product: benchmark

`tet10_matfree_bench.cpp` forms y = K x for the cube element by element: B'DBu at the same
four Gauss points `CTetra10::stiffness_matrix()` uses, with cells coloured so that threads
never add to the same grid and each grid's sum has a fixed order. It reproduces zero force
at interior grids for the exact shear field (2e-13 of the boundary force at 384k elements)
and is symmetric to 6e-14.

| Threads | ns per element | One product of the 8M-element mesh |
|---:|---:|---:|
| 1 | 255 | 2.04 s |
| 2 | 128 | 1.03 s |
| 4 | 66 | 0.53 s |
| 8 | 35 | 0.28 s |

On the workstation, pinned to its 8 cores. The first three rows are measured on 1.3M
elements; the last was also run on the 8M-element mesh itself (32.4M equations), which
took 0.281 s. It scales with the cores because it is arithmetic on a few vectors, not a
17 GB matrix read at the machine's 35 to 40 GB/s, which would take about half a second
were there room for it.

At 100 to 120 products a solve, the fine level costs about 30 s.

### 5.3 The coarse problem: measured at full size

The linear cube of the same 110 cells a side is the coarse problem of the 8M quadratic
deck, and it is an 8M-element deck that already runs:

| Cells a side | Elements | Equations | Seconds | CG iterations | Peak GiB |
|---:|---:|---:|---:|---:|---:|
| 40 | 384 000 | 206 757 | 3.5 | 29 | 1.1 |
| 70 | 2 058 000 | 1 073 727 | 18.4 | 33 | 6.5 |
| 110 | 7 986 000 | 4 102 887 | 74.3 | 37 | 19.1 |

`cpu-pcg` with these changes, 8 pinned cores. The 8M-element run reads the deck in 16 s,
checks it in 7 s, assembles in 6 s (5 windows), sets the AMG up in 31 s and iterates for
12 s. After assembly and the trim it holds 4.6 GiB (the model and K); the AMG adds
14.5 GiB at its peak and 7.2 while iterating, of which the fp32 cycle is 5.4.

So one cycle of this hierarchy, which is all the linear level needs each iteration, costs
about a third of a second, and its setup about 31 s.

### 5.4 Memory and time at 8M CTETRA10s

| Held | GiB |
|---|---:|
| Model | 4.0 |
| Fine level: connectivity, coordinates and equation numbers of the elements | 0.7 |
| Fine vectors: CG's five, the cycle's four, loads, weights and solution | about 3.3 |
| Linear-level K, until its AMG has read it | 1.0 |
| Its AMG at its peak (5.3) | 14.5 |
| Total at the peak | about 23.5 |
| Total while iterating: the cycle alone, 5.4, since the linear level is not iterated on | about 13.4 |

That fits the 27 GiB the workstation has free with its desktop running. The first two
rows of section 4's table would take about 3 GiB more off the peak.

Time, from the parts measured above: 30 s of fine products, 31 s of AMG setup, about 12 s
of coarse cycles, and reading, checking and assembling the larger deck: two to three
minutes for the solve of 32.4M equations.

### 5.5 What it would take

1. A fine-level operator in place of an assembled K for `cpu-pcg`: products from element
   kernels (CTETRA10 first, with the Jacobian at each Gauss point so curved elements
   work), the diagonal for the smoother, and every other element and constraint through
   an assembled remainder, so mixed models still run.
2. The transfer, from element topology: each midside grid of a quadratic solid that
   nothing else uses is interpolated from its edge's corners; every other equation is
   kept as it is. The coarse operator is assembled from the elements by windows (section
   3), each matrix restricted to its coarse equations.
3. The cycle: l1-Jacobi on the fine level around one cycle of the existing AMG on the
   coarse one, inside the fp64 CG and refinement that `cpu-pcg` already has, with the
   refinement residual formed by the same element kernels.
4. Judged like any AMG change: the model-class suite's solid-tet10 class by iteration
   growth, the exact answer of the shear cube, and a refined direct solve where one fits.
   CHEXA20 and CPENTA15 can follow with their own kernels.

It would be asked for explicitly (a backend name or an option), not chosen by the solver,
and decks that do not ask for it would run exactly as they do now.

### 5.6 Alternatives considered

- **Keep K, store only its lower triangle once, and smooth from that.** Fits only if K
  is also stored in 3 x 3 blocks (12 GB), the smoother becomes Jacobi or Chebyshev (a
  Gauss-Seidel sweep needs both triangles by row), the transfers are computed from T
  instead of stored, the model is compacted, and the first coarse level is made several
  times lighter by aggressive aggregation, which costs convergence. Even then about
  24 to 30 GB.
- **Round K to fp32 and recover accuracy by refinement.** Halves the fine level but makes
  CG run on a perturbed operator, which stops converging near cond(K) of 1e7. The reason
  `cpu-pcg` keeps K in fp64 is that it must not depend on that.

## 6. Reproduction

In `benchmarks/pcg/large-deck-memory-20261129/`: `pmg_prototype.py` and
`tet10_matfree_bench.cpp` (section 5; each says how to run it in its header), and
`rss_profile.py` and `rss_timeline.py`, which run a command and report its resident memory
by log line.

On the workstation: decks and logs in `~/pcg-perf/tet10-shear-20261129/` (`stage1*.sh`
for the assembly measurements, `massif/` for the heap profile, `pmg/` for the prototype's
matrices); binaries from `~/vibestran-tet10-bench` (`build-cpu` without CUDA, `build`
with), and `vibestran-base-cpu` is `main` at a8d1e24.
