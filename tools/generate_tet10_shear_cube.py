#!/usr/bin/env python3
"""A 1 m steel cube of CTETRA10s in uniform shear, for benchmarking large solves.

    generate_tet10_shear_cube.py OUT.bdf (--cells N | --elements E) [--tau PA]
        [--output op2|f06|none] [--stress]
    generate_tet10_shear_cube.py --check OUT.f06 --cells N [--tau PA]

The cube is split into N^3 cells, each cut into six tetrahedra along its main
diagonal (Kuhn's split), so there are 6 N^3 elements and (2N + 1)^3 grids.
Grid ids number the half-cell lattice x-fastest, so the grid at (x, y, z) =
(i, j, k) / (2N) is 1 + i + (2N + 1) (j + (2N + 1) k).

Load: a pure shear stress tau_xy = tau, applied as the consistent nodal loads
of a uniform traction on the four faces x = 0, x = 1, y = 0 and y = 1 (+y on
x = 1, -y on x = 0, +x on y = 1, -x on y = 0). On a six-node triangle a
uniform traction puts nothing on the corners and a third of the face force on
each midside grid. The z faces are free. The loads are self-equilibrated, and
the cube is held statically determinately (3-2-1):

    (0, 0, 0): T1 T2 T3    (1, 0, 0): T2 T3    (0, 1, 0): T3

Those supports pick the rigid rotation that turns pure shear into simple
shear, so the exact answer is u = (gamma y, 0, 0) with gamma = tau / G,
G = E / (2 (1 + nu)), every stress zero except tau_xy = tau, and SPC forces
zero. A quadratic tetrahedron reproduces a linear field exactly, so any
mesh's answer equals it to solver precision; --check compares an F06 against
it.

Size: 8M elements is N = 110 (7 986 000 elements, 10 793 861 grids, about
32.4M equations and 2.8e9 stiffness nonzeros); the stiffness of a Kuhn tet10
mesh has about 29 grids per row in the interior.
"""
import argparse
import math
import re
import sys
from pathlib import Path

E = 2.1e11
NU = 0.3

# The six tetrahedra of a cell, as paths of lattice steps from its (0,0,0)
# corner to its (1,1,1) corner; odd permutations swap two corners so every
# tetrahedron has a positive volume (the same split as amg_model_suite.py).
PATHS = [((1, 0, 0), (1, 1, 0)), ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)),
         ((1, 1, 0), (0, 1, 0)), ((0, 1, 1), (0, 0, 1)), ((1, 0, 1), (1, 0, 0))]
# CTETRA midside order: edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4.
EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
# A face of corners (a, b, c) has midsides on edges ab, bc and ca, by index into EDGES.
FACES = (((0, 1, 2), (0, 1, 2)), ((0, 1, 3), (0, 4, 3)), ((1, 2, 3), (1, 5, 4)), ((0, 2, 3), (2, 5, 3)))


def num(v):
    return f"{v:.12g}"


def tetrahedra():
    """Each tetrahedron's ten grids as half-lattice offsets (0..2) from its cell's first grid."""
    out = []
    for b, c in PATHS:
        corners = [(0, 0, 0), b, c, (1, 1, 1)]
        twice = [tuple(2 * x for x in p) for p in corners]
        mids = [tuple(corners[a][d] + corners[e][d] for d in range(3)) for a, e in EDGES]
        out.append(twice + mids)
    return out


def boundary_faces(tets):
    """Faces lying on a cell face of x or y: (tet, midside offsets, axis, side 0 or 2)."""
    out = []
    for t, grids in enumerate(tets):
        for corners, mids in FACES:
            for axis in (0, 1):
                values = {grids[c][axis] for c in corners}
                if len(values) == 1 and values <= {0, 2}:
                    out.append((t, [grids[4 + m] for m in mids], axis, values.pop()))
    return out


def write_deck(path, n, tau, output, stress):
    side = 2 * n + 1
    h = 1.0 / n

    def gid(i, j, k):
        return 1 + i + side * (j + side * k)

    tets = tetrahedra()
    deltas = [[o[0] + side * (o[1] + side * o[2]) for o in t] for t in tets]
    request = {"op2": "(PLOT)", "f06": "", "none": None}[output]
    lines = ["SOL 101", "CEND", "TITLE = TET10 CUBE IN UNIFORM SHEAR",
             f"SUBTITLE = N={n} CELLS PER SIDE, TAU={num(tau)} PA", "SPC = 1", "LOAD = 2"]
    if request is None:
        lines += ["DISPLACEMENT = NONE", "SPCFORCES = NONE"]
    else:
        lines += [f"DISPLACEMENT{request} = ALL", "SPCFORCES = ALL"]
        if stress:
            lines.append(f"STRESS{request} = ALL")
    lines += ["BEGIN BULK", f"MAT1,1,{num(E)},,{num(NU)}", "PSOLID,1,1"]
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")
        for k in range(side):
            z = num(k / (2 * n))
            out.write("".join(f"GRID,{gid(i, j, k)},,{num(i / (2 * n))},{num(j / (2 * n))},{z}\n"
                              for j in range(side) for i in range(side)))
        eid = 1
        for k in range(n):
            chunk = []
            for j in range(n):
                for i in range(n):
                    base = gid(2 * i, 2 * j, 2 * k)
                    for d in deltas:
                        g = [base + x for x in d]
                        chunk.append(f"CTETRA,{eid},1,{g[0]},{g[1]},{g[2]},{g[3]},{g[4]},{g[5]},+\n"
                                     f"+,{g[6]},{g[7]},{g[8]},{g[9]}\n")
                        eid += 1
            out.write("".join(chunk))

        # Consistent loads: a third of each boundary triangle's force (area h^2 / 2) on each midside.
        loads = {}
        share = tau * h * h / 6
        faces = boundary_faces(tets)
        for k in range(n):
            for j in range(n):
                for i in range(n):
                    cell = (i, j)
                    for t, mids, axis, s in faces:
                        if cell[axis] != (0 if s == 0 else n - 1):
                            continue
                        sign = 1.0 if s == 2 else -1.0
                        direction = 1 if axis == 0 else 0   # x faces carry +-y, y faces +-x
                        for o in mids:
                            g = gid(2 * i + o[0], 2 * j + o[1], 2 * k + o[2])
                            f = loads.setdefault(g, [0.0, 0.0])
                            f[direction] += sign * share
        out.write("".join(f"FORCE,2,{g},0,1.,{num(fx)},{num(fy)},0.\n"
                          for g, (fx, fy) in sorted(loads.items()) if fx or fy))
        out.write(f"SPC1,1,123,{gid(0, 0, 0)}\nSPC1,1,23,{gid(2 * n, 0, 0)}\nSPC1,1,3,{gid(0, 2 * n, 0)}\n")
        out.write("ENDDATA\n")
    return eid - 1, side ** 3, len(loads)


def check(f06, n, tau):
    """Compare an F06's displacements with u = (gamma y, 0, 0); returns the worst relative error."""
    side = 2 * n + 1
    gamma = tau / (E / (2 * (1 + NU)))
    worst, count = 0.0, 0
    # GRID, COORD SYS, T1 T2 T3 R1 R2 R3
    row = re.compile(r"^\s*(\d+)\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s*$")
    in_disp = False
    for line in Path(f06).read_text().splitlines():
        if "D I S P L A C E M E N T" in line:
            in_disp = True
            continue
        if in_disp and re.search(r"[A-Z] [A-Z] [A-Z]", line):
            in_disp = False
        m = row.match(line) if in_disp else None
        if not m:
            continue
        g = int(m.group(1)) - 1
        j = (g // side) % side
        exact = (gamma * j / (2 * n), 0.0, 0.0)
        got = [float(m.group(c)) for c in (2, 3, 4)]
        worst = max(worst, max(abs(a - b) for a, b in zip(got, exact)) / gamma)
        count += 1
    if count != side ** 3:
        sys.exit(f"{f06}: read {count} displacement rows, expected {side ** 3}")
    return worst, count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="deck to write, or the F06 to read with --check")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--cells", type=int, help="cells per side, N")
    size.add_argument("--elements", type=int, help="target element count; N = round((E / 6)^(1/3))")
    parser.add_argument("--tau", type=float, default=1e6, help="shear stress in Pa (default 1e6)")
    parser.add_argument("--output", choices=("op2", "f06", "none"), default="op2",
                        help="displacement and SPC force output (default op2)")
    parser.add_argument("--stress", action="store_true", help="also request element stresses")
    parser.add_argument("--check", action="store_true", help="check an F06 against the exact answer")
    args = parser.parse_args()
    n = args.cells if args.cells else max(1, round((args.elements / 6) ** (1 / 3)))
    if args.check:
        worst, count = check(args.path, n, args.tau)
        print(f"{count} grids, max |u - u_exact| / gamma = {worst:.3e}")
        sys.exit(0 if worst < 1e-6 else 1)
    elements, grids, loaded = write_deck(args.path, n, args.tau, args.output, args.stress)
    print(f"N={n}: {elements} CTETRA10, {grids} grids, {3 * grids - 6} equations, "
          f"{loaded} loaded grids -> {args.path}")


if __name__ == "__main__":
    main()
