"""Write CPENTA15 test decks on the unit cube, meshed with 2x2 squares in
x-y, each split into two triangles (alternating diagonals), extruded in two
layers along z.  Every grid off the boundary, corner or midside, is moved
randomly, so the interior elements are distorted with curved edges and
off-centre midside grids.

Usage: make_patch.py out.bdf [patch|pressure|gradient] [isop] [omit]
  patch     all boundary grids carry the displacement of the linear field
            u = 1e-3 (2x+y+z, x+2y+z, x+y+2z) / 2: the exact solution is that
            field and a constant stress
  pressure  rollers on x = 0, y = 0, z = 0; PLOAD4 100 on the top (z = 1)
            triangular faces, by G1 alone, and 40 on the x = 1 quadrilateral
            faces, by G1 and the opposite corner G3/G4: sigma_zz = -100,
            sigma_xx = -40, the rest zero
  gradient  the regular lattice under one shear-and-stretch map, so every
            element is affine, T = 20 + (30, -50, 80).x, statically
            determinate: the thermal strain is compatible, the stress zero
  isop      PSOLID ISOP field (blank = default, FULL)
  omit      leave out the midside grids of two interior edges
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # tools/
from common.bdf import num  # noqa: E402

rng = np.random.default_rng(20261016)
n, nz = 2, 2
h = 0.5  # quadratic-node spacing in x-y is 1/(2n), in z 1/(2nz)


def exact(p):
    x, y, z = p
    return 1e-3 * np.array([2 * x + y + z, x + 2 * y + z, x + y + 2 * z]) / 2


def build(omit=False, affine=False):
    # quadratic lattice (2n+1)^2 x (2nz+1)
    ids = {}
    pos = {}
    nid = 1
    for k in range(2 * nz + 1):
        for j in range(2 * n + 1):
            for i in range(2 * n + 1):
                p = np.array([i / (2 * n), j / (2 * n), k / (2 * nz)])
                ids[(i, j, k)] = nid
                pos[nid] = p
                nid += 1
    # diagonal midside grids are lattice points too (centres of each square)
    boundary = {g for (i, j, k), g in ids.items()
                if i in (0, 2 * n) or j in (0, 2 * n) or k in (0, 2 * nz)}
    if affine:
        A = np.array([[1.2, 0.3, 0.2], [-0.1, 0.9, 0.4], [0.25, 0.0, 1.1]])
        for g in pos:
            pos[g] = A @ pos[g]
    else:
        for g in pos:
            if g not in boundary:
                pos[g] = pos[g] + 0.06 * rng.uniform(-1, 1, 3)
    elems = []
    for k in range(nz):
        for j in range(n):
            for i in range(n):
                c = lambda a, b, kk: (2 * i + a, 2 * j + b, 2 * k + kk)
                quad = [c(0, 0, 0), c(2, 0, 0), c(2, 2, 0), c(0, 2, 0)]
                tris = [(0, 1, 2), (0, 2, 3)] if (i + j) % 2 == 0 else [(0, 1, 3), (1, 2, 3)]
                for t in tris:
                    bot = [quad[q] for q in t]
                    top = [(a, b, kk + 2) for a, b, kk in bot]
                    cor = bot + top
                    mid = lambda u, v: tuple((np.array(cor[u]) + np.array(cor[v])) // 2)
                    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)]
                    grid = [ids[x] for x in cor] + [ids[mid(u, v)] for u, v in edges]
                    elems.append(grid)
    omitted = set()
    if omit:
        # two interior edges: drop their midside grids from every element
        counts = {}
        for e in elems:
            for g in e[6:]:
                counts[g] = counts.get(g, 0) + 1
        interior = sorted(g for g, c in counts.items() if g not in boundary and c >= 3)
        omitted = set(interior[:2])
    return ids, pos, boundary, elems, omitted


def write(out, mode="patch", isop="", omit=False):
    ids, pos, boundary, elems, omitted = build(omit, affine=(mode == "gradient"))
    used = {g for e in elems for g in e} - omitted
    title = {"patch": "CPENTA15 curved distorted patch",
             "pressure": "CPENTA15 curved distorted block under PLOAD4",
             "gradient": "CPENTA15 affine block in a linear temperature field"}[mode]
    lines = ["SOL 101", "CEND", "DISPLACEMENT = ALL", "STRESS = ALL", "SPC = 1"]
    if mode == "pressure":
        lines.append("LOAD = 1")
    if mode == "gradient":
        lines.append("TEMPERATURE(LOAD) = 7")
    lines += [f"TITLE = {title}", "BEGIN BULK"]
    for g in sorted(used):
        x, y, z = pos[g]
        lines.append(f"GRID*   {g:16d}{'':16s}{x:16.10f}{y:16.10f}\n*       {z:16.10f}")
    for eid, e in enumerate(elems, 1):
        g = [0 if x in omitted else x for x in e]
        f = [str(v) if v else "" for v in g]
        lines.append("CPENTA," + f"{eid},1," + ",".join(f[:6]))
        lines.append("," + ",".join(f[6:14]))
        lines.append("," + f[14])
    lines.append(f"PSOLID,1,1,0,,,{isop}")
    if mode == "gradient":
        lines.append("MAT1,1,2.0e5,,0.3,,1.0e-5,0.0")
    else:
        lines.append("MAT1,1,2.0e5,,0.3")
    if mode == "patch":
        for g in sorted(used & boundary):
            u = exact(pos[g])
            for c in range(3):
                lines.append(f"SPC*    {1:16d}{g:16d}{c + 1:16d}{u[c]:16.9e}\n*")
    elif mode == "pressure":
        for c, comp in ((0, 1), (1, 2), (2, 3)):
            on = [g for g in sorted(used) if abs(pos[g][c]) < 1e-12]
            for g in on:
                lines.append(f"SPC1,1,{comp},{g}")
        for eid, e in enumerate(elems, 1):
            top = [g for g in e[3:6] if abs(pos[g][2] - 1) < 1e-12]
            if len(top) == 3:
                lines.append(f"PLOAD4,1,{eid},100.,,,,{e[3]}")
            # quadrilateral faces (corner pairs a, b on the bottom triangle)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                quad = [e[a], e[b], e[b + 3], e[a + 3]]
                if all(abs(pos[g][0] - 1) < 1e-12 for g in quad):
                    lines.append(f"PLOAD4,1,{eid},40.,,,,{quad[0]},{quad[2]}")
    else:
        for g in sorted(used):
            x, y, z = pos[g]
            lines.append(f"TEMP,7,{g},{num(20 + 30 * x - 50 * y + 80 * z)}")
        # 3-2-1 on the images of (0,0,0), (1,0,0) and (0,1,0)
        for (i, j, k), comp in (((0, 0, 0), "123"), ((2 * n, 0, 0), "23"), ((0, 2 * n, 0), "3")):
            lines.append(f"SPC1,1,{comp},{ids[(i, j, k)]}")
    lines.append("ENDDATA")
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "patch",
          sys.argv[3] if len(sys.argv) > 3 else "", len(sys.argv) > 4)
