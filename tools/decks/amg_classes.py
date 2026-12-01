#!/usr/bin/env python3
"""The AMG model classes: families of decks, each refined at three sizes.

Each class is a generator writing one deck at a refinement parameter n, which is
proportional to 1 / h unless the class's note says otherwise. tools/pcg/
amg_model_suite.py runs them; this script writes any of them on its own:

    python3 tools/decks/amg_classes.py list
    python3 tools/decks/amg_classes.py solid-hex 17 cantilever.bdf

Every listed level has at least 50000 equations. Standard library only.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from common.bdf import chunks, free_card, hexa_card, num  # noqa: E402
from decks.magnetic_3d import deck as magnetic_deck  # noqa: E402
from decks.magnetic_planar import planar_deck  # noqa: E402
from decks.pcg_cases import thermal_deck  # noqa: E402

STATIC_HEADER = "SOL 101\nCEND\nDISPLACEMENT = ALL\nSPCFORCES = ALL\nSPC = 1\nLOAD = 2\nBEGIN BULK\n"
STEEL = "MAT1,1,2.1+11,,0.3\n"


def spc1(out, comps, grids):
    for part in chunks(list(grids), 400):
        out.write(free_card(["SPC1", 1, comps], part))


def forces(out, grids, total, direction):
    """Equal nodal forces summing to total along direction, in basic axes."""
    grids = list(grids)
    each = num(total / len(grids))
    d = ",".join(num(v) for v in direction)
    out.write("".join(f"FORCE,2,{g},0,{each},{d}\n" for g in grids))


def hex_block(out, nx, ny, nz, size, origin=(0, 0, 0), first_grid=1, first_eid=1, pid=lambda i, j, k: 1):
    """A structured CHEXA8 block; returns its node(i, j, k) and next ids."""
    def node(i, j, k):
        return first_grid + i + (nx + 1) * (j + (ny + 1) * k)
    lines = []
    for k in range(nz + 1):
        z = num(origin[2] + size[2] * k / nz)
        for j in range(ny + 1):
            y = num(origin[1] + size[1] * j / ny)
            for i in range(nx + 1):
                lines.append(f"GRID,{node(i, j, k)},,{num(origin[0] + size[0] * i / nx)},{y},{z}\n")
        out.write("".join(lines))
        lines.clear()
    eid = first_eid
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                lines.append(hexa_card(eid, pid(i, j, k), [
                    node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
                    node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)]))
                eid += 1
        out.write("".join(lines))
        lines.clear()
    return node, node(nx, ny, nz) + 1, eid


def quad_sheet(out, nx, ny, point, first_grid=1, first_eid=1, pid=1, cd=None):
    """A structured CQUAD4 sheet over point(i, j) -> (x, y, z), j rows of nx+1."""
    def node(i, j):
        return first_grid + i + (nx + 1) * j
    suffix = f",{cd}" if cd else ""
    lines = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y, z = point(i, j)
            lines.append(f"GRID,{node(i, j)},,{num(x)},{num(y)},{num(z)}{suffix}\n")
        out.write("".join(lines))
        lines.clear()
    eid = first_eid
    for j in range(ny):
        for i in range(nx):
            lines.append(f"CQUAD4,{eid},{pid},{node(i, j)},{node(i + 1, j)},{node(i + 1, j + 1)},{node(i, j + 1)}\n")
            eid += 1
        out.write("".join(lines))
        lines.clear()
    return node, eid


def solid_cantilever(out, n):
    """A 4:1:1 CHEXA8 bar clamped at one end with a shear load on the other."""
    out.write(STATIC_HEADER + STEEL + "PSOLID,1,1\n")
    node, _, _ = hex_block(out, 4 * n, n, n, (4, 1, 1))
    spc1(out, 123, (node(0, j, k) for k in range(n + 1) for j in range(n + 1)))
    forces(out, (node(4 * n, j, k) for k in range(n + 1) for j in range(n + 1)), 1e6, (0, 0, -1))
    out.write("ENDDATA\n")


def solid_tet10(out, n):
    """The same bar in CTETRA10: six tetrahedra per cell (Kuhn's split)."""
    out.write(STATIC_HEADER + STEEL + "PSOLID,1,1\n")
    nx, ny, nz = 8 * n, 2 * n, 2 * n
    def node(i, j, k):
        return 1 + i + (nx + 1) * (j + (ny + 1) * k)
    out.write("".join(f"GRID,{node(i, j, k)},,{num(4 * i / nx)},{num(j / ny)},{num(k / nz)}\n"
                      for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)))
    # Paths from the (0,0,0) corner to the (1,1,1) corner, in units of two
    # lattice steps; those with an odd permutation swap two corners so every
    # tetrahedron has a positive volume.
    paths = [((1, 0, 0), (1, 1, 0)), ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)),
             ((1, 1, 0), (0, 1, 0)), ((0, 1, 1), (0, 0, 1)), ((1, 0, 1), (1, 0, 0))]
    eid = 1
    lines = []
    for k in range(0, nz, 2):
        for j in range(0, ny, 2):
            for i in range(0, nx, 2):
                for b, c in paths:
                    corners = [(0, 0, 0), b, c, (1, 1, 1)]
                    def mid(p, q):
                        return node(i + p[0] + q[0], j + p[1] + q[1], k + p[2] + q[2])
                    v = [mid(p, p) for p in corners]
                    m = [mid(corners[a], corners[d]) for a, d in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]
                    lines.append(f"CTETRA,{eid},1,{v[0]},{v[1]},{v[2]},{v[3]},{m[0]},{m[1]},+\n+,{m[2]},{m[3]},{m[4]},{m[5]}\n")
                    eid += 1
        out.write("".join(lines))
        lines.clear()
    spc1(out, 123, (node(0, j, k) for k in range(nz + 1) for j in range(ny + 1)))
    forces(out, (node(nx, j, k) for k in range(nz + 1) for j in range(ny + 1)), 1e6, (0, 0, -1))
    out.write("ENDDATA\n")


def solid_hex20(out, n):
    """The same bar in CHEXA20: 4n x n x n cells, with their edge midpoints on a lattice of half cells."""
    out.write(STATIC_HEADER + STEEL + "PSOLID,1,1\n")
    nx, ny, nz = 8 * n, 2 * n, 2 * n
    def node(i, j, k):
        return 1 + i + (nx + 1) * (j + (ny + 1) * k)
    # A lattice point is a corner, or an edge midpoint with one odd coordinate.
    def used(i, j, k):
        return i % 2 + j % 2 + k % 2 <= 1
    for k in range(nz + 1):
        out.write("".join(f"GRID,{node(i, j, k)},,{num(4 * i / nx)},{num(j / ny)},{num(k / nz)}\n"
                          for j in range(ny + 1) for i in range(nx + 1) if used(i, j, k)))
    corners = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7), (4, 5), (5, 6), (6, 7), (7, 4)]
    eid = 1
    lines = []
    for k in range(0, nz, 2):
        for j in range(0, ny, 2):
            for i in range(0, nx, 2):
                g = [node(i + c[0], j + c[1], k + c[2]) for c in corners]
                for a, b in edges:
                    p, q = corners[a], corners[b]
                    g.append(node(i + (p[0] + q[0]) // 2, j + (p[1] + q[1]) // 2, k + (p[2] + q[2]) // 2))
                lines.append(f"CHEXA,{eid},1,{','.join(map(str, g[:6]))},+\n+,{','.join(map(str, g[6:14]))},+\n"
                             f"+,{','.join(map(str, g[14:]))}\n")
                eid += 1
        out.write("".join(lines))
        lines.clear()
    spc1(out, 123, (node(0, j, k) for k in range(nz + 1) for j in range(ny + 1) if used(0, j, k)))
    forces(out, (node(nx, j, k) for k in range(nz + 1) for j in range(ny + 1) if used(nx, j, k)), 1e6, (0, 0, -1))
    out.write("ENDDATA\n")


def solid_contrast(out, n):
    """The hexahedral bar as a 10^6:1 stiffness checkerboard of a fixed pattern."""
    out.write(STATIC_HEADER + "MAT1,1,1.+9,,0.3\nMAT1,2,1.+3,,0.3\nPSOLID,1,1\nPSOLID,2,2\n")
    cell = max(1, n // 4)
    node, _, _ = hex_block(out, 4 * n, n, n, (4, 1, 1),
                           pid=lambda i, j, k: 1 + (i // cell + j // cell + k // cell) % 2)
    spc1(out, 123, (node(0, j, k) for k in range(n + 1) for j in range(n + 1)))
    forces(out, (node(4 * n, j, k) for k in range(n + 1) for j in range(n + 1)), 1e3, (0, 0, -1))
    out.write("ENDDATA\n")


def solid_plate(out, n):
    """A thin plate meshed with two layers of flat hexahedra: high aspect ratio."""
    out.write(STATIC_HEADER + STEEL + "PSOLID,1,1\n")
    node, _, _ = hex_block(out, n, n, 2, (1, 1, 0.002))
    spc1(out, 123, (node(0, j, k) for k in range(3) for j in range(n + 1)))
    forces(out, (node(i, j, 2) for j in range(n + 1) for i in range(1, n + 1)), 100, (0, 0, -1))
    out.write("ENDDATA\n")


def shell_bending(thickness):
    def write(out, n):
        """A clamped square CQUAD4 plate under a uniform transverse load."""
        out.write(STATIC_HEADER + STEEL + f"PSHELL,1,1,{num(thickness)},1,,1\n")
        node, _ = quad_sheet(out, n, n, lambda i, j: (i / n, j / n, 0))
        edge = sorted({node(i, j) for j in range(n + 1) for i in (0, n)} |
                      {node(i, j) for i in range(n + 1) for j in (0, n)})
        spc1(out, 123456, edge)
        forces(out, (node(i, j) for j in range(1, n) for i in range(1, n)), 1000 * thickness ** 3, (0, 0, -1))
        out.write("ENDDATA\n")
    return write


def shell_membrane(out, n):
    """A CQUAD4 sheet in tension: the deck behind the first AMG measurements."""
    out.write(STATIC_HEADER + "MAT1,1,1.+9,5.+8,0.\nPSHELL,1,1,0.01,1,,1\n")
    node, _ = quad_sheet(out, n, n, lambda i, j: (0, j * 1e-3 / n, i * 1e-3 / n))
    spc1(out, 123456, (node(i, 0) for i in range(n + 1)))
    forces(out, (node(i, n) for i in range(n + 1)), 1e4, (0, 1, 0))
    out.write("ENDDATA\n")


def shell_cylinder(out, n):
    """A closed thin cylinder, pinched at one end, with its grids in a cylindrical
    displacement frame. A ring held only radially at mid-length is a partial
    constraint in that frame, so the solver eliminates it through MPCs."""
    out.write(STATIC_HEADER + STEEL + "PSHELL,1,1,0.01,1,,1\n")
    out.write("CORD2C,1,0,0.,0.,0.,0.,0.,1.,+\n+,1.,0.,0.\n")
    nt, nz = 2 * n, n
    def node(i, j):
        return 1 + i % nt + nt * j
    lines = []
    for j in range(nz + 1):
        z = num(3 * j / nz)
        lines += [f"GRID,{node(i, j)},,{num(math.cos(2 * math.pi * i / nt))},{num(math.sin(2 * math.pi * i / nt))},{z},1\n"
                  for i in range(nt)]
    out.write("".join(lines))
    out.write("".join(f"CQUAD4,{i + nt * j + 1},1,{node(i, j)},{node(i + 1, j)},{node(i + 1, j + 1)},{node(i, j + 1)}\n"
                      for j in range(nz) for i in range(nt)))
    spc1(out, 123456, (node(i, 0) for i in range(nt)))
    spc1(out, 1, (node(i, nz // 2) for i in range(nt)))
    forces(out, [node(0, nz)], 1e3, (-1, 0, 0))
    forces(out, [node(n, nz)], 1e3, (1, 0, 0))
    out.write("ENDDATA\n")


def stiffened_panel(out, n):
    """A CQUAD4 skin with offset CBAR stringers and frames of a fixed pattern."""
    out.write(STATIC_HEADER + STEEL + "PSHELL,1,1,0.002,1,,1\nPBAR,2,1,1.-3,2.-6,2.-6,3.-6\n")
    nx, ny = 2 * n, n
    node, eid = quad_sheet(out, nx, ny, lambda i, j: (2 * i / nx, j / ny, 0))
    bars = []
    step_y, step_x = max(1, n // 8), max(1, n // 4)
    for j in range(0, ny + 1, step_y):
        bars += [(node(i, j), node(i + 1, j), (0, 0, 1)) for i in range(nx)]
    for i in range(0, nx + 1, step_x):
        bars += [(node(i, j), node(i, j + 1), (0, 0, 1)) for j in range(ny)]
    for ga, gb, v in bars:
        out.write(f"CBAR,{eid},2,{ga},{gb},{v[0]}.,{v[1]}.,{v[2]}.,,+\n+,,,0.,0.,-0.02,0.,0.,-0.02\n")
        eid += 1
    spc1(out, 123456, (node(0, j) for j in range(ny + 1)))
    forces(out, (node(nx, j) for j in range(ny + 1)), 100, (0, 0, -1))
    out.write("ENDDATA\n")


def cubic_lattice(out, n):
    """A volume-filling rigid-jointed CBAR lattice with no diagonals, 1 m bays: a
    structure growing in size, carrying a lateral load by member bending."""
    out.write(STATIC_HEADER + STEEL + "PBAR,1,1,1.-2,1.-5,1.-5,2.-5\n")
    row = n + 1
    def node(i, j, k):
        return 1 + i + row * (j + row * k)
    out.write("".join(f"GRID,{node(i, j, k)},,{i}.,{j}.,{k}.\n"
                      for k in range(row) for j in range(row) for i in range(row)))
    eid = 1
    lines = []
    for k in range(row):
        for j in range(row):
            for i in range(row):
                # The orientation vector must not lie along the member.
                if i < n:
                    lines.append(f"CBAR,{eid},1,{node(i, j, k)},{node(i + 1, j, k)},0.,0.,1.\n")
                    eid += 1
                if j < n:
                    lines.append(f"CBAR,{eid},1,{node(i, j, k)},{node(i, j + 1, k)},0.,0.,1.\n")
                    eid += 1
                if k < n:
                    lines.append(f"CBAR,{eid},1,{node(i, j, k)},{node(i, j, k + 1)},1.,0.,0.\n")
                    eid += 1
        out.write("".join(lines))
        lines.clear()
    spc1(out, 123456, (node(i, j, 0) for j in range(row) for i in range(row)))
    forces(out, (node(i, j, n) for j in range(row) for i in range(row)), 1e5, (1, 0, 0))
    out.write("ENDDATA\n")


# Locost-proportioned: the wheelbase (88 in), track, width (42 in) and floor to top
# rail (12 in) of the published figures, with the tube layout my own, not the book's.
# x runs rearward from the front axle, y to the left, z up; metres.
# Per station: x, floor half width, top half width, floor z, top z.
CHASSIS_STATIONS = [
    (-0.50, 0.170, 0.150, 0.12, 0.40),  # nose
    (-0.12, 0.220, 0.190, 0.08, 0.46),  # front wishbones, forward
    (0.14, 0.250, 0.220, 0.05, 0.50),   # front wishbones, rearward
    (0.62, 0.400, 0.360, 0.02, 0.56),   # engine bay end
    (1.00, 0.500, 0.480, 0.00, 0.50),   # dash
    (1.45, 0.510, 0.525, 0.00, 0.305),  # cockpit
    (1.90, 0.490, 0.533, 0.00, 0.305),  # roll hoop
    (2.10, 0.360, 0.330, 0.04, 0.40),   # rear wishbones, forward
    (2.38, 0.310, 0.280, 0.06, 0.43),   # rear wishbones, rearward
    (2.75, 0.240, 0.200, 0.08, 0.40),   # tail
]
CHASSIS_OPEN_TOP = {5}    # the cockpit opening
# Per tunnel station: floor half width, top half width. It narrows toward the rear axle.
CHASSIS_TUNNEL = {3: (0.15, 0.13), 4: (0.13, 0.11), 5: (0.12, 0.10), 6: (0.11, 0.09)}
CHASSIS_MAIN, CHASSIS_LIGHT, CHASSIS_HOOP, CHASSIS_LINK, CHASSIS_SPRING = 1, 2, 3, 4, 5
CHASSIS_SECTIONS = (
    "PBAR,1,1,1.5232-4,1.4445-8,1.4445-8,2.1570-8\n"  # 1 in square, 16 ga
    "PBAR,2,1,8.5440-5,4.8350-9,4.8350-9,7.3150-9\n"  # 3/4 in square, 18 ga
    "PBAR,3,1,2.7960-4,4.6240-8,4.6240-8,9.2480-8\n"  # 1.5 in round, 2.5 mm wall
    "PBAR,4,1,8.7960-5,2.3620-9,2.3620-9,4.7240-9\n"  # 16 mm round link, 2 mm wall
    "PBAR,5,1,5.7143-8,1.-12,1.-12,2.-12\n"           # a 40 kN/m spring at 0.3 m
)
# Wheel forces (N) at the contact patches: braking into a right-hand corner over a
# bump. The three support grids take what the masses would.
CHASSIS_WHEEL_FORCES = {("front", 1): (2000., 2500., 4000.), ("front", -1): (800., 900., 1500.),
                        ("rear", 1): (1200., 1800., 3000.), ("rear", -1): (500., 700., 1100.)}


def chassis_layout():
    """The frame's joints and tubes, each suspension corner's links, and the supports.

    The frame is rigid-jointed. Each corner is a rigid upright on six pinned links, two
    wishbones, a tie rod and a spring, so its wheel force reaches the frame only at the
    pickups, as axial link forces.
    """
    joints, tubes = {}, []
    stations = CHASSIS_STATIONS
    last = len(stations) - 1
    sides = (1, -1)
    for i, (x, floor_y, top_y, floor_z, top_z) in enumerate(stations):
        for s in sides:
            joints["F", i, s] = (x, s * floor_y, floor_z)
            joints["T", i, s] = (x, s * top_y, top_z)
    for i, (tunnel_floor, tunnel_top) in CHASSIS_TUNNEL.items():
        x, _, _, floor_z, _ = stations[i]
        for s in sides:
            joints["TF", i, s] = (x, s * tunnel_floor, floor_z)
            joints["TT", i, s] = (x, s * tunnel_top, 0.30)
    for s in sides:
        joints["RACK", s] = (stations[1][0], s * 0.15, stations[1][3])
        joints["TOE", s] = (stations[8][0], s * 0.15, stations[8][3])
        joints["ENGINE", s] = (0.40, s * 0.27, 0.09)
        joints["TOWER", s] = (0.02, s * 0.30, 0.64)
        joints["REAR_TOWER", s] = (2.235, s * 0.24, 0.62)
        joints["HOOP_MID", s] = (1.97, s * 0.43, 0.72)
        joints["HOOP_TOP", s] = (2.01, s * 0.30, 0.98)
    joints["SCUTTLE"] = (1.00, 0.0, 0.62)

    def tube(a, b, section=CHASSIS_MAIN):
        tubes.append((a, b, section))

    for s in sides:
        for i in range(last):
            tube(("F", i, s), ("F", i + 1, s))
            tube(("T", i, s), ("T", i + 1, s))
            # Side panels triangulate, leaning alternately.
            if i % 2 == 0:
                tube(("F", i, s), ("T", i + 1, s), CHASSIS_LIGHT)
            else:
                tube(("T", i, s), ("F", i + 1, s), CHASSIS_LIGHT)
        for i in range(last + 1):
            tube(("F", i, s), ("T", i, s))
        for a, b in zip(sorted(CHASSIS_TUNNEL), sorted(CHASSIS_TUNNEL)[1:]):
            tube(("TF", a, s), ("TF", b, s))
            tube(("TT", a, s), ("TT", b, s))
            tube(("TF", a, s), ("TT", b, s), CHASSIS_LIGHT)
        for i in CHASSIS_TUNNEL:
            tube(("TF", i, s), ("TT", i, s))
            tube(("F", i, s), ("TF", i, s))
        for a in ("F", "T"):
            tube((a, 2, s), ("ENGINE", s), CHASSIS_LIGHT)
        tube(("F", 3, s), ("ENGINE", s), CHASSIS_LIGHT)
        tube(("T", 1, s), ("TOWER", s))
        tube(("T", 2, s), ("TOWER", s))
        tube(("F", 2, s), ("TOWER", s), CHASSIS_LIGHT)
        tube(("T", 7, s), ("REAR_TOWER", s))
        tube(("T", 8, s), ("REAR_TOWER", s))
        tube(("F", 8, s), ("REAR_TOWER", s), CHASSIS_LIGHT)
        tube(("F", 1, s), ("RACK", s))
        tube(("F", 8, s), ("TOE", s))
        # The hoop, its rear stays and the scuttle.
        tube(("T", 6, s), ("HOOP_MID", s), CHASSIS_HOOP)
        tube(("HOOP_MID", s), ("HOOP_TOP", s), CHASSIS_HOOP)
        tube(("HOOP_TOP", s), ("T", 7, s), CHASSIS_LIGHT)
        tube(("HOOP_TOP", s), ("REAR_TOWER", s), CHASSIS_LIGHT)
        tube(("T", 4, s), "SCUTTLE")
        tube(("T", 3, s), "SCUTTLE", CHASSIS_LIGHT)
        tube(("TT", 4, s), "SCUTTLE", CHASSIS_LIGHT)
    for i in range(last + 1):
        if i not in CHASSIS_TUNNEL and i not in (1, 8):
            tube(("F", i, 1), ("F", i, -1))
        if i not in CHASSIS_OPEN_TOP and i != 4:
            tube(("T", i, 1), ("T", i, -1))
    for i in CHASSIS_TUNNEL:
        tube(("TF", i, 1), ("TF", i, -1))
        tube(("TT", i, 1), ("TT", i, -1))
    tube(("RACK", 1), ("RACK", -1))
    tube(("TOE", 1), ("TOE", -1))
    tube(("TOWER", 1), ("TOWER", -1))
    tube(("REAR_TOWER", 1), ("REAR_TOWER", -1))
    tube(("HOOP_TOP", 1), ("HOOP_TOP", -1), CHASSIS_HOOP)
    tube(("HOOP_MID", 1), ("HOOP_MID", -1), CHASSIS_LIGHT)
    tube(("HOOP_MID", -1), ("HOOP_TOP", 1), CHASSIS_LIGHT)
    tube(("ENGINE", 1), ("ENGINE", -1), CHASSIS_LIGHT)
    # Floor and top panels at each end triangulate in plan.
    for i in (0, 1, 2, 7, 8):
        tube(("F", i, 1), ("F", i + 1, -1), CHASSIS_LIGHT)
        tube(("T", i, -1), ("T", i + 1, 1), CHASSIS_LIGHT)

    corners = []
    for end, x, half_track, forward, rearward, steer, spring in (
            ("front", 0.0, 0.680, 1, 2, "RACK", "TOWER"), ("rear", 2.235, 0.675, 7, 8, "TOE", "REAR_TOWER")):
        for s in sides:
            corners.append({
                "end": end, "side": s,
                "patch": (x, s * half_track, -0.26),
                "outer": {"lower": (x, s * 0.60, 0.12), "upper": (x + 0.01, s * 0.54, 0.40),
                          "steer": (x - 0.10, s * 0.61, 0.17), "spring": (x + 0.01, s * 0.52, 0.16)},
                "links": [(("F", forward, s), "lower", CHASSIS_LINK), (("F", rearward, s), "lower", CHASSIS_LINK),
                          (("T", forward, s), "upper", CHASSIS_LINK), (("T", rearward, s), "upper", CHASSIS_LINK),
                          ((steer, s), "steer", CHASSIS_LINK), ((spring, s), "spring", CHASSIS_SPRING)],
            })
    # Statically determinate, so the supports cannot stiffen the frame.
    supports = [(("F", 6, 1), 123), (("F", 6, -1), 13), (("F", 3, 1), 3)]
    return joints, tubes, corners, supports


def tube_chassis(out, per_metre):
    """A Locost-proportioned tube frame on four suspension corners, loaded at the wheels.

    The parameter is frame elements per metre of tube. CBARs represent a tube exactly at
    one element, so this refines only the system, and at this size far past what a real
    chassis model would use: see PCG_LARGE_DECKS.md.
    """
    out.write(STATIC_HEADER + STEEL + CHASSIS_SECTIONS)
    joints, tubes, corners, supports = chassis_layout()
    grids = {name: i + 1 for i, name in enumerate(joints)}
    next_grid = len(joints) + 1

    def grid(name, position):
        out.write(f"GRID,{name},,{num(position[0])},{num(position[1])},{num(position[2])}\n")

    def orientation(a, b):
        d = [q - p for p, q in zip(a, b)]
        return "1.,0.,0." if abs(d[2]) > 0.9 * math.sqrt(sum(v * v for v in d)) else "0.,0.,1."

    for name, position in joints.items():
        grid(grids[name], position)
    eid = 1
    lines = []
    for a, b, section in tubes:
        pa, pb = joints[a], joints[b]
        segments = max(1, math.ceil(per_metre * math.dist(pa, pb)))
        previous, axis = grids[a], orientation(pa, pb)
        for k in range(1, segments + 1):
            if k == segments:
                current = grids[b]
            else:
                current = next_grid
                next_grid += 1
                grid(current, [p + (q - p) * k / segments for p, q in zip(pa, pb)])
            lines.append(f"CBAR,{eid},{section},{previous},{current},{axis}\n")
            eid += 1
            previous = current
    out.write("".join(lines))
    rbe = eid
    for corner in corners:
        patch = next_grid
        next_grid += 1
        grid(patch, corner["patch"])
        outer = {}
        for name, position in corner["outer"].items():
            outer[name] = next_grid
            next_grid += 1
            grid(outer[name], position)
        for inner, name, section in corner["links"]:
            # Moments released at both ends and torsion at one: axial load only.
            axis = orientation(joints[inner], corner["outer"][name])
            out.write(f"CBAR,{rbe},{section},{grids[inner]},{outer[name]},{axis},,56,456\n")
            rbe += 1
        out.write(free_card(["RBE2", rbe, patch, 123456], list(outer.values())))
        rbe += 1
        fx, fy, fz = CHASSIS_WHEEL_FORCES[corner["end"], corner["side"]]
        size = math.sqrt(fx * fx + fy * fy + fz * fz)
        out.write(f"FORCE,2,{patch},0,{num(size)},{num(fx / size)},{num(fy / size)},{num(fz / size)}\n")
    for name, components in supports:
        out.write(f"SPC1,1,{components},{grids[name]}\n")
    out.write("ENDDATA\n")


def foundation_plate(out, n):
    """A CQUAD4 plate on grounded CELAS2 springs: no rigid-body nullspace to speak of."""
    out.write(STATIC_HEADER + STEEL + "PSHELL,1,1,0.01,1,,1\n")
    node, eid = quad_sheet(out, n, n, lambda i, j: (i / n, j / n, 0))
    k = num(1e7 / (n * n))
    lines = []
    for j in range(n + 1):
        for i in range(n + 1):
            lines.append(f"CELAS2,{eid},{k},{node(i, j)},3\n")
            eid += 1
    out.write("".join(lines))
    # The solver rejects a model with no constraints at all.
    spc1(out, 123456, [node(0, 0)])
    forces(out, [node(n // 2, n // 2)], 1000, (0, 0, -1))
    out.write("ENDDATA\n")


def rbe_assembly(out, n):
    """Sixteen CHEXA8 blocks on a clamped CQUAD4 plate: each block's base is an
    RBE2 spider to one plate grid and its load an RBE3 from a reference grid.
    The reduced system mixes 3- and 6-DOF grids and has dense rows."""
    n = 8 * max(1, round(n / 8))
    m = n // 8
    out.write(STATIC_HEADER + STEEL + "PSHELL,1,1,0.02,1,,1\nPSOLID,2,1\n")
    node, eid = quad_sheet(out, n, n, lambda i, j: (4 * i / n, 4 * j / n, 0))
    spc1(out, 123456, sorted({node(i, j) for j in range(n + 1) for i in (0, n)} |
                             {node(i, j) for i in range(n + 1) for j in (0, n)}))
    grid = node(n, n) + 1
    rbe = 10_000_000
    for bj in range(4):
        for bi in range(4):
            cx, cy = bi + 0.5, bj + 0.5
            block, grid, eid = hex_block(out, m, m, m, (0.5, 0.5, 0.5), (cx - 0.25, cy - 0.25, 0.1),
                                         grid, eid, lambda i, j, k: 2)
            anchor = node((2 * bi + 1) * n // 8, (2 * bj + 1) * n // 8)
            out.write(free_card(["RBE2", rbe, anchor, 123],
                                [block(i, j, 0) for j in range(m + 1) for i in range(m + 1)]))
            rbe += 1
            ref = grid
            grid += 1
            out.write(f"GRID,{ref},,{num(cx)},{num(cy)},0.6\n")
            out.write(free_card(["RBE3", rbe, "", ref, 123456, 1.0, 123],
                                [block(i, j, m) for j in range(m + 1) for i in range(m + 1)]))
            rbe += 1
            out.write(f"FORCE,2,{ref},0,1.+4,0.,0.,-1.\n")
    out.write("ENDDATA\n")


def text_deck(make):
    def write(out, n):
        out.write(make(n))
    return write


# name: (generator, refinement parameters, what the parameter does). The parameter
# is proportional to 1 / h, except where the note says otherwise; "structural"
# classes have a displacement solution to verify.
H = "h-refinement"
CLASSES = {
    "thermal-hex": (text_deck(thermal_deck), [40, 64, 100], H),
    "magnetic-motor": (text_deck(lambda n: planar_deck("motor", n=n, element="quad", current=50)), [256, 512, 1024], H),
    "magnetic-coil": (text_deck(lambda n: magnetic_deck("coil", n=n, element="tet")), [32, 40, 48], H),
    "solid-hex": (solid_cantilever, [17, 26, 40], H),
    "solid-tet10": (solid_tet10, [8, 12, 19], H),
    "solid-hex20": (solid_hex20, [10, 15, 24], H),
    "solid-contrast": (solid_contrast, [17, 26, 40], H),
    "solid-thin": (solid_plate, [80, 160, 320], "in-plane h only: two layers, so the aspect ratio improves from 12.5 to 3.1"),
    "shell-thin": (shell_bending(0.001), [100, 200, 400], H),
    "shell-thick": (shell_bending(0.1), [100, 200, 400], H),
    "shell-membrane": (shell_membrane, [100, 200, 400], H),
    "shell-cylinder-cd": (shell_cylinder, [72, 144, 288], H),
    "shell-foundation": (foundation_plate, [100, 200, 400], H),
    "stiffened-panel": (stiffened_panel, [72, 144, 288], H),
    "cubic-lattice": (cubic_lattice, [21, 33, 52], "domain growth at fixed bay length: size scaling, not h"),
    "tube-chassis": (tube_chassis, [135, 540, 2170], "elements per metre of tube: refines the system, not the answer"),
    "rbe-assembly": (rbe_assembly, [64, 128, 192], H),
}
SCALAR_CLASSES = {"thermal-hex", "magnetic-motor", "magnetic-coil"}


def write_deck(name, n, path):
    with open(path, "w") as out:
        CLASSES[name][0](out, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="the classes, their levels and what n does")
    for name in CLASSES:
        one = commands.add_parser(name, help=f"write a {name} deck")
        one.add_argument("n", type=int, help=f"refinement parameter; the suite uses {CLASSES[name][1]}")
        one.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "list":
        for name, (_, levels, note) in CLASSES.items():
            print(f"{name:20s} {str(levels):18s} {note}")
        return
    if args.n < 1:
        parser.error("n must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_deck(args.command, args.n, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
