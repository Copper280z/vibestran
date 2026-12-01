#!/usr/bin/env python3
"""External comparison of SOL MAGSTAT with xfemm (the FEMM 4.2 solver).

Each case is one geometry built with gmsh. vibestran solves the gmsh mesh.
xfemm gets the same geometry as FEMM nodes, segments, arcs and block labels,
and meshes it with its own mesher. The two discretizations are independent;
only the geometry, materials, sources and boundary conditions are shared.
Both are solved at two mesh levels (sizes scaled by 1 and 1/2), so each
solver's own refinement change can be set beside the difference between
the solvers. The motor has a third level, graded: quadrilaterals for
vibestran, fine at the gap (MOTOR_LEVELS), and FEMM's triangles from the
same size field. --airgap AGE BAND solves vibestran's motor both ways.

Cases:

- core: a U-core electromagnet and its armature, 200 turns around the
  yoke. Linear iron at one current and saturating steel at a current
  sweep: coil linkage, force on the armature, |B| at the gap.
- magnet: the same core with a magnet in the yoke, saturating steel, the
  coil at -4, 0 and +4 A.
- motor: the 12-slot, 14-pole surface-magnet motor of
  tools/magnetic/motor_example.py with dense saturating steel: rated
  torque and phase linkage over an electrical period, cogging over a
  cogging period, no-load phase linkage, and the radial flux density in
  the gap. The whole machine with the air-gap element (vibestran PAIRGAP,
  FEMM periodic AGE), and its anti-periodic half (MPERIOD ANTI; FEMM
  anti-periodic boundaries and anti-periodic AGE).
- tubular: MAGNETICS_ROADMAP.md's tubular stack, axisymmetric (MAGAXI,
  FEMM axi): axial force on the mover, phase linkages, back-EMF and energy
  at 21 static mover offsets over a pole pitch, without and with current,
  B along the gap, and a field map at offset 0 (tubular_field.png).
- tubular_pitch: the same stack continued without end, as one
  anti-periodic pitch (vibestran MPERIOD SHIFT, FEMM anti-periodic
  boundaries), per pitch.
- tubular_motion: the pitch with vibestran's gap as the air-gap element
  (PAIRGAP, the tube of MPERIOD SHIFT) and the mover slid through the 21
  offsets by one MOTION TRANSLATE deck: the element's thrust and its
  back-EMF per unit speed at each position against tubular_pitch's FEMM
  solves (and vibestran's with the gap meshed), which it runs first if
  OUTPUT does not hold them.
- tubular_finite: tools/magnetic/tubular_finite_example.py's finite motor
  (one coil set, a rod of five magnets) in a 200 mm periodic slice, with
  and without steel: vibestran's one MOTION TRANSLATE deck through the
  tube air-gap element against FEMM's solve of each of 21 positions, for
  the force on the rod, phase linkages and the no-load back-EMF.

vibestran runs locally; femmcli runs on --femm-host over ssh. Results go to
OUTPUT/results.json, OUTPUT/summary.md and plots. femmcli must be built with
xfemm-validation.patch (see README.md): without it the post-processor reads
an uninitialized flag and crashes or misreports.

    .venv/bin/python Magnetic_Validation/run_xfemm.py OUTPUT [--cases core magnet motor]
        [--femm-host bob@bob-desktop.local] [--femmcli ~/xfemm-patched/cfemm/bin/femmcli]
"""

import argparse
import dataclasses
import json
import math
import pathlib
import hashlib
import subprocess
import sys
import time

import gmsh
import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from magnetic import motor_example as motor  # noqa: E402

MU0 = 4e-7 * math.pi
LEVELS = {"coarse": 1.0, "fine": 0.5}
# The motor's levels: motor_geometry's arguments. graded is the mesh study's
# fq:1.5/0.35 (README.md, "Motor mesh efficiency"): quadrilaterals for
# vibestran, fine at the gap; FEMM meshes the same size field in triangles.
MOTOR_LEVELS = {"coarse": {"scale": 1.0}, "fine": {"scale": 0.5},
                "graded": {"scale": 1.5, "near": 0.35, "quads": "full"}}


def steel_curve():
    """A smooth saturating steel, sampled densely so that FEMM's interpolant
    and vibestran's piecewise-linear one differ little: B = mu0 H +
    Js (2/pi) atan(pi (mu_i - 1) mu0 H / (2 Js)), Js = 1.8 T, mu_i = 5000."""
    js, mu_i = 1.8, 5000.0
    hs = [0.0] + list(np.geomspace(5.0, 1.0e6, 70))
    return [(MU0 * h + js * 2 / math.pi * math.atan(math.pi * (mu_i - 1) * MU0 * h / (2 * js)), h)
            for h in hs]


@dataclasses.dataclass(frozen=True)
class Role:
    """What a region of the geometry is. material: air, iron (linear,
    MUR 1000), steel (the curve above), magnet or gap (the air gap of the
    air-gap element). magnet: 'radial+', 'radial-', 'axial+', 'axial-' (along
    the symmetry axis of an axisymmetric model) or a fixed angle in degrees. circuit/turns: a coil side. moving: turns with MOTION. body:
    the MFORCE body."""
    material: str
    region: str
    circuit: str = ""
    turns: float = 0.0
    magnet: object = None
    moving: bool = False
    body: bool = False


# --------------------------------------------------------------------------
# Geometry: gmsh fragments with roles, the mesh, and the FEMM drawing.
# --------------------------------------------------------------------------

@dataclasses.dataclass
class Geometry:
    nodes: dict          # gmsh node tag -> (x, y)
    cells: list          # (role, [node tags]) triangles, or quadrilaterals with quads
    points: dict         # FEMM nodes: key -> (x, y)
    segments: list       # (key a, key b, kind) kind: exterior, age, gapside, inner, side1, side2
    arcs: list           # (key a, key b, angle deg, radius, mid (x, y), kind), counterclockwise a -> b
    labels: list         # (x, y, role, mesh size)
    side_edges: list     # half model: (side, node a, node b) mesh edges on the periodic sides
    size: object = None  # size(x, y): the target element size the mesh was built with


class Builder:
    """Closed outlines of points, lines and arcs about the origin."""

    def __init__(self):
        self.occ = gmsh.model.occ
        self.center = self.occ.addPoint(0, 0, 0)

    def surface(self, outline):
        points = [self.occ.addPoint(x, y, 0) for x, y, _ in outline]
        curves = []
        for k, (_, _, arc) in enumerate(outline):
            a, b = points[k], points[(k + 1) % len(points)]
            curves.append(self.occ.addCircleArc(a, self.center, b) if arc else self.occ.addLine(a, b))
        return self.occ.addPlaneSurface([self.occ.addCurveLoop(curves)])

    def rectangle(self, x0, y0, x1, y1):
        return self.occ.addRectangle(x0, y0, 0, x1 - x0, y1 - y0)


def build(entities, size, half=False, quads=False, pitch=None):
    """entities: [(surface tag, priority, Role)]; size(x, y) and its gmsh
    MathEval expression in x, y: the target element size. half keeps
    y >= 0 and meshes the two halves of the cut periodically. pitch = (y0,
    length) keeps y0 <= y <= y0 + length and meshes the line y0 + length
    as y0 moved up (side 2 the image of side 1). quads
    recombines the triangles into quadrilaterals (Frontal-Delaunay for
    quads, Blossom matching), leaving a triangle only where a surface
    needs one; quads="full" recombines into quadrilaterals only (Blossom
    full-quad); quads="quadmesh" meshes every surface all-quad with
    WebMesh's quadmesh instead (see quadmesh_surfaces)."""
    occ = gmsh.model.occ
    if half or pitch:
        box = occ.addRectangle(-1, 0, 0, 2, 1) if half else occ.addRectangle(-1, pitch[0], 0, 2, pitch[1])
        cut = []
        for tag, priority, role in entities:
            out, _ = occ.intersect([(2, tag)], [(2, box)], removeObject=True, removeTool=False)
            cut += [(t, priority, role) for d, t in out if d == 2]
        occ.remove([(2, box)], recursive=True)
        entities = cut
    occ.synchronize()
    tags = [(2, t) for t, _, _ in entities]
    # In a half model, a point at the center splits a cut line through it
    # into two, one per periodic side.
    center = [(0, occ.addPoint(0, 0, 0))] if half else []
    _, children = occ.fragment(tags[:1], tags[1:] + center)
    occ.synchronize()
    best = {}
    for (_, priority, role), kids in zip(entities, children):
        for kid in kids:
            if kid not in best or best[kid][0] < priority:
                best[kid] = (priority, role)
    # Remove what no role claims (none expected), then the drawing.
    roles = {kid[1]: role for kid, (_, role) in best.items()}
    field = gmsh.model.mesh.field
    f = field.add("MathEval")
    field.setString(f, "F", size[1])
    field.setAsBackgroundMesh(f)
    for opt in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
                "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(opt, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 8 if quads else 6)
    if quads:
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3 if quads == "full" else 1)
    curves = [c for _, c in gmsh.model.getEntities(1)]
    on_cut = {}  # curve -> (its ends, its side: 1 or 2)
    if half or pitch:
        lines = [0.0] if half else [pitch[0], pitch[0] + pitch[1]]
        for c in curves:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            ends = [gmsh.model.getValue(1, c, [t]) for t in (lo[0], hi[0])]
            middle = gmsh.model.getValue(1, c, [(lo[0] + hi[0]) / 2])
            # On a cut: both ends and the middle (the half circles end on it too).
            for k, y in enumerate(lines):
                if all(abs(p[1] - y) < 1e-12 for p in ends + [middle]):
                    side = (1 if min(p[0] for p in ends) > -1e-12 else 2) if half else k + 1
                    on_cut[c] = (ends, side)
        first = [c for c, (_, side) in on_cut.items() if side == 1]
        # The map from side 1 to side 2: half a turn, or the pitch up.
        if half:
            transform = [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            image_of = lambda ends: sorted(-p[0] for p in ends)  # noqa: E731
        else:
            transform = [1, 0, 0, 0, 0, 1, 0, pitch[1], 0, 0, 1, 0, 0, 0, 0, 1]
            image_of = lambda ends: sorted(p[0] for p in ends)  # noqa: E731
        for c in first:
            image = image_of(on_cut[c][0])
            match = [d for d, (e, side) in on_cut.items()
                     if side == 2 and np.allclose(sorted(p[0] for p in e), image, atol=1e-12)]
            assert len(match) == 1, (c, on_cut[c])
            gmsh.model.mesh.setPeriodic(1, [match[0]], [c], transform)
    if quads == "quadmesh":
        assert not half, "quadmesh meshes whole models only"
        nodes, by_surface = quadmesh_surfaces(roles, size[0])
        cells = [(roles[s], cell) for s in roles for cell in by_surface[s]]
        geometry = drawing(roles, by_surface, nodes, size[0], on_cut)
        geometry.nodes, geometry.cells, geometry.side_edges = nodes, cells, []
        geometry.size = size[0]
        return geometry
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = dict(zip(tags.astype(int), coords.reshape(-1, 3)[:, :2]))
    cells, by_surface = [], {}
    for s, role in roles.items():
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        for t, c in zip(types, conn):
            assert t in (2, 3), "triangles and quadrilaterals only"
            for cell in c.reshape(-1, 3 if t == 2 else 4).astype(int):
                cells.append((role, list(cell)))
                by_surface.setdefault(s, []).append(list(cell))
    # Mesh edges on the periodic sides.
    side_edges = []
    for c, (_, side) in on_cut.items():
        upward = gmsh.model.getAdjacencies(1, c)[0]
        if any(roles[s].material == "gap" for s in upward):
            continue
        types, _, conn = gmsh.model.mesh.getElements(1, c)
        for t, e in zip(types, conn):
            for a, b in e.reshape(-1, 2).astype(int):
                side_edges.append((side, a, b))
    geometry = drawing(roles, by_surface, nodes, size[0], on_cut)
    geometry.nodes, geometry.cells, geometry.side_edges = nodes, cells, side_edges
    geometry.size = size[0]
    return geometry


def drawing(roles, by_surface, nodes, size, on_cut):
    """The FEMM drawing of the fragmented geometry: its points, its curves
    (closed circles split in two), the boundary kind of each curve, and a
    block label inside each surface with the coarsest target size over it."""
    points = {}

    def key(p):
        k = (round(p[0], 9), round(p[1], 9))
        points.setdefault(k, (float(p[0]), float(p[1])))
        return k

    segments, arcs = [], []
    for _, c in gmsh.model.getEntities(1):
        upward = list(gmsh.model.getAdjacencies(1, c)[0])
        kinds = [roles[s].material for s in upward]
        if c in on_cut:
            kind = "gapside" if "gap" in kinds else f"side{on_cut[c][1]}"
        elif "gap" in kinds:
            kind = "age" if len(upward) == 2 else "gapside"
        elif len(upward) == 1:
            kind = "exterior"
        else:
            kind = "inner"
        lo, hi = gmsh.model.getParametrizationBounds(1, c)
        t0, t1 = lo[0], hi[0]
        value = lambda t: np.array(gmsh.model.getValue(1, c, [t])[:2])  # noqa: E731
        if gmsh.model.getType(1, c) == "Line":
            segments.append((key(value(t0)), key(value(t1)), kind))
            continue
        pieces = [(t0, t1)]
        if np.linalg.norm(value(t0) - value(t1)) < 1e-12:  # a whole circle
            pieces = [(t0, (t0 + t1) / 2), ((t0 + t1) / 2, t1)]
        for u0, u1 in pieces:
            s, m, e = value(u0), value((u0 + u1) / 2), value(u1)
            # Circle through s, m, e, and the counterclockwise sweep.
            ax, ay, bx, by, cx, cy = *s, *m, *e
            d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
            ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
                  + (cx * cx + cy * cy) * (ay - by)) / d
            uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
                  + (cx * cx + cy * cy) * (bx - ax)) / d
            center = np.array([ux, uy])
            radius = float(np.linalg.norm(s - center))
            ccw = (m[0] - s[0]) * (e[1] - s[1]) - (m[1] - s[1]) * (e[0] - s[0]) > 0
            a, b = (s, e) if ccw else (e, s)
            sweep = (math.atan2(*(b - center)[::-1]) - math.atan2(*(a - center)[::-1])) % (2 * math.pi)
            arcs.append((key(a), key(b), math.degrees(sweep), radius, tuple(m), kind))
    labels = []
    for s, tris in by_surface.items():
        best = max(tris, key=lambda t: area([nodes[n] for n in t]))
        inside = np.mean([nodes[n] for n in best], axis=0)
        coarsest = max(size(*nodes[n]) for t in tris for n in t)
        labels.append((float(inside[0]), float(inside[1]), roles[s], coarsest))
    return Geometry({}, [], points, segments, arcs, labels, [])


def area(p):
    return abs((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0])) / 2


# --------------------------------------------------------------------------
# The cases.
# --------------------------------------------------------------------------

def core_geometry(scale, magnet):
    """U-core (60 x 50 mm, 15 mm legs and yoke), a 60 x 15 mm armature 1.5 mm
    above the legs, a 200-turn coil around the yoke, and a 240 mm air box. With
    magnet, a 10 mm magnet magnetized along +x replaces the middle of the
    yoke."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("core")
    b = Builder()
    mm = 1e-3
    iron = "steel"
    e = [(b.rectangle(-120 * mm, -120 * mm, 120 * mm, 120 * mm), 1, Role("air", "air"))]
    e.append((b.rectangle(-30 * mm, 0, 30 * mm, 50 * mm), 2, Role(iron, "core")))
    e.append((b.rectangle(-15 * mm, 15 * mm, 15 * mm, 50 * mm), 3, Role("air", "air")))
    e.append((b.rectangle(-30 * mm, 51.5 * mm, 30 * mm, 66.5 * mm), 2, Role(iron, "armature", body=True)))
    e.append((b.rectangle(-12 * mm, 17 * mm, 12 * mm, 29 * mm), 4, Role("air", "coil+", "coil", 200)))
    e.append((b.rectangle(-12 * mm, -14 * mm, 12 * mm, -2 * mm), 4, Role("air", "coil-", "coil", -200)))
    if magnet:
        e.append((b.rectangle(-5 * mm, 0, 5 * mm, 15 * mm), 5, Role("magnet", "magnet", magnet=0.0)))
    expr = (f"{scale} * Min(6e-3, 2.5e-4 + 0.15 * Max(0, Sqrt(Max(Abs(x) - 0.03, 0)^2"
            " + (y - 0.05075)^2) - 0.001))")
    g = build(e, (lambda x, y: core_size(x, y, scale), expr))
    gmsh.finalize()
    return g


QUADMESH = pathlib.Path.home() / "Documents" / "WebMesh-Editor"


def quadmesh_surfaces(roles, size):
    """Every surface meshed all-quad by quadmesh (WebMesh-Editor's
    meshers/quadmesh: its constrained recombination path, with smoothing),
    inside gmsh's nodes on its boundary curves, fixed, so that neighbouring
    surfaces conform. An all-quad surface needs an even number of boundary
    edges: curves gain a node, in the middle of their longest edge, along a
    tree from the exterior to each surface with an odd count (a curve's node
    changes the count of both its surfaces). Returns the nodes and each
    surface's quadrilaterals."""
    sys.path.insert(0, str(QUADMESH / "meshers" / "quadmesh" / "bindings" / "python"))
    from quadmesh import Mesher
    mesher = Mesher(QUADMESH / "zig-out" / "lib" / "libquadmesh_capi.dylib")
    gmsh.model.mesh.generate(1)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    nodes = dict(zip(tags.astype(int), coords.reshape(-1, 3)[:, :2]))
    # Each curve's nodes and parameters, first to last.
    curve = {}
    for _, c in gmsh.model.getEntities(1):
        inner, _, t = gmsh.model.mesh.getNodes(1, c, returnParametricCoord=True)
        ends = [gmsh.model.mesh.getNodes(0, p)[0][0] for _, p in gmsh.model.getBoundary([(1, c)])]
        if len(ends) == 0:  # a whole circle: its seam point is its only vertex
            ends = [gmsh.model.mesh.getNodes(0, gmsh.model.getAdjacencies(1, c)[1][0])[0][0]] * 2
        lo, hi = gmsh.model.getParametrizationBounds(1, c)
        # The vertex at the parametrization's start first.
        start = np.array(gmsh.model.getValue(1, c, [lo[0]])[:2])
        if np.linalg.norm(nodes[int(ends[0])] - start) > np.linalg.norm(nodes[int(ends[-1])] - start):
            ends = ends[::-1]
        order = np.argsort(t)
        curve[c] = ([int(ends[0])] + [int(inner[k]) for k in order] + [int(ends[-1])],
                    [lo[0]] + [float(t[k]) for k in order] + [hi[0]])
    boundary = {s: [(1 if c > 0 else -1, abs(c)) for _, c in
                    gmsh.model.getBoundary([(2, s)], combined=False, oriented=False)] for s in roles}
    # Parity: a tree from the exterior over curves shared with neighbours.
    odd = {s: sum(len(curve[c][0]) - 1 for _, c in boundary[s]) % 2 == 1 for s in roles}
    beside = {}
    for c in curve:
        up = [s for s in gmsh.model.getAdjacencies(1, c)[0] if s in roles]
        for s in up:
            beside.setdefault(s, []).append((c, next((u for u in up if u != s), None)))
    parent, order, frontier = {}, [], [s for s in roles if any(o is None for _, o in beside[s])]
    for s in frontier:
        parent[s] = (next(c for c, o in beside[s] if o is None), None)
    while frontier:
        s = frontier.pop(0)
        order.append(s)
        for c, o in beside[s]:
            if o is not None and o not in parent:
                parent[o] = (c, s)
                frontier.append(o)
    assert len(order) == len(roles)
    next_tag = max(nodes) + 1
    for s in reversed(order):
        if not odd[s]:
            continue
        c, up = parent[s]
        ids, ts = curve[c]
        k = max(range(len(ids) - 1), key=lambda k: np.linalg.norm(nodes[ids[k + 1]] - nodes[ids[k]]))
        t = (ts[k] + ts[k + 1]) / 2
        nodes[next_tag] = np.array(gmsh.model.getValue(1, c, [t])[:2])
        curve[c] = (ids[:k + 1] + [next_tag] + ids[k + 1:], ts[:k + 1] + [t] + ts[k + 1:])
        next_tag += 1
        odd[s] = False
        if up is not None:
            odd[up] = not odd[up]
    by_surface = {}
    for s in roles:
        # Chain the curves into closed loops of node tags (oriented below).
        chains = [list(curve[c][0]) for _, c in boundary[s]]
        loops = []
        while chains:
            loop = chains.pop(0)
            while loop[0] != loop[-1]:
                k = next(k for k, ch in enumerate(chains) if loop[-1] in (ch[0], ch[-1]))
                ch = chains.pop(k)
                loop += (ch if ch[0] == loop[-1] else ch[::-1])[1:]
            loops.append(loop[:-1])
        def signed_area(loop):
            p = np.array([nodes[n] for n in loop])
            return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        loops.sort(key=lambda loop: -abs(signed_area(loop)))
        loops = [loop if (signed_area(loop) > 0) == (k == 0) else loop[::-1] for k, loop in enumerate(loops)]
        # In millimetres: quadmesh's tolerances suit unit-sized coordinates.
        target = 1e3 * max(size(*nodes[n]) for loop in loops for n in loop)
        def mesh(jitter):
            rng = np.random.default_rng(s)
            spec = []
            for k, loop in enumerate(loops):
                points = [tuple(1e3 * nodes[n] + jitter * rng.standard_normal(2)) for n in loop]
                spec.append({"points": points, "role": "outer" if k == 0 else "hole",
                             "fixed_runs": [{"nodes": points, "closed": True}]})
            return mesher.mesh(spec, target_size=target, finite_element_sizing=1, enable_smoothing=1)
        try:
            r = mesh(0)
        except ValueError:
            # quadmesh's constrained triangulation can fail to recover an
            # edge between cocircular nodes ("cannot recover boundary edge"),
            # and meshes the same loops moved by 1e-9 mm. The boundary nodes
            # keep their exact positions below, through the fixed-node map.
            r = mesh(1e-9)
        assert r["valid"], (s, roles[s], r["issues"])
        tag = {}
        for b in r["boundary_nodes"]:
            tag[b["node"]] = loops[b["loop"]][b["fixed_node"]]
        for k, p in enumerate(r["nodes"]):
            if k not in tag:
                nodes[next_tag] = np.array(p) * 1e-3
                tag[k] = next_tag
                next_tag += 1
        by_surface[s] = [[tag[n] for n in q] for q in r["quads"]]
    return nodes, by_surface


def motor_geometry(scale, half, quads=False, near=None):
    """tools/magnetic/motor_example.py's motor, with the PAIRGAP annulus
    between the magnets' outer radius and the bore. The element size is
    scale times min(1.4 mm, 0.32 mm + 0.12 |r - R_BORE|); with near, it is
    min(scale 1.4 mm, near 0.32 mm + 0.12 |r - R_BORE|) instead: the gap's
    size set apart from the far field's."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("motor")
    occ = gmsh.model.occ
    b = Builder()
    e = []
    for radius, role, priority in [(motor.R_SHAFT, Role("air", "shaft", moving=True), 5),
                                   (motor.R_YOKE, Role("steel", "rotor", moving=True), 4),
                                   (motor.R_MAGNET, Role("air", "interpole", moving=True), 3),
                                   (motor.R_BORE, Role("gap", "gap"), 2),
                                   (motor.R_OUTER, Role("steel", "stator"), 1)]:
        e.append((occ.addDisk(0, 0, 0, radius, radius), priority, role))
    if quads == "quadmesh":
        # The stator in two surfaces, teeth and yoke, split at the slot
        # bottoms: quadmesh inverts quadrilaterals at the reflex corners
        # where a slot's bottom meets its sides.
        e.append((occ.addDisk(0, 0, 0, motor.R_SLOT_BOTTOM, motor.R_SLOT_BOTTOM), 1.5,
                  Role("steel", "stator")))
    pitch = math.pi / motor.POLE_PAIRS
    for j in range(2 * motor.POLE_PAIRS):
        a0, a1 = (j - motor.MAGNET_ARC / 2) * pitch, (j + motor.MAGNET_ARC / 2) * pitch
        tag = b.surface([(*motor.polar(motor.R_YOKE, a0), False), (*motor.polar(motor.R_MAGNET, a0), True),
                         (*motor.polar(motor.R_MAGNET, a1), False), (*motor.polar(motor.R_YOKE, a1), True)])
        e.append((tag, 6, Role("magnet", f"magnet{j}", magnet="radial+" if j % 2 == 0 else "radial-",
                               moving=True)))
    layout = motor.coil_layout()
    for slot in range(motor.SLOTS):
        sigma = 2 * math.pi * (slot + .5) / motor.SLOTS
        opening, clockwise, counter = motor.slot_outlines(sigma)
        e.append((b.surface(opening), 7, Role("air", f"opening{slot}")))
        for outline, tooth, side in ((clockwise, slot, 1), (counter, (slot + 1) % motor.SLOTS, -1)):
            phase, polarity = layout[tooth]
            e.append((b.surface(outline), 8, Role("air", f"coil{slot}{'ab'[side < 0]}", "ABC"[phase],
                                                  side * polarity * motor.TURNS)))
    if near is None:
        expr = f"{scale} * Min(1.4e-3, 3.2e-4 + 0.12 * Abs(Sqrt(x*x + y*y) - {motor.R_BORE}))"

        def size(x, y):
            return scale * min(1.4e-3, 3.2e-4 + 0.12 * abs(math.hypot(x, y) - motor.R_BORE))
    else:
        expr = f"Min({scale * 1.4e-3}, {near * 3.2e-4} + 0.12 * Abs(Sqrt(x*x + y*y) - {motor.R_BORE}))"

        def size(x, y):
            return min(scale * 1.4e-3, near * 3.2e-4 + 0.12 * abs(math.hypot(x, y) - motor.R_BORE))
    g = build(e, (size, expr), half=half, quads=quads)
    gmsh.finalize()
    return g


# --------------------------------------------------------------------------
# vibestran decks and results.
# --------------------------------------------------------------------------

def table_cards(tid):
    flat = [f"{v:.10g}" for pair in steel_curve() for v in pair] + ["ENDT"]
    out = [f"TABLEBH,{tid}"]
    for k in range(0, len(flat), 8):
        out.append("," + ",".join(flat[k:k + 8]))
    return out


def vibestran_deck(g, control, bulk, motion_sets=False, period=None, axisymmetric=False):
    """The deck for geometry g: grids and elements, a PID per material and
    magnetization, ESETs of coils, the body and the moving cells, COIL2D and
    CIRCUIT cards. axisymmetric: MAGAXI, g's x and y being r and z (grids at
    (r, 0, z)). period: the MPERIOD card on FSETs 31 and 32, g's sides.
    Returns the text and the element IDs of each region."""
    pids, lines = {}, []
    materials = {"air": "MATMAG,1,1.", "iron": "MATMAG,2,1000.", "steel": "MATMAG,3,,1",
                 "magnet": f"MATMAG,4,1.05,,{motor.BR}"}
    mids = {"air": 1, "iron": 2, "steel": 3, "magnet": 4}
    cells = sorted(g.cells, key=lambda c: not c[0].moving)  # moving cells first
    regions = {}
    for eid, (role, tri) in enumerate(cells, start=1):
        regions.setdefault(role.region, []).append(eid)
        key = (role.material, role.magnet)
        if key not in pids:
            pid = 9 if role.material == "gap" else 10 + len(pids)
            pids[key] = pid
            if role.material == "gap":
                lines.append("PAIRGAP,9")
            elif role.magnet is None:
                lines.append(f"PMAG2D,{pid},{mids[role.material]}")
            elif role.magnet in ("radial+", "radial-"):
                lines.append(f"PMAG2D,{pid},4,100,{1 if role.magnet == 'radial+' else -1}")
            elif role.magnet in ("axial+", "axial-"):
                lines.append(f"PMAG2D,{pid},4,0,{3 if role.magnet == 'axial+' else -3}")
            else:
                lines.append(f"PMAG2D,{pid},4,0,1")
    text = ["SOL MAGSTAT", "CEND", *control, "BEGIN BULK",
            "MAGAXI,0" if axisymmetric else "MAG2D,0,{depth}",
            "CORD2C,100,,0.,0.,0.,0.,0.,1.", ",1.,0.,0.", *materials.values(), *lines,
            *table_cards(1), *bulk]
    used = sorted({n for _, t in cells for n in t})
    for n in used:
        x, y = g.nodes[n]
        text.append(f"GRID,{n},,{x:.17g},0.,{y:.17g}" if axisymmetric else
                    f"GRID,{n},,{x:.17g},{y:.17g},0.")
    for eid, (role, cell) in enumerate(cells, start=1):
        card = "CTRIA3" if len(cell) == 3 else "CQUAD4"
        text.append(f"{card},{eid},{pids[(role.material, role.magnet)]}," + ",".join(map(str, cell)))
    circuits = {}
    set_id = 1000
    for role in {c[0] for c in cells}:
        if role.circuit:
            set_id += 1
            text.append(f"ESET,{set_id}," + ",".join(map(str, regions[role.region])))
            text.append(f"COIL2D,{set_id},{set_id},{role.turns:.17g}")
            circuits.setdefault(role.circuit, []).append(set_id)
    names = sorted(circuits)
    for k, name in enumerate(names, start=1):
        text.append(f"CIRCUIT,{k},1," + ",".join(f"{s},1" for s in circuits[name]))
    body = [eid for eid, (role, _) in enumerate(cells, start=1) if role.body]
    if body:
        text.append("ESET,30," + ",".join(map(str, body)))
    if motion_sets:
        moving = [eid for eid, (role, _) in enumerate(cells, start=1) if role.moving]
        text.append(f"ESET,20,{moving[0]},THRU,{moving[-1]}")
        assert moving == list(range(moving[0], moving[-1] + 1))
    if period:
        # Each side edge with an element that owns it.
        owner = {}
        for eid, (_, cell) in enumerate(cells, start=1):
            for k in range(len(cell)):
                owner[frozenset((cell[k], cell[(k + 1) % len(cell)]))] = eid
        for side, a, b in g.side_edges:
            text.append(f"FSET,{30 + side},{owner[frozenset((a, b))]},{a},{b}")
        text.append(period)
    text.append("ENDDATA")
    return "\n".join(text) + "\n", {name: k for k, name in enumerate(names, start=1)}


def run_vibestran(deck_path, executable):
    start = time.perf_counter()
    subprocess.run([executable, deck_path.name], check=True, cwd=deck_path.parent,
                   stdout=subprocess.DEVNULL)
    (deck_path.parent / "seconds.txt").write_text(f"{time.perf_counter() - start:.2f}\n")
    return h5py.File(deck_path.with_suffix(".mag.vtkhdf"), "r")


# --------------------------------------------------------------------------
# FEMM Lua.
# --------------------------------------------------------------------------

def femm_age_band(g, r_in, r_out, half, size):
    """FEMM's air-gap element assumes evenly spaced nodes on both of its
    circles, the same number on each; it gives every AGE arc one side length,
    so circles made of arcs of unequal span (magnet faces and interpoles,
    tooth faces and slot openings) misregister. The usual FEMM drawing is
    used instead: meshed air rings over the outer and inner thirds of the gap
    and the AGE between two whole circles. The field problem is the same; the
    gap is air either way."""
    r1, r2 = r_in + (r_out - r_in) / 3, r_out - (r_out - r_in) / 3
    points = dict(g.points)

    def key(x, y):
        k = (round(x, 9), round(y, 9))
        points.setdefault(k, (x, y))
        return k
    segments = []
    for s in g.segments:
        if s[2] != "gapside":
            segments.append(s)
            continue
        # A cut of the half model across the gap: ring, no-mesh, ring pieces.
        sign = 1 if g.points[s[0]][0] + g.points[s[1]][0] > 0 else -1
        radii = [r_in, r1, r2, r_out]
        kinds = ["side1" if sign > 0 else "side2", "gapside", "side1" if sign > 0 else "side2"]
        for k in range(3):
            segments.append((key(sign * radii[k], 0.0), key(sign * radii[k + 1], 0.0), kinds[k]))
    arcs = [(a, b, angle, radius, mid, "inner" if kind == "age" else kind)
            for a, b, angle, radius, mid, kind in g.arcs]
    for r in (r1, r2):
        arcs.append((key(r, 0.0), key(-r, 0.0), 180.0, r, (0.0, r), "age"))
        if not half:
            arcs.append((key(-r, 0.0), key(r, 0.0), 180.0, r, (0.0, -r), "age"))
    labels = [lab for lab in g.labels if lab[2].material != "gap"]
    gap = next(lab[2] for lab in g.labels if lab[2].material == "gap")
    labels += [(0.0, (r1 + r2) / 2, gap, 0.0),
               (0.0, (r_in + r1) / 2, Role("air", "rotor gap ring"), min(size(0, r1), r1 - r_in)),
               (0.0, (r2 + r_out) / 2, Role("air", "stator gap ring"), min(size(0, r2), r_out - r2))]
    return dataclasses.replace(g, points=points, segments=segments, arcs=arcs, labels=labels)


def femm_drawing(g, depth, half, size, axisymmetric=False, pitch=False, periodic=False):
    """Lua that draws g, with its materials, circuits and boundaries.
    axisymmetric: FEMM's axi problem, g's x and y being r and z. half: g is
    the half above y = 0, anti-periodic across the cut; pitch: g's side 2
    is side 1 moved along y, anti-periodic, or periodic with periodic."""
    # Only the materials in use.
    used = {lab[2].material for lab in g.labels}
    definitions = {
        "air": 'mi_addmaterial("Air", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)',
        "iron": 'mi_addmaterial("Iron", 1000, 1000, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)',
        "steel": 'mi_addmaterial("Steel", 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)',
        "magnet": f'mi_addmaterial("Magnet", 1.05, 1.05, {motor.BR / (MU0 * 1.05):.17g}, 0, 0, 0, 0, 1, '
                  '0, 0, 0, 0, 0)'}
    out = [f'newdocument(0)',
           f'mi_probdef(0, "meters", "{"axi" if axisymmetric else "planar"}", 1e-9, {depth}, 30)',
           *(v for k, v in definitions.items() if k in used),
           'mi_addboundprop("A0", 0, 0, 0, 0, 0, 0, 0, 0, 0)',
           f'mi_addboundprop("AGE", 0, 0, 0, 0, 0, 0, 0, 0, {7 if half else 6})']
    if "steel" in used:
        out += [f'mi_addbhpoint("Steel", {bh:.17g}, {hh:.17g})' for bh, hh in steel_curve()[1:]]
    circuits = sorted({lab[2].circuit for lab in g.labels if lab[2].circuit})
    out += [f'mi_addcircprop("{c}", 0, 1)' for c in circuits]
    for x, y in g.points.values():
        out.append(f"mi_addnode({x:.17g}, {y:.17g})")
    pairs = []
    if half or pitch:
        # Each segment of the first side (x > 0 on y = 0, or the bottom)
        # with its image turned by 180 degrees (or moved up): an
        # anti-periodic boundary of its own.
        def span(seg):
            return sorted(round(g.points[k][0], 9) for k in seg[:2])
        firsts = [t for t in g.segments if t[2] == "side1"]
        for k, s in enumerate(firsts):
            image = sorted(-x for x in span(s)) if half else span(s)
            match = [t for t in g.segments if t[2] == "side2" and span(t) == image]
            assert len(match) == 1, s
            out.append(f'mi_addboundprop("ap{k}", 0, 0, 0, 0, 0, 0, 0, 0, {4 if periodic else 5})')
            pairs += [(s, f"ap{k}"), (match[0], f"ap{k}")]
    named = {id(s): name for s, name in pairs}
    for s in g.segments:
        (ax, ay), (bx, by) = g.points[s[0]], g.points[s[1]]
        out.append(f"mi_addsegment({ax:.17g}, {ay:.17g}, {bx:.17g}, {by:.17g})")
    for a, b, angle, radius, mid, kind in g.arcs:
        (ax, ay), (bx, by) = g.points[a], g.points[b]
        out.append(f"mi_addarc({ax:.17g}, {ay:.17g}, {bx:.17g}, {by:.17g}, {angle:.17g}, 1)")
    # Boundary conditions and the discretization of each curve.
    for s in g.segments:
        (ax, ay), (bx, by) = g.points[s[0]], g.points[s[1]]
        mx, my = (ax + bx) / 2, (ay + by) / 2
        prop = {"exterior": "A0"}.get(s[2], named.get(id(s), "<None>"))
        out += [f"mi_selectsegment({mx:.17g}, {my:.17g})",
                f'mi_setsegmentprop("{prop}", {size(mx, my):.6g}, 0, 0, 0)', "mi_clearselected()"]
    for a, b, angle, radius, mid, kind in g.arcs:
        prop = {"exterior": "A0", "age": "AGE"}.get(kind, "<None>")
        step = math.degrees(size(*mid) / radius)
        out += [f"mi_selectarcsegment({mid[0]:.17g}, {mid[1]:.17g})",
                f'mi_setarcsegmentprop({min(step, 5):.6g}, "{prop}", 0, 0)', "mi_clearselected()"]
    for x, y, role, mesh in g.labels:
        out.append(f"mi_addblocklabel({x:.17g}, {y:.17g})")
        out.append(f"mi_selectlabel({x:.17g}, {y:.17g})")
        material = {"air": "Air", "iron": "Iron", "steel": "Steel", "magnet": "Magnet"}.get(role.material)
        if material is None:
            out.append('mi_setblockprop("<No Mesh>", 1, 0, "<None>", 0, 0, 0)')
        else:
            direction = {"radial+": '"theta"', "radial-": '"theta+180"', "axial+": 90,
                         "axial-": 270}.get(role.magnet, role.magnet or 0)
            out.append(f'mi_setblockprop("{material}", 0, {mesh:.6g}, "{role.circuit or "<None>"}", '
                       f'{direction}, {1 if role.body else 0}, {role.turns:.17g})')
        out.append("mi_clearselected()")
    out.append('mi_saveas("model.fem")')
    return out


LUA_PRELUDE = r"""
results = openfile("results.txt", "w")
function put(name, ...)
  write(results, name)
  for k = 1, getn(arg) do write(results, format(" %.17g", arg[k])) end
  write(results, "\n")
end
function solve()
  mi_analyze(1)
  mi_loadsolution()
end
"""


def run_femm(lua, workdir, args):
    """Runs the script with femmcli on the remote host; returns the parsed
    results.txt (name -> list of rows of numbers) and femmcli's wall time in
    seconds. A script solved before, in any case of OUTPUT, is not solved
    again: OUTPUT/femm_cache holds each script's results and time."""
    text = "\n".join(lua) + "\n"
    (workdir / "case.lua").write_text(text)
    cache = workdir.parent / "femm_cache" / hashlib.sha256(text.encode()).hexdigest()[:16]
    if not (cache / "results.txt").exists():
        remote = f"~/xfemm-validation/{workdir.name}"
        subprocess.run(["ssh", args.femm_host, f"mkdir -p {remote}"], check=True)
        subprocess.run(["scp", "-q", str(workdir / "case.lua"), f"{args.femm_host}:{remote}/"], check=True)
        # femmcli's own wall time, measured on the host.
        subprocess.run(["ssh", args.femm_host,
                        f"cd {remote} && rm -f results.txt && s=$(date +%s.%N) && "
                        f"{args.femmcli} -q --lua-script=case.lua > femm.log 2>&1 && "
                        f"echo \"$(date +%s.%N) - $s\" | bc > seconds.txt"], check=True)
        cache.mkdir(parents=True, exist_ok=True)
        for name in ("results.txt", "seconds.txt"):
            subprocess.run(["scp", "-q", f"{args.femm_host}:{remote}/{name}", str(cache / name)], check=True)
    (workdir / "femm_results.txt").write_text((cache / "results.txt").read_text())
    seconds = float((cache / "seconds.txt").read_text())
    out = {}
    for line in (workdir / "femm_results.txt").read_text().splitlines():
        name, *values = line.split()
        out.setdefault(name, []).append([float(v) for v in values])
    return out, seconds


# --------------------------------------------------------------------------
# Core and magnet cases.
# --------------------------------------------------------------------------

CORE_CURRENTS = {"core": [("linear", 2.0)] + [("steel", i) for i in (0.5, 1, 2, 4, 8, 16)],
                 "magnet": [("steel", i) for i in (-4.0, 0.0, 4.0)]}
GAP_POINT = (-0.0225, 0.05075)  # middle of the left leg's gap


def core_case(name, level, out, args):
    scale = LEVELS[level]
    g = core_geometry(scale, magnet=name == "magnet")
    results = {"vibestran": [], "femm": []}
    variants = CORE_CURRENTS[name]
    # One deck and one FEMM script per material model: "linear" has MUR
    # 1000 iron in place of the steel curve.
    for material in sorted({m for m, _ in variants}):
        workdir = out / f"{name}_{level}_{material}"
        workdir.mkdir(parents=True, exist_ok=True)
        currents = [i for m, i in variants if m == material]
        swap = (lambda r: dataclasses.replace(r, material="iron") if r.material == "steel" else r) \
            if material == "linear" else (lambda r: r)
        geo = dataclasses.replace(g, cells=[(swap(r), t) for r, t in g.cells],
                                  labels=[(x, y, swap(r), m) for x, y, r, m in g.labels])
        control = ["MPROBE = ALL"]
        bulk = ["PARAM,MAGTOL,1e-10", "MFORCE,1,BODY,30,0,1",
                f"MPROBE,1,0,{GAP_POINT[0]},{GAP_POINT[1]},0."]
        for k, current in enumerate(currents, start=1):
            control += [f"SUBCASE {k}", f"  LOAD = {k if current else 0}"]
            if current:
                bulk.append(f"ICIRC,{k},1,{current:.17g}")
        deck, _ = vibestran_deck(geo, control, bulk)
        path = workdir / "core.bdf"
        path.write_text(deck.replace("{depth}", "0.1"))
        with run_vibestran(path, args.vibestran) as h5:
            for k, current in enumerate(currents, start=1):
                s = h5[f"MAGSTAT/subcases/{k}"]
                b = s["probes/B_T"][()][0]
                force = s["forces/force_N"][()][0]
                results["vibestran"].append({
                    "material": material, "current": current,
                    "linkage": float(s["circuits/linkage_Wb_turn"][()][0]),
                    "force_x": float(force[0]), "force_y": float(force[1]),
                    "b_gap": float(np.hypot(b[0], b[1])), "energy": float(s.attrs["energy_J"]),
                    "cells": len(geo.cells)})
        lua = femm_drawing(geo, 0.1, False, lambda x, y: core_size(x, y, scale))
        lua.append(LUA_PRELUDE)
        for current in currents:
            lua += [f'mi_modifycircprop("coil", 1, {current:.17g})', "solve()",
                    'ic, vc, flux = mo_getcircuitproperties("coil")',
                    "mo_groupselectblock(1)", "fx = mo_blockintegral(18)", "fy = mo_blockintegral(19)",
                    "mo_clearblock()",
                    f"a, b1, b2 = mo_getpointvalues({GAP_POINT[0]}, {GAP_POINT[1]})",
                    "mo_groupselectblock()", "w = mo_blockintegral(2)", "mo_clearblock()",
                    f'put("state", {current:.17g}, flux, fx, fy, b1, b2, w, mo_numelements())',
                    "mo_close()"]
        lua += ["closefile(results)", "quit()"]
        for row in run_femm(lua, workdir, args)[0]["state"]:
            current, linkage, fx, fy, b1, b2, energy, elements = row
            results["femm"].append({"material": material, "current": current, "linkage": linkage,
                                    "force_x": fx, "force_y": fy, "b_gap": math.hypot(b1, b2),
                                    "energy": energy, "cells": int(elements)})
    return results


def core_size(x, y, scale):
    dx = max(abs(x) - 0.03, 0)
    return scale * min(6e-3, 2.5e-4 + 0.15 * max(0, math.hypot(dx, y - 0.05075) - 0.001))


# --------------------------------------------------------------------------
# Tubular stack (axisymmetric).
# --------------------------------------------------------------------------

# MAGNETICS_ROADMAP.md's tubular reference motor, static: three 20 mm N35
# magnets (r 6 mm) alternating along the axis inside a 0.75 mm aluminium
# tube, a 1 mm gap, nine 6.67 mm coils of 88 turns (r 7.75 to 12.5 mm) in
# the sequence A, -C, B, -A, C, -B, A, -C, B, and a 1.5 mm steel sleeve
# around them (the roadmap leaves back iron open; the sleeve makes the
# comparison saturate). x is r and y is z, in an air box r < 60 mm,
# |z| < 100 mm held at A = 0. The mover (magnets and tube) is the force body.
TUBE_POLE = 20e-3
TUBE_OFFSETS = [k * 1e-3 for k in range(21)]          # mover offsets along z, a pole pitch
TUBE_CURRENTS = {"A": 3.0, "B": -1.5, "C": -1.5}         # the loaded state, A
TUBE_TURNS = 88
TUBE_PROBE_R = 7.25e-3                                  # the middle of the gap
TUBE_PROBE_Z = np.arange(-40e-3, 40.1e-3, 2e-3)
TUBE_FORCE_LAYER = 3  # MFORCE BODY layers: the stress surface three cells into the gap
# The field map at offset 0: cell centers of a 0.1 mm (r) by 0.2 mm (z) grid,
# off the material boundaries, where both solvers' B is sampled.
TUBE_MAP_R = np.arange(0.05e-3, 20e-3, 0.1e-3)
TUBE_MAP_Z = np.arange(-49.9e-3, 50e-3, 0.2e-3)


def back_emf(offsets, linkage):
    """The back-EMF per unit speed, -d lambda / dz in V per m/s, from the
    linkage at the offsets (second-order differences, the same for both
    solvers)."""
    return -np.gradient(np.asarray(linkage), np.asarray(offsets), edge_order=2)


def tubular_size(x, y, scale):
    """Fine at the gap (r 6 to 7.75 mm), coarser away from it."""
    return scale * min(2.5e-3, 2.5e-4 + 0.15 * max(0.0, 6e-3 - x, x - 7.75e-3))


# The pitch model: the same stack continued without end, one pole pitch
# from z = -10 mm (a coil boundary, so every coil is whole: -A, C, -B) to
# 10 mm, anti-periodic (MPERIOD SHIFT, FEMM anti-periodic boundaries).
TUBE_PITCH_START = -TUBE_POLE / 2
TUBE_PITCH_PROBE_Z = np.arange(-9.5e-3, 9.6e-3, 1e-3)  # off the sides


def tubular_geometry(scale, offset, pitch=False, gap=False):
    """The static stack, or with pitch one pitch of the endless stack. gap:
    the gap's air (r 6.75 to 7.75 mm) is a region of its own, the air-gap
    element's (PAIRGAP 9)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("tubular")
    b = Builder()
    mm = 1e-3
    e = [(b.rectangle(0, -100 * mm, 60 * mm, 100 * mm), 1, Role("air", "air")),
         (b.rectangle(12.5 * mm, -40 * mm, 14 * mm, 40 * mm), 2, Role("steel", "sleeve"))]
    width = TUBE_POLE / 3
    for k, (phase, sign) in enumerate([("A", 1), ("C", -1), ("B", 1), ("A", -1), ("C", 1),
                                       ("B", -1), ("A", 1), ("C", -1), ("B", 1)]):
        z0 = -1.5 * TUBE_POLE + k * width
        e.append((b.rectangle(7.75 * mm, z0, 12.5 * mm, z0 + width), 3,
                  Role("air", f"coil{k}", phase, sign * TUBE_TURNS)))
    e.append((b.rectangle(6 * mm, -1.5 * TUBE_POLE + offset, 6.75 * mm, 1.5 * TUBE_POLE + offset), 4,
              Role("air", "tube", moving=True, body=True)))
    if gap:
        e.append((b.rectangle(6.75 * mm, -100 * mm, 7.75 * mm, 100 * mm), 3, Role("gap", "gap")))
    for j in range(-1, 4) if pitch else range(3):
        z0 = -1.5 * TUBE_POLE + j * TUBE_POLE + offset
        e.append((b.rectangle(0, z0, 6 * mm, z0 + TUBE_POLE), 5,
                  Role("magnet", f"magnet{j}", magnet="axial+" if j % 2 == 0 else "axial-",
                       moving=True, body=True)))
    expr = f"{scale} * Min(2.5e-3, 2.5e-4 + 0.15 * Max(0, Max(6e-3 - x, x - 7.75e-3)))"
    g = build(e, (lambda x, y: tubular_size(x, y, scale), expr),
              pitch=(TUBE_PITCH_START, TUBE_POLE) if pitch else None)
    gmsh.finalize()
    return g


def tubular_case(level, out, args, pitch=False):
    """At each mover offset, no load and TUBE_CURRENTS: axial force on the
    mover, phase linkages, energy and B along the gap, from both solvers.
    pitch: one anti-periodic pitch of the endless stack, per pitch (MPERIOD
    SECTORS 1), FEMM's force also as a stress line integral along the gap."""
    scale = LEVELS[level]
    probes = TUBE_PITCH_PROBE_Z if pitch else TUBE_PROBE_Z
    results = {"vibestran": [], "femm": [], "offsets": TUBE_OFFSETS}
    for offset in TUBE_OFFSETS:
        g = tubular_geometry(scale, offset, pitch)
        workdir = out / f"tubular{'_pitch' if pitch else ''}_{level}_{round(offset * 1e3):02d}mm"
        workdir.mkdir(parents=True, exist_ok=True)
        control = ["MPROBE = ALL"]
        bulk = ["PARAM,MAGTOL,1e-10", f"MFORCE,1,BODY,30,0,{TUBE_FORCE_LAYER}",
                *(f"MPROBE,{k},0,{TUBE_PROBE_R:.17g},0.,{z:.17g}"
                  for k, z in enumerate(probes, start=1))]
        period = f"MPERIOD,1,ANTI,31,32,0,1,{TUBE_POLE:.17g}" if pitch else None
        deck, circuit_ids = vibestran_deck(g, control, bulk, period=period, axisymmetric=True)
        loads = [f"ICIRC,1,{circuit_ids[c]},{i:.17g}" for c, i in TUBE_CURRENTS.items()]
        deck = deck.replace("MPROBE = ALL\n", "MPROBE = ALL\nSUBCASE 1\n  LABEL = NOLOAD\n"
                            "SUBCASE 2\n  LABEL = LOADED\n  LOAD = 1\n", 1)
        deck = deck.replace("ENDDATA", "\n".join(loads) + "\nENDDATA")
        path = workdir / "tubular.bdf"
        path.write_text(deck)
        with run_vibestran(path, args.vibestran) as h5:
            for k, state in enumerate(("noload", "loaded"), start=1):
                sub = h5[f"MAGSTAT/subcases/{k}"]
                b = sub["probes/B_T"][()]                         # (probes, 3)
                linkage = sub["circuits/linkage_Wb_turn"][()]     # (circuits,)
                results["vibestran"].append({
                    "offset": offset, "state": state,
                    "force_z": float(sub["forces/force_N"][()][0][2]),
                    "linkage": {c: float(linkage[circuit_ids[c] - 1]) for c in "ABC"},
                    "energy": float(sub.attrs["energy_J"]),
                    "br": b[:, 0].tolist(), "bz": b[:, 2].tolist(), "cells": len(g.cells),
                    "seconds": float((workdir / "seconds.txt").read_text())})
        lua = femm_drawing(g, 0, False, lambda x, y: tubular_size(x, y, scale), axisymmetric=True,
                           pitch=pitch)
        lua.append(LUA_PRELUDE)
        for state, currents in (("noload", {c: 0.0 for c in "ABC"}), ("loaded", TUBE_CURRENTS)):
            lua += [f'mi_modifycircprop("{c}", 1, {i:.17g})' for c, i in currents.items()]
            lua += ["solve()", 'ia, va, fa = mo_getcircuitproperties("A")',
                    'ib, vb, fb = mo_getcircuitproperties("B")', 'ic, vc, fc = mo_getcircuitproperties("C")',
                    "mo_groupselectblock(1)", "fz = mo_blockintegral(19)", "mo_clearblock()",
                    "mo_groupselectblock()", "w = mo_blockintegral(2)", "mo_clearblock()",
                    f'put("{state}", fz, fa, fb, fc, w, mo_numelements())']
            if pitch:
                # Maxwell stress along the middle of the gap, side to side.
                z0, z1 = TUBE_PITCH_START, TUBE_PITCH_START + TUBE_POLE
                lua += [f"mo_addcontour({TUBE_PROBE_R:.17g}, {z0:.17g})",
                        f"mo_addcontour({TUBE_PROBE_R:.17g}, {z1:.17g})",
                        "l1, l2 = mo_lineintegral(3)", "mo_clearcontour()",
                        f'put("{state}_line", l1, l2)']
            for z in probes:
                lua += [f"a, b1, b2 = mo_getpointvalues({TUBE_PROBE_R:.17g}, {z:.17g})",
                        f'put("{state}_gap", b1, b2)']
            if offset == 0 and not pitch:
                lua += [f"for i = 0, {len(TUBE_MAP_R) - 1} do",
                        f"  for j = 0, {len(TUBE_MAP_Z) - 1} do",
                        f"    a, b1, b2 = mo_getpointvalues({TUBE_MAP_R[0]:.17g} + i * {1e-4:.17g}, "
                        f"{TUBE_MAP_Z[0]:.17g} + j * {2e-4:.17g})",
                        f'    put("{state}_map", a, b1, b2)', "  end", "end"]
            lua.append("mo_close()")
        lua += ["closefile(results)", "quit()"]
        raw, seconds = run_femm(lua, workdir, args)
        if offset == 0 and not pitch:
            # (r, z, [A_phi, B_r, B_z]) for tubular_field_plot. FEMM's axi
            # potential is the flux through the circle, 2 pi r A_phi.
            maps = {state: np.array(raw.pop(f"{state}_map")).reshape(len(TUBE_MAP_R), len(TUBE_MAP_Z), 3)
                    for state in ("noload", "loaded")}
            for m in maps.values():
                m[..., 0] /= 2 * np.pi * TUBE_MAP_R[:, None]
            np.savez(workdir / "femm_map.npz", **maps)
            results["map"] = {state: map_difference(vibestran_map(workdir / "tubular.mag.vtkhdf", k), maps[state])
                              for k, state in enumerate(("noload", "loaded"), start=1)}
        for state in ("noload", "loaded"):
            fz, fa, fb, fc, w, elements = raw[state][0]
            gap = np.array(raw[f"{state}_gap"])
            results["femm"].append({"offset": offset, "state": state, "force_z": fz,
                                    "linkage": {"A": fa, "B": fb, "C": fc}, "energy": w,
                                    "br": gap[:, 0].tolist(), "bz": gap[:, 1].tolist(),
                                    "cells": int(elements), "seconds": seconds})
            if pitch:
                # The contour's normal points out of the mover: the force on it is minus.
                results["femm"][-1]["force_line"] = -raw[f"{state}_line"][0][1]
    return results


def tubular_motion_case(level, out, args):
    """One deck of the endless stack's pitch at offset 0, its gap the air-gap
    element, MOTION TRANSLATE sliding the mover to each of TUBE_OFFSETS,
    without current and with TUBE_CURRENTS: at each position the element's
    thrust on the mover and each phase's linkage and linkage rate
    d lambda / dz (the back-EMF per unit speed, by reciprocity, at the
    position). FEMM's results at the same offsets are tubular_pitch's."""
    scale = LEVELS[level]
    g = tubular_geometry(scale, 0.0, pitch=True, gap=True)
    workdir = out / f"tubular_motion_{level}"
    workdir.mkdir(parents=True, exist_ok=True)
    step = TUBE_OFFSETS[1] - TUBE_OFFSETS[0]
    control = ["MOTION = 1", "MSTEP = ALL", "BFIELD = NONE"]
    bulk = ["PARAM,MAGTOL,1e-10",
            f"MOTION,1,20,0,TRANSLATE,{TUBE_OFFSETS[0]:.17g},{step:.17g},{len(TUBE_OFFSETS)}"]
    period = f"MPERIOD,1,ANTI,31,32,0,1,{TUBE_POLE:.17g}"
    deck, circuit_ids = vibestran_deck(g, control, bulk, motion_sets=True, period=period,
                                       axisymmetric=True)
    loads = [f"ICIRC,1,{circuit_ids[c]},{i:.17g}" for c, i in TUBE_CURRENTS.items()]
    deck = deck.replace("BFIELD = NONE\n", "BFIELD = NONE\nSUBCASE 1\n  LABEL = NOLOAD\n"
                        "SUBCASE 2\n  LABEL = LOADED\n  LOAD = 1\n", 1)
    deck = deck.replace("ENDDATA", "\n".join(loads) + "\nENDDATA")
    path = workdir / "tubular.bdf"
    path.write_text(deck)
    results = {"offsets": TUBE_OFFSETS, "cells": len(g.cells), "vibestran": []}
    with run_vibestran(path, args.vibestran) as h5:
        for k, state in enumerate(("noload", "loaded"), start=1):
            sub = h5[f"MAGSTAT/subcases/{k}"]
            positions = sub["positions_m"][()]
            assert np.allclose(positions, TUBE_OFFSETS, atol=1e-15), positions
            force = sub["motion/force_N"][()]
            linkage = sub["circuits/linkage_Wb_turn"][()]       # (positions, circuits)
            rate = sub["circuits/linkage_rate_Wb_per_m"][()]
            for j, offset in enumerate(TUBE_OFFSETS):
                results["vibestran"].append({
                    "offset": offset, "state": state, "force_z": float(force[j]),
                    "linkage": {c: float(linkage[j, circuit_ids[c] - 1]) for c in "ABC"},
                    "rate": {c: float(rate[j, circuit_ids[c] - 1]) for c in "ABC"}})
    results["seconds"] = float((workdir / "seconds.txt").read_text())
    return results


# The finite tubular motor of tools/magnetic/tubular_finite_example.py: one
# set of three coils (A, -C, B; z -10 to 10 mm, 88 turns, r 7.75 to 12.5 mm)
# on a rod of five alternating magnets (z -50 to 50 mm at offset 0) in the
# 0.75 mm tube, in a 200 mm slice of space that repeats along the axis
# (vibestran MPERIOD PERIODIC SHIFT 0.2, FEMM periodic boundaries), r < 50 mm
# held at A = 0. "steel": 1 mm teeth either side of each coil and a 1.5 mm
# shell (r 12.5 to 14 mm), the dense steel curve; "air": the coils in air.
FINITE_PERIOD = 0.2
FINITE_OUTER = 0.05
FINITE_OFFSETS = [k * 2e-3 for k in range(-10, 11)]       # one electrical period, 2 mm apart
FINITE_CURRENTS = {"A": 15.0, "B": -7.5, "C": -7.5}      # the loaded state, A
FINITE_VARIANTS = ("steel", "air")
# FEMM's back-EMF at each position: a central difference of its no-load
# linkages, the rod moved this far either way and solved again (truncation
# about 0.1% of the peak; 2 mm differences of the sweep itself, 5 to 8%).
FINITE_EMF_STEP = 0.25e-3


def tubular_finite_geometry(scale, offset, steel, gap=False):
    """The finite motor with the rod at offset. gap: the gap's air (r 6.75 to
    7.75 mm, the whole period) is the air-gap element's (PAIRGAP 9). The
    moving part is everything inside the gap: magnets, tube and the air
    beyond the rod's ends."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("tubular_finite")
    b = Builder()
    mm, half, width = 1e-3, FINITE_PERIOD / 2, TUBE_POLE / 3
    e = [(b.rectangle(0, -half, FINITE_OUTER, half), 1, Role("air", "air")),
         (b.rectangle(0, -half, 6.75 * mm, half), 2, Role("air", "rod air", moving=True)),
         (b.rectangle(6.75 * mm, -half, 7.75 * mm, half), 3,
          Role("gap", "gap") if gap else Role("air", "gap air")),
         (b.rectangle(6 * mm, -50 * mm + offset, 6.75 * mm, 50 * mm + offset), 3,
          Role("air", "tube", moving=True, body=True))]
    if steel:
        e.append((b.rectangle(7.75 * mm, -1.5 * width - 0.5 * mm, 14 * mm, 1.5 * width + 0.5 * mm), 3,
                  Role("steel", "stator")))
    for k, (phase, sign) in enumerate([("A", 1), ("C", -1), ("B", 1)]):
        z0 = -1.5 * width + k * width + 0.5 * mm
        e.append((b.rectangle(7.75 * mm, z0, 12.5 * mm, z0 + width - 1 * mm), 4,
                  Role("air", f"coil{k}", phase, sign * TUBE_TURNS)))
    for j in range(5):
        z0 = -50 * mm + j * TUBE_POLE + offset
        e.append((b.rectangle(0, z0, 6 * mm, z0 + TUBE_POLE), 5,
                  Role("magnet", f"magnet{j}", magnet="axial+" if j % 2 == 0 else "axial-",
                       moving=True, body=True)))
    expr = f"{scale} * Min(2.5e-3, 2.5e-4 + 0.15 * Max(0, Max(6e-3 - x, x - 7.75e-3)))"
    g = build(e, (lambda x, y: tubular_size(x, y, scale), expr), pitch=(-half, FINITE_PERIOD))
    gmsh.finalize()
    return g


def tubular_finite_case(variant, level, out, args):
    """The finite motor at FINITE_OFFSETS, without current and with
    FINITE_CURRENTS: vibestran's one MOTION TRANSLATE deck through the tube
    air-gap element (thrust and linkage rate at each position) against
    FEMM's solve of each offset's own geometry (the weighted stress tensor
    force on the magnets and tube). FEMM's no-load back-EMF per unit speed
    at each position is the central difference of its linkages at
    +-FINITE_EMF_STEP, two more geometries and solves."""
    scale = LEVELS[level]
    steel = variant == "steel"
    results = {"offsets": FINITE_OFFSETS, "vibestran": [], "femm": []}
    g = tubular_finite_geometry(scale, 0.0, steel, gap=True)
    workdir = out / f"tubular_finite_{variant}_{level}"
    workdir.mkdir(parents=True, exist_ok=True)
    step = FINITE_OFFSETS[1] - FINITE_OFFSETS[0]
    control = ["MOTION = 1", "MSTEP = ALL", "BFIELD = NONE",
               "SUBCASE 1", "  LABEL = NOLOAD", "SUBCASE 2", "  LABEL = LOADED", "  LOAD = 1"]
    bulk = ["PARAM,MAGTOL,1e-10",
            f"MOTION,1,20,0,TRANSLATE,{FINITE_OFFSETS[0]:.17g},{step:.17g},{len(FINITE_OFFSETS)}"]
    period = f"MPERIOD,1,PERIODIC,31,32,0,1,{FINITE_PERIOD:.17g}"
    deck, circuit_ids = vibestran_deck(g, control, bulk, motion_sets=True, period=period,
                                       axisymmetric=True)
    loads = [f"ICIRC,1,{circuit_ids[c]},{i:.17g}" for c, i in FINITE_CURRENTS.items()]
    deck = deck.replace("ENDDATA", "\n".join(loads) + "\nENDDATA")
    path = workdir / "tubular_finite.bdf"
    path.write_text(deck)
    with run_vibestran(path, args.vibestran) as h5:
        for k, state in enumerate(("noload", "loaded"), start=1):
            sub = h5[f"MAGSTAT/subcases/{k}"]
            assert np.allclose(sub["positions_m"][()], FINITE_OFFSETS, atol=1e-15)
            force = sub["motion/force_N"][()]
            linkage = sub["circuits/linkage_Wb_turn"][()]       # (positions, circuits)
            rate = sub["circuits/linkage_rate_Wb_per_m"][()]
            for j, offset in enumerate(FINITE_OFFSETS):
                results["vibestran"].append({
                    "offset": offset, "state": state, "force_z": float(force[j]),
                    "linkage": {c: float(linkage[j, circuit_ids[c] - 1]) for c in "ABC"},
                    "rate": {c: float(rate[j, circuit_ids[c] - 1]) for c in "ABC"}})
    results["cells"] = len(g.cells)
    results["seconds"] = float((workdir / "seconds.txt").read_text())
    femm_seconds = 0.0
    for offset in FINITE_OFFSETS:
        g = tubular_finite_geometry(scale, offset, steel)
        where = out / f"tubular_finite_{variant}_{level}_{round(offset * 1e3):+03d}mm"
        where.mkdir(parents=True, exist_ok=True)
        lua = femm_drawing(g, 0, False, lambda x, y: tubular_size(x, y, scale), axisymmetric=True,
                           pitch=True, periodic=True)
        lua.append(LUA_PRELUDE)
        for state, currents in (("noload", {c: 0.0 for c in "ABC"}), ("loaded", FINITE_CURRENTS)):
            lua += [f'mi_modifycircprop("{c}", 1, {i:.17g})' for c, i in currents.items()]
            lua += ["solve()", 'ia, va, fa = mo_getcircuitproperties("A")',
                    'ib, vb, fb = mo_getcircuitproperties("B")', 'ic, vc, fc = mo_getcircuitproperties("C")',
                    "mo_groupselectblock(1)", "fz = mo_blockintegral(19)", "mo_clearblock()",
                    f'put("{state}", fz, fa, fb, fc, mo_numelements())', "mo_close()"]
        lua += ["closefile(results)", "quit()"]
        raw, seconds = run_femm(lua, where, args)
        femm_seconds += seconds
        shifted = []
        for shift in (-FINITE_EMF_STEP, FINITE_EMF_STEP):
            g = tubular_finite_geometry(scale, offset + shift, steel)
            there = out / f"{where.name}_{'minus' if shift < 0 else 'plus'}"
            there.mkdir(parents=True, exist_ok=True)
            lua = femm_drawing(g, 0, False, lambda x, y: tubular_size(x, y, scale), axisymmetric=True,
                               pitch=True, periodic=True)
            lua += [LUA_PRELUDE, "solve()", 'ia, va, fa = mo_getcircuitproperties("A")',
                    'ib, vb, fb = mo_getcircuitproperties("B")', 'ic, vc, fc = mo_getcircuitproperties("C")',
                    'put("noload", fa, fb, fc)', "mo_close()", "closefile(results)", "quit()"]
            raw_shift, seconds = run_femm(lua, there, args)
            femm_seconds += seconds
            shifted.append(raw_shift["noload"][0])
        for state in ("noload", "loaded"):
            fz, fa, fb, fc, elements = raw[state][0]
            results["femm"].append({"offset": offset, "state": state, "force_z": fz,
                                    "linkage": {"A": fa, "B": fb, "C": fc}, "cells": int(elements)})
        results["femm"][-2]["emf"] = {c: -(shifted[1][k] - shifted[0][k]) / (2 * FINITE_EMF_STEP)
                                      for k, c in enumerate("ABC")}
    results["femm_seconds"] = femm_seconds
    return results


# --------------------------------------------------------------------------
# Motor.
# --------------------------------------------------------------------------

ELECTRICAL = 360.0 / motor.POLE_PAIRS        # mechanical degrees per electrical period
COGGING = 360.0 / math.lcm(motor.SLOTS, 2 * motor.POLE_PAIRS)
THETA0 = 15.0 / motor.POLE_PAIRS             # phase A's d axis (15 electrical degrees)
SWEEPS = {"rated": (ELECTRICAL / 24, 24, motor.PEAK), "noload": (ELECTRICAL / 24, 24, 0.0),
          "cogging": (COGGING / 30, 30, 0.0)}
GAP_ANGLES = np.arange(0, 360, 2.0)
# Where B is sampled in the gap: in the middle of FEMM's meshed stator-side
# air ring (see femm_age_band), inside vibestran's air-gap element. xfemm's
# mo_getgapb is not used: it returns the AGE field scaled by 1/100 (and,
# without xfemm-validation.patch, only B_t).
GAP_RADIUS = motor.R_BORE - (motor.R_BORE - motor.R_MAGNET) / 6


def phase_currents(position, peak):
    """DRIVE SINE at gamma = 0: i_k = -I sin(theta_e - 2 pi k / 3)."""
    theta = math.radians(motor.POLE_PAIRS * (position - THETA0))
    return [-peak * math.sin(theta - 2 * math.pi * k / 3) for k in range(3)]


def motor_deck(g, half):
    """The motor deck for geometry g: the SWEEPS as MOTION subcases (DRIVE
    for the loaded ones) and gap probes at GAP_RADIUS. Returns the deck and
    the probe angles."""
    control, bulk = [], ["PARAM,MAGTOL,1e-10"]
    for k, (name, (step, count, peak)) in enumerate(SWEEPS.items(), start=1):
        control += [f"SUBCASE {k}", f"  LABEL = {name.upper()}", f"  MOTION = {k}", "  MSTEP = ALL",
                    "  BFIELD = NONE", f"  MPROBE = {'ALL' if name != 'cogging' else 'NONE'}"]
        bulk.append(f"MOTION,{k},20,0,ROTATE,0.,{step:.17g},{count}")
        if name != "cogging":
            control.append(f"  DRIVE = {k}")
            bulk += [f"DRIVE,{k},SINE,{motor.POLE_PAIRS},{peak:.17g},0.,{THETA0:.17g}", ",1,2,3"]
    # A half model is sampled over its half and extended anti-periodically.
    angles = GAP_ANGLES[GAP_ANGLES < 180] if half else GAP_ANGLES
    for k, angle in enumerate(angles, start=1):
        x, y = GAP_RADIUS * math.cos(math.radians(angle)), GAP_RADIUS * math.sin(math.radians(angle))
        bulk.append(f"MPROBE,{k},0,{x:.17g},{y:.17g},0.")
    deck, circuit_ids = vibestran_deck(g, control, bulk, motion_sets=True,
                                       period="MPERIOD,1,ANTI,31,32,0,2" if half else None)
    assert circuit_ids == {"A": 1, "B": 2, "C": 3}
    return deck.replace("{depth}", str(motor.DEPTH)), angles


def motor_results(h5, angles, half):
    """Torque, phase linkage and the gap's radial B of each sweep."""
    vib = {}
    for k, name in enumerate(SWEEPS, start=1):
        s = h5[f"MAGSTAT/subcases/{k}"]
        vib[name] = {"positions": s["positions_deg"][()].tolist(),
                     "torque": s["motion/torque_Nm"][()].tolist(),
                     "linkage": s["circuits/linkage_Wb_turn"][()].tolist()}
        if "probes/B_T" in s:
            b = s["probes/B_T"][()][0]
            t = np.radians(angles)
            br = b[:, 0] * np.cos(t) + b[:, 1] * np.sin(t)
            vib[name]["gap_br"] = (np.concatenate([br, -br]) if half else br).tolist()
    return vib


def motor_case(variant, level, out, args):
    """vibestran with each air-gap method of --airgap (AGE: "vibestran",
    BAND: "vibestran_band") and FEMM with its AGE, on the level's mesh."""
    half = variant == "half"
    workdir = out / f"motor_{variant}_{level}"
    workdir.mkdir(parents=True, exist_ok=True)
    g = motor_geometry(half=half, **MOTOR_LEVELS[level])
    deck, angles = motor_deck(g, half)
    result = {}
    for method in args.airgap:
        rundir = workdir if method == "AGE" else workdir / method.lower()
        rundir.mkdir(exist_ok=True)
        path = rundir / "motor.bdf"
        path.write_text(deck if method == "AGE" else
                        deck.replace("BEGIN BULK\n", f"BEGIN BULK\nPARAM,AIRGAP,{method}\n", 1))
        with run_vibestran(path, args.vibestran) as h5:
            vib = motor_results(h5, angles, half)
        vib["cells"] = len(g.cells)
        vib["quads"] = sum(len(c) == 4 for _, c in g.cells)
        vib["seconds"] = float((rundir / "seconds.txt").read_text())
        result["vibestran" if method == "AGE" else f"vibestran_{method.lower()}"] = vib

    def whole_circle(br):
        return np.concatenate([br, -br]) if half else br
    radius = GAP_RADIUS
    size = g.size
    lua = femm_drawing(femm_age_band(g, motor.R_MAGNET, motor.R_BORE, half, size), motor.DEPTH, half, size)
    lua.append(LUA_PRELUDE)
    for name, (step, count, peak) in SWEEPS.items():
        for k in range(count):
            position = k * step
            currents = phase_currents(position, peak)
            lua += [f'mi_modifyboundprop("AGE", 10, {position:.17g})']
            lua += [f'mi_modifycircprop("{p}", 1, {i:.17g})' for p, i in zip("ABC", currents)]
            lua += ["solve()", 'i1, v1, fa = mo_getcircuitproperties("A")',
                    'i2, v2, fb = mo_getcircuitproperties("B")', 'i3, v3, fc = mo_getcircuitproperties("C")',
                    f'put("{name}", {position:.17g}, mo_gapintegral("AGE", 0), fa, fb, fc, mo_numelements())']
            if k == 0 and name != "cogging":
                for a in angles:
                    x, y = radius * math.cos(math.radians(a)), radius * math.sin(math.radians(a))
                    lua += [f"a, b1, b2 = mo_getpointvalues({x:.17g}, {y:.17g})",
                            f'put("{name}_gap", {a:g}, b1, b2)']
            lua.append("mo_close()")
    lua += ["closefile(results)", "quit()"]
    femm_raw, seconds = run_femm(lua, workdir, args)
    femm = {"cells": int(femm_raw["rated"][0][5]), "seconds": seconds}
    for name in SWEEPS:
        rows = np.array(femm_raw[name])
        femm[name] = {"positions": rows[:, 0].tolist(), "torque": rows[:, 1].tolist(),
                      "linkage": rows[:, 2:5].tolist()}
        if f"{name}_gap" in femm_raw:
            rows = np.array(femm_raw[f"{name}_gap"])
            t = np.radians(rows[:, 0])
            femm[name]["gap_br"] = whole_circle(rows[:, 1] * np.cos(t) + rows[:, 2] * np.sin(t)).tolist()
    return {**result, "femm": femm}


# --------------------------------------------------------------------------
# Report.
# --------------------------------------------------------------------------

def rel(a, b):
    """a against b, in percent of |b|."""
    return 100 * (a - b) / abs(b)


def harmonic(values, order):
    """Amplitude of harmonic `order` of samples spread uniformly over one
    period of the sampled function."""
    v = np.asarray(values, dtype=float)
    k = np.arange(len(v))
    return 2 * abs(np.sum(v * np.exp(-2j * np.pi * order * k / len(v)))) / len(v)


def core_rows(data, case, level):
    d = data.get(f"{case}_{level}")
    return [] if d is None else list(zip(d["vibestran"], d["femm"]))


CORE_METRICS = [("linkage", "linkage (Wb-turn)"), ("force_y", "armature F_y (N)"),
                ("b_gap", "gap B magnitude (T)"), ("energy", "energy (J)")]


def core_report(data, case):
    lines = []
    for level in LEVELS:
        rows = core_rows(data, case, level)
        if not rows:
            continue
        v0, f0 = rows[0]
        lines += [f"### {case}, {level} mesh ({v0['cells']} vibestran triangles, "
                  f"{f0['cells']} FEMM triangles)", "",
                  "| material | I (A) | " + " | ".join(f"{t}: vibestran / FEMM / diff %" for _, t in CORE_METRICS)
                  + " | F_x / abs F_y % (vib, FEMM) |",
                  "|---|---:|" + "---:|" * (len(CORE_METRICS) + 1)]
        for v, f in rows:
            cells = [f"{v[k]:.5g} / {f[k]:.5g} / {rel(v[k], f[k]):+.2f}" for k, _ in CORE_METRICS]
            fx = f"{100 * v['force_x'] / abs(v['force_y']):+.3f}, {100 * f['force_x'] / abs(f['force_y']):+.3f}"
            lines.append(f"| {v['material']} | {v['current']:g} | " + " | ".join(cells) + f" | {fx} |")
        lines.append("")
    coarse, fine = core_rows(data, case, "coarse"), core_rows(data, case, "fine")
    if coarse and fine:
        lines += [f"### {case}, coarse to fine change (%)", "",
                  "| material | I (A) | " + " | ".join(f"{t}: vibestran / FEMM" for _, t in CORE_METRICS) + " |",
                  "|---|---:|" + "---:|" * len(CORE_METRICS)]
        for (vc, fc), (vf, ff) in zip(coarse, fine):
            cells = [f"{rel(vf[k], vc[k]):+.2f} / {rel(ff[k], fc[k]):+.2f}" for k, _ in CORE_METRICS]
            lines.append(f"| {vc['material']} | {vc['current']:g} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def tubular_back_emf(d):
    """Each solver's no-load back-EMF per unit speed by phase, at the offsets."""
    return {s: {c: back_emf(d["offsets"], [r["linkage"][c] for r in d[s] if r["state"] == "noload"])
                for c in "ABC"} for s in ("vibestran", "femm")}


def tubular_report(data, case="tubular"):
    lines = []
    probes = TUBE_PITCH_PROBE_Z if case == "tubular_pitch" else TUBE_PROBE_Z
    levels = [lvl for lvl in LEVELS if f"{case}_{lvl}" in data]
    for level in levels:
        d = data[f"{case}_{level}"]
        v0, f0 = d["vibestran"][0], d["femm"][0]
        lines += [f"### {level} mesh ({v0['cells']} vibestran / {f0['cells']} FEMM triangles at offset 0)", "",
                  "| offset (mm) | state | force F_z (N): vibestran / FEMM / diff % | "
                  "linkage A (Wb-turn) | linkage B | linkage C | energy (J) |",
                  "|---:|---|---:|---:|---:|---:|---:|"]
        for v, f in zip(d["vibestran"], d["femm"]):
            def cell(a, b):
                return f"{a:.5g} / {b:.5g} / {rel(a, b):+.2f}"
            if round(v["offset"] * 1e3) % 4:
                continue
            lines.append(f"| {v['offset'] * 1e3:.0f} | {v['state']} | {cell(v['force_z'], f['force_z'])} | "
                         + " | ".join(cell(v["linkage"][c], f["linkage"][c]) for c in "ABC")
                         + f" | {cell(v['energy'], f['energy'])} |")
        lines += ["", f"Every fourth of the {len(d['offsets'])} offsets; the ranges below and in "
                  f"{case}.png cover all of them.", ""]
        forces = {s: {state: np.array([r["force_z"] for r in d[s] if r["state"] == state])
                      for state in ("noload", "loaded")} for s in ("vibestran", "femm")}
        # Both forces cross zero, so differences are against each state's largest |F|.
        for state, name in (("loaded", "Loaded"), ("noload", "Detent (no-load)")):
            diff = np.abs(forces["vibestran"][state] - forces["femm"][state])
            peak = np.abs(forces["femm"][state]).max()
            lines.append(f"{name} force: largest difference {diff.max():.3f} N, {100 * diff.max() / peak:.2f}% "
                         f"of FEMM's largest |F_z| ({peak:.3f} N).")
            if "force_line" in d["femm"][0]:
                line = np.array([r["force_line"] for r in d["femm"] if r["state"] == state])
                lines.append(f"  Against FEMM's stress line integral along the middle of the gap, side "
                             f"to side: {np.abs(forces['vibestran'][state] - line).max():.3f} N; FEMM's "
                             f"two forces differ by up to {np.abs(forces['femm'][state] - line).max():.3f} N.")
        lines.append("")
        emf = tubular_back_emf(d)
        lines += ["No-load back-EMF per unit speed, -d lambda / dz from the linkages at the offsets "
                  "(V per m/s): vibestran / FEMM peak, and the largest difference over the offsets "
                  "in percent of FEMM's peak.", "",
                  "| phase | peak | largest difference (%) |", "|---|---:|---:|"]
        for c in "ABC":
            v, f = emf["vibestran"][c], emf["femm"][c]
            peak = np.abs(f).max()
            lines.append(f"| {c} | {np.abs(v).max():.4g} / {peak:.4g} | "
                         f"{100 * np.abs(v - f).max() / peak:.2f} |")
        lines.append("")
        worst = max(np.max(np.abs(np.array(v[k]) - np.array(f[k]))) / np.max(np.abs(f[k]))
                    for v, f in zip(d["vibestran"], d["femm"]) for k in ("br", "bz"))
        rms = max(np.sqrt(np.mean((np.array(v["br"]) - np.array(f["br"])) ** 2
                                  + (np.array(v["bz"]) - np.array(f["bz"])) ** 2))
                  / np.sqrt(np.mean(np.array(f["br"]) ** 2 + np.array(f["bz"]) ** 2))
                  for v, f in zip(d["vibestran"], d["femm"]))
        lines += [f"B along the gap (r = {TUBE_PROBE_R * 1e3:g} mm, z {probes[0] * 1e3:g} to "
                  f"{probes[-1] * 1e3:g} mm, {len(probes)} points): "
                  f"largest RMS difference over the states {100 * rms:.2f}% of FEMM's RMS |B|; largest "
                  f"pointwise difference of B_r or B_z {100 * worst:.2f}% of FEMM's largest, at the "
                  "magnet junctions, where pointwise B of first-order elements is least accurate.", ""]
        if "map" in d:
            lines += [f"Field map at offset 0 ({len(TUBE_MAP_R)} x {len(TUBE_MAP_Z)} points, r < 20 mm, "
                      "|z| < 50 mm, tubular_field.png): RMS |B| of the difference in percent of FEMM's RMS "
                      "|B|, no load / loaded: " + "; ".join(
                          f"{name} {100 * d['map']['noload'][name]:.2f} / {100 * d['map']['loaded'][name]:.2f}"
                          for name in ("map", "gap", "sleeve")) + ". FEMM's B is smoothed between "
                      "elements, vibestran's is each cell's.", ""]
        # Each solver's refinement change, for the force.
        if level == "fine" and f"{case}_coarse" in data:
            c = data[f"{case}_coarse"]
            ce = tubular_back_emf(c)
            change = {s: max(np.abs(emf[s][p] - ce[s][p]).max() / np.abs(emf[s][p]).max()
                             for p in "ABC") for s in ("vibestran", "femm")}
            lines += [f"Coarse to fine change of the back-EMF, largest over the offsets and phases in "
                      f"percent of the phase's peak: vibestran {100 * change['vibestran']:.2f}%, FEMM "
                      f"{100 * change['femm']:.2f}%.", ""]
            lines += ["Coarse to fine change of the force, vibestran / FEMM (%):", "",
                      "| offset (mm) | no load | loaded |", "|---:|---:|---:|"]
            for k, offset in enumerate(d["offsets"]):
                if round(offset * 1e3) % 4:
                    continue
                row = []
                for state_k in (2 * k, 2 * k + 1):
                    row.append(" / ".join(
                        f"{rel(d[s][state_k]['force_z'], c[s][state_k]['force_z']):+.2f}"
                        for s in ("vibestran", "femm")))
                lines.append(f"| {offset * 1e3:.0f} | " + " | ".join(row) + " |")
            lines.append("")
    return lines


def anti_periodic_back_emf(offsets, linkage):
    """-d lambda / dz from linkages at offsets spanning one anti-periodic
    pitch, both ends included (lambda(z + pitch) = -lambda(z)): the spectral
    derivative of the series continued over the period of two pitches,
    exact for the harmonics the samples resolve."""
    lam = np.asarray(linkage)
    full = np.concatenate([lam[:-1], -lam[:-1]])
    period = 2 * (offsets[-1] - offsets[0])
    k = 2 * np.pi * np.fft.fftfreq(len(full), d=period / len(full))
    return -np.real(np.fft.ifft(1j * k * np.fft.fft(full)))[:len(lam)]


def tubular_motion_report(data):
    """The MOTION TRANSLATE sweep through the air-gap element against FEMM's
    and vibestran's meshed-gap solves of tubular_pitch, offset by offset."""
    lines = []
    for level in (lvl for lvl in LEVELS if f"tubular_motion_{lvl}" in data
                  and f"tubular_pitch_{lvl}" in data):
        m, p = data[f"tubular_motion_{level}"], data[f"tubular_pitch_{level}"]
        runs = {"vibestran MOTION, the element's thrust": m["vibestran"],
                "vibestran, gap meshed, MFORCE": p["vibestran"], "FEMM, weighted stress tensor": p["femm"]}
        force = {name: {state: np.array([r["force_z"] for r in rows if r["state"] == state])
                        for state in ("noload", "loaded")} for name, rows in runs.items()}
        femm = force["FEMM, weighted stress tensor"]
        peak = np.abs(femm["loaded"]).max()
        lines += [f"### {level} mesh ({m['cells']} vibestran cells, the gap's included; "
                  f"{p['femm'][0]['cells']} FEMM triangles at offset 0)", "",
                  f"Force on the mover over the 21 positions. The slotless stator has no cogging, so "
                  f"the no-load force is each method's error; the loaded difference is from FEMM, in "
                  f"percent of FEMM's largest loaded |F_z| ({peak:.3f} N).", "",
                  "| force | no load: largest abs F_z (N) | loaded: largest difference from FEMM |",
                  "|---|---:|---:|"]
        for name, f in force.items():
            diff = np.abs(f["loaded"] - femm["loaded"]).max()
            lines.append(f"| {name} | {np.abs(f['noload']).max():.4f} | "
                         + ("" if f is femm else f"{diff:.4f} N, {100 * diff / peak:.2f}%") + " |")
        # Back-EMF: the element's rate at each position against the linkages'
        # spectral derivatives.
        def linkage(rows, c):
            return [r["linkage"][c] for r in rows if r["state"] == "noload"]
        lines += ["", "No-load back-EMF per unit speed, -d lambda / dz (V per m/s). vibestran "
                  "MOTION's is the element's linkage rate at each position; the references are the "
                  "spectral derivatives of the linkages at the 21 offsets, continued anti-periodically "
                  "over two pitches. Largest difference over the positions in percent of FEMM's peak:",
                  "", "| phase | FEMM peak | MOTION rate vs FEMM | MOTION rate vs its own linkage | "
                  "meshed vibestran vs FEMM |", "|---|---:|---:|---:|---:|"]
        for c in "ABC":
            rate = -np.array([r["rate"][c] for r in m["vibestran"] if r["state"] == "noload"])
            ref = anti_periodic_back_emf(m["offsets"], linkage(p["femm"], c))
            own = anti_periodic_back_emf(m["offsets"], linkage(m["vibestran"], c))
            meshed = anti_periodic_back_emf(m["offsets"], linkage(p["vibestran"], c))
            top = np.abs(ref).max()
            lines.append(f"| {c} | {top:.4g} | {100 * np.abs(rate - ref).max() / top:.3f} | "
                         f"{100 * np.abs(rate - own).max() / top:.4f} | "
                         f"{100 * np.abs(meshed - ref).max() / top:.3f} |")
        static = sum(r["seconds"] for r in p["vibestran"]) / 2  # each run held both states
        lines += ["", f"vibestran's wall time: the MOTION deck {m['seconds']:.1f} s for 21 positions in "
                  f"two subcases; the meshed decks {static:.1f} s for the same 21 offsets, one deck each.",
                  ""]
        if level == "fine" and "tubular_motion_coarse" in data:
            coarse = np.array([r["force_z"] for r in data["tubular_motion_coarse"]["vibestran"]
                               if r["state"] == "loaded"])
            change = np.abs(force["vibestran MOTION, the element's thrust"]["loaded"] - coarse).max()
            lines += [f"Coarse to fine change of the loaded MOTION thrust: largest {change:.4f} N, "
                      f"{100 * change / peak:.2f}% of FEMM's largest |F_z|.", ""]
    return lines


def tubular_finite_report(data):
    """The finite motor's MOTION sweep against FEMM's solve per offset, for
    each variant and level."""
    lines = []
    for variant in FINITE_VARIANTS:
        for level in (lvl for lvl in LEVELS if f"tubular_finite_{variant}_{lvl}" in data):
            r = data[f"tubular_finite_{variant}_{level}"]
            offsets = np.array(r["offsets"])

            def rows(solver, state, quantity, phase=None):
                return np.array([(x[quantity][phase] if phase else x[quantity])
                                 for x in r[solver] if x["state"] == state])
            peak = np.abs(rows("femm", "loaded", "force_z")).max()
            lines += [f"### {'With steel' if variant == 'steel' else 'No steel'}, {level} mesh "
                      f"({r['cells']} vibestran cells, the gap's included; "
                      f"{r['femm'][0]['cells']} FEMM triangles at offset 0)", "",
                      f"Force on the rod (magnets and tube) at the {len(offsets)} positions, "
                      f"vibestran minus FEMM; percentages of FEMM's largest loaded |F_z| "
                      f"({peak:.3f} N).", "",
                      "| state | FEMM range (N) | vibestran range (N) | largest difference |",
                      "|---|---:|---:|---:|"]
            for state in ("noload", "loaded"):
                v, f = rows("vibestran", state, "force_z"), rows("femm", state, "force_z")
                diff = np.abs(v - f).max()
                lines.append(f"| {'no load' if state == 'noload' else 'loaded'} | "
                             f"{f.min():.3f} to {f.max():.3f} | {v.min():.3f} to {v.max():.3f} | "
                             f"{diff:.4f} N, {100 * diff / peak:.2f}% |")
            lines += ["", "Phase linkages (largest difference over the positions, in percent of "
                      "FEMM's largest |linkage| of the phase), and the no-load back-EMF per unit "
                      "speed, -d lambda / dz, at each position: vibestran's linkage rate from the "
                      "position's own solve, against FEMM's central difference of its linkages with "
                      f"the rod moved {FINITE_EMF_STEP * 1e3:g} mm either way (largest difference in "
                      "percent of FEMM's peak).", "",
                      "| phase | linkage, no load | linkage, loaded | back-EMF peak (V per m/s) | "
                      "back-EMF difference |", "|---|---:|---:|---:|---:|"]
            for c in "ABC":
                cells = []
                for state in ("noload", "loaded"):
                    v, f = rows("vibestran", state, "linkage", c), rows("femm", state, "linkage", c)
                    cells.append(f"{100 * np.abs(v - f).max() / np.abs(f).max():.3f}%")
                ref = rows("femm", "noload", "emf", c)
                rate = -rows("vibestran", "noload", "rate", c)
                top = np.abs(ref).max()
                lines.append(f"| {c} | {cells[0]} | {cells[1]} | {top:.4g} | "
                             f"{100 * np.abs(rate - ref).max() / top:.3f}% |")
            lines += ["", f"Wall time: vibestran's MOTION deck {r['seconds']:.1f} s for "
                      f"{len(offsets)} positions in two subcases (local); FEMM "
                      f"{r['femm_seconds']:.0f} s for its {4 * len(offsets)} solves.", ""]
            if level == "fine" and f"tubular_finite_{variant}_coarse" in data:
                c = data[f"tubular_finite_{variant}_coarse"]
                for solver, name in (("vibestran", "vibestran"), ("femm", "FEMM")):
                    fine = rows(solver, "loaded", "force_z")
                    coarse = np.array([x["force_z"] for x in c[solver] if x["state"] == "loaded"])
                    change = np.abs(fine - coarse).max()
                    lines.append(f"- Coarse to fine change of {name}'s loaded force: largest "
                                 f"{change:.4f} N, {100 * change / peak:.2f}%.")
                lines.append("")
    return lines


def motor_metrics(r, half_femm_scale=1.0):
    """Scalar measures of one solver's motor results. half_femm_scale
    multiplies FEMM's linkage in a half model (its circuits hold half the
    coils)."""
    p = motor.POLE_PAIRS
    rated, noload, cog = r["rated"], r["noload"], r["cogging"]
    la = np.asarray(rated["linkage"])[:, 0] * half_femm_scale
    l0 = np.asarray(noload["linkage"])[:, 0] * half_femm_scale
    out = {"rated mean torque (N m)": float(np.mean(rated["torque"])),
           "rated phase A linkage, fundamental (Wb-turn)": harmonic(la, 1),
           "no-load phase A linkage, fundamental (Wb-turn)": harmonic(l0, 1),
           "cogging torque p-p (N m)": float(np.ptp(cog["torque"]))}
    if "gap_br" in noload:
        out[f"no-load gap B_r, harmonic {p} (T)"] = harmonic(noload["gap_br"], p)
    return out


def vibestran_runs(r):
    """The vibestran results of one motor case: (label, results), the AGE's
    first."""
    return [(k.replace("vibestran_", "").upper() if k != "vibestran" else "AGE", v)
            for k, v in sorted(r.items(), key=lambda kv: kv[0] != "vibestran")
            if k.startswith("vibestran")]


def motor_report(data):
    lines = []
    keys = [k for k in (f"motor_{v}_{lvl}" for v in ("whole", "half") for lvl in MOTOR_LEVELS) if k in data]
    if not keys:
        return lines
    table = {}
    for key in keys:
        half = "_half_" in key
        r = data[key]
        table[key] = (motor_metrics(r["vibestran"]), motor_metrics(r["femm"], 2.0 if half else 1.0),
                      r["vibestran"]["cells"], r["femm"]["cells"])
    names = list(next(iter(table.values()))[0])
    lines += ["vibestran's cells are triangles, or quadrilaterals at the graded level; FEMM's are "
              "triangles.", "",
              "| case | vibestran gap | cells (vib / FEMM) | " + " | ".join(f"{n}: vibestran / FEMM / diff %" for n in names)
              + " |", "|---|---|---:|" + "---:|" * len(names)]
    for key in keys:
        r, f = data[key], table[key][1]
        for method, run in vibestran_runs(r):
            v = motor_metrics(run)
            cells = [f"{v[n]:.5g} / {f[n]:.5g} / {rel(v[n], f[n]):+.2f}" for n in names]
            lines.append(f"| {key[6:]} | {method} | {run['cells']} / {r['femm']['cells']} | "
                         + " | ".join(cells) + " |")
    lines.append("")
    timed = [k for k in keys if "seconds" in data[k]["femm"]]
    if timed:
        lines += ["Wall time of the 78 positions (s): vibestran on the machine running this script, "
                  "femmcli (single-threaded; each position remeshes, solves, writes and reloads its "
                  "solution) on --femm-host:", "",
                  "| case | " + " | ".join(f"vibestran {m}" for m, _ in vibestran_runs(data[timed[0]]))
                  + " | FEMM |", "|---|" + "---:|" * (len(vibestran_runs(data[timed[0]])) + 1)]
        for key in timed:
            lines.append(f"| {key[6:]} | " + " | ".join(f"{run['seconds']:.1f}" for _, run in vibestran_runs(data[key]))
                         + f" | {data[key]['femm']['seconds']:.1f} |")
        lines.append("")
    # Pointwise curve differences, as a fraction of the curve's scale.
    lines += ["Largest pointwise difference between the solvers, as a percentage of the FEMM curve's "
              "largest magnitude:", "",
              "| case | rated torque | rated phase A linkage | no-load phase A linkage | cogging torque "
              "| no-load gap B_r |", "|---|---:|---:|---:|---:|---:|"]
    for key in keys:
        r, s = data[key], 2.0 if "_half_" in key else 1.0

        def worst(a, b):
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            return f"{100 * np.max(np.abs(a - b)) / np.max(np.abs(b)):.2f}"
        v, f = r["vibestran"], r["femm"]
        lines.append(f"| {key[6:]} | {worst(v['rated']['torque'], f['rated']['torque'])} | "
                     f"{worst(np.asarray(v['rated']['linkage'])[:, 0], s * np.asarray(f['rated']['linkage'])[:, 0])} | "
                     f"{worst(np.asarray(v['noload']['linkage'])[:, 0], s * np.asarray(f['noload']['linkage'])[:, 0])} | "
                     f"{worst(v['cogging']['torque'], f['cogging']['torque'])} | "
                     f"{worst(v['noload']['gap_br'], f['noload']['gap_br'])} |")
    lines.append("")
    # Each solver's half model against its whole model.
    pairs = [lvl for lvl in MOTOR_LEVELS if f"motor_whole_{lvl}" in table and f"motor_half_{lvl}" in table]
    if pairs:
        lines += ["Half model against the whole model, each solver (%):", "",
                  "| level | " + " | ".join(f"{n}: vibestran / FEMM" for n in names) + " |",
                  "|---|" + "---:|" * len(names)]
        for lvl in pairs:
            vw, fw, _, _ = table[f"motor_whole_{lvl}"]
            vh, fh, _, _ = table[f"motor_half_{lvl}"]
            lines.append(f"| {lvl} | " + " | ".join(f"{rel(vh[n], vw[n]):+.3f} / {rel(fh[n], fw[n]):+.3f}"
                                                   for n in names) + " |")
        lines.append("")
    return lines


# Categorical slots 1 and 2 of the validated default palette, and its ink.
COLORS = {"vibestran": "#2a78d6", "FEMM": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"


def styled_axes(fig, rows, cols):
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    return axes


PHASE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1 to 3
FIELD_RAMP = ("#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b")  # blue, sequential
DIFFERENCE_RAMP = ("#fbe3d6", "#f4a780", "#eb6834", "#b8461b", "#7a2e10")      # orange, sequential


def vibestran_map(path, subcase):
    """vibestran's field from its VTKHDF at the TUBE_MAP points: A_phi
    (linear on each triangle) and B (constant on it), as (r, z, 3)."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    with h5py.File(path) as f:
        block = f[f"VTKHDF/SUBCASE_{subcase}"]
        points = block["Points"][()]
        offsets = block["Offsets"][()]
        assert np.all(np.diff(offsets) == 3), "the tubular mesh is triangles"
        triangles = block["Connectivity"][()].reshape(-1, 3)
        a = block["PointData/A_normal_Wb_per_m"][()]
        b = block["CellData/B_T"][()]
    mesh = Triangulation(points[:, 0], points[:, 2], triangles)
    r, z = np.meshgrid(TUBE_MAP_R, TUBE_MAP_Z, indexing="ij")
    cell = mesh.get_trifinder()(r, z)
    assert np.all(cell >= 0), "every map point is in the mesh"
    return np.stack([np.asarray(LinearTriInterpolator(mesh, a)(r, z)), b[cell, 0], b[cell, 2]], axis=-1)


def map_difference(vib, femm):
    """RMS |B| of vibestran minus FEMM over the map, the gap and the sleeve,
    relative to FEMM's RMS |B| there."""
    r, z = np.meshgrid(TUBE_MAP_R, TUBE_MAP_Z, indexing="ij")
    inside = np.abs(z) < 40e-3
    regions = {"map": np.ones_like(r, dtype=bool), "gap": inside & (r > 6.75e-3) & (r < 7.75e-3),
               "sleeve": inside & (r > 12.5e-3) & (r < 14e-3)}
    d = np.hypot(vib[..., 1] - femm[..., 1], vib[..., 2] - femm[..., 2])
    b = np.hypot(femm[..., 1], femm[..., 2])
    return {name: float(np.sqrt(np.mean(d[m] ** 2) / np.mean(b[m] ** 2))) for name, m in regions.items()}


def tubular_field_plot(workdir, level, path):
    """|B| with flux lines (contours of r A_phi, which is the flux through
    the circle over 2 pi) from each solver at offset 0, and |B| of their
    difference, without and with current. Both are sampled at the same
    points: FEMM by mo_getpointvalues, vibestran from its VTKHDF."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    femm = np.load(workdir / "femm_map.npz")
    field = LinearSegmentedColormap.from_list("field", FIELD_RAMP)
    difference = LinearSegmentedColormap.from_list("difference", DIFFERENCE_RAMP)
    r, z = TUBE_MAP_R * 1e3, TUBE_MAP_Z * 1e3
    flux = TUBE_MAP_R[:, None]
    fig = plt.figure(figsize=(9, 11), facecolor=SURFACE)
    axes = fig.subplots(6, 1, sharex=True)
    for k, (state, label) in enumerate((("noload", "no current"), ("loaded", "A 3 A, B = C -1.5 A"))):
        maps = {"vibestran": vibestran_map(workdir / "tubular.mag.vtkhdf", k + 1), "FEMM": femm[state]}
        bmax = max(np.hypot(m[..., 1], m[..., 2]).max() for m in maps.values())
        levels = np.linspace(*np.percentile(flux * maps["FEMM"][..., 0], [0.5, 99.5]), 25)
        for row, (name, m) in enumerate(maps.items()):
            ax = axes[3 * k + row]
            image = ax.pcolormesh(z, r, np.hypot(m[..., 1], m[..., 2]), cmap=field, vmin=0, vmax=bmax,
                                  shading="nearest", rasterized=True)
            ax.contour(z, r, flux * m[..., 0], levels=levels, colors=INK, linewidths=0.5)
            ax.set_title(f"{name}, {label}: |B| (T) and flux lines", loc="left")
            fig.colorbar(image, ax=ax, pad=0.01, fraction=0.03)
        d = maps["vibestran"] - maps["FEMM"]
        ax = axes[3 * k + 2]
        image = ax.pcolormesh(z, r, np.maximum(np.hypot(d[..., 1], d[..., 2]), 1e-4), cmap=difference,
                              norm=LogNorm(1e-3, 1), shading="nearest", rasterized=True)
        ax.set_title(f"|B| of vibestran minus FEMM, {label} (T)", loc="left")
        fig.colorbar(image, ax=ax, pad=0.01, fraction=0.03)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_ylabel("r (mm)")
        ax.tick_params(colors=MUTED)
    axes[-1].set_xlabel("z (mm)")
    fig.suptitle(f"Tubular stack at offset 0, {level} mesh", x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def series(ax, x, y, solver, label=None):
    style = dict(color=COLORS[solver], linewidth=2, label=label or solver)
    if solver == "FEMM":
        ax.plot(x, y, linestyle="--", marker="s", markersize=4, markerfacecolor="none", **style)
    else:
        ax.plot(x, y, marker="o", markersize=4, **style)


def plots(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "legend.frameon": False})
    written = []
    level = "fine" if "core_fine" in data else "coarse"
    cases = [c for c in ("core", "magnet") if f"{c}_{level}" in data]
    if cases:
        fig = plt.figure(figsize=(9, 3.2 * len(cases)), facecolor=SURFACE)
        axes = styled_axes(fig, len(cases), 2)
        for row, case in zip(axes, cases):
            rows = [(v, f) for v, f in core_rows(data, case, level) if v["material"] == "steel"]
            current = [v["current"] for v, _ in rows]
            for ax, key, title in ((row[0], "force_y", "armature force F_y (N)"),
                                   (row[1], "linkage", "coil linkage (Wb-turn)")):
                series(ax, current, [v[key] for v, _ in rows], "vibestran")
                series(ax, current, [f[key] for _, f in rows], "FEMM")
                ax.set_title(f"{case}, steel, {level} mesh: {title}", loc="left")
                ax.set_xlabel("coil current (A)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out / "core.png", dpi=150)
        written.append("core.png")
        plt.close(fig)
    for case, title, probes in (("tubular", "Tubular stack", TUBE_PROBE_Z),
                                ("tubular_pitch", "One anti-periodic pitch of the endless tubular stack",
                                 TUBE_PITCH_PROBE_Z)):
        tube_level = next((lvl for lvl in ("fine", "coarse") if f"{case}_{lvl}" in data), None)
        tube = data[f"{case}_{tube_level}"] if tube_level else None
        if not tube:
            continue
        fig = plt.figure(figsize=(9, 6.6), facecolor=SURFACE)
        axes = styled_axes(fig, 2, 2)
        offsets = np.array(tube["offsets"]) * 1e3
        for state, label in (("loaded", "A 3 A, B = C -1.5 A"), ("noload", "no current")):
            for solver, name in (("vibestran", "vibestran"), ("femm", "FEMM")):
                series(axes[0, 0], offsets, [r["force_z"] for r in tube[solver] if r["state"] == state], name,
                       f"{name}, {label}")
        axes[0, 0].set_title("axial force on the mover (N)", loc="left")
        axes[0, 0].set_xlabel("mover offset (mm)")
        axes[0, 0].legend(fontsize=7)
        for solver, name in (("vibestran", "vibestran"), ("femm", "FEMM")):
            series(axes[0, 1], probes * 1e3, tube[solver][0]["br"], name)
        axes[0, 1].set_title(f"B_r at r = {TUBE_PROBE_R * 1e3:g} mm, offset 0, no current (T)", loc="left")
        axes[0, 1].set_xlabel("z (mm)")
        # Back-EMF: colour is the phase, line style the solver.
        emf = tubular_back_emf(tube)
        for c, color in zip("ABC", PHASE_COLORS):
            for solver, style in (("vibestran", dict(linestyle="-")),
                                  ("femm", dict(linestyle="--", marker="s", markersize=4,
                                                markerfacecolor="none"))):
                axes[1, 0].plot(offsets, emf[solver][c], color=color, linewidth=2,
                                label=f"{c}, {'vibestran' if solver == 'vibestran' else 'FEMM'}", **style)
            axes[1, 0].annotate(c, (offsets[-1], emf["vibestran"][c][-1]), xytext=(4, 0),
                                textcoords="offset points", va="center", color=INK)
            axes[1, 1].plot(offsets, emf["vibestran"][c] - emf["femm"][c], color=color, linewidth=2,
                            marker="o", markersize=4, label=c)
        axes[1, 0].set_title("no-load back-EMF per unit speed (V per m/s)", loc="left")
        axes[1, 0].legend(fontsize=7, ncol=3)
        axes[1, 1].set_title("back-EMF, vibestran minus FEMM (V per m/s)", loc="left")
        axes[1, 1].legend(fontsize=7, title="phase", title_fontsize=7)
        for ax in axes[1]:
            ax.set_xlabel("mover offset (mm)")
        fig.suptitle(f"{title}, {tube_level} mesh", x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / f"{case}.png", dpi=150)
        written.append(f"{case}.png")
        plt.close(fig)
        workdir = out / f"{case}_{tube_level}_00mm"
        if (workdir / "femm_map.npz").exists():
            tubular_field_plot(workdir, tube_level, out / "tubular_field.png")
            written.append("tubular_field.png")
    motion_level = next((lvl for lvl in ("fine", "coarse") if f"tubular_motion_{lvl}" in data
                         and f"tubular_pitch_{lvl}" in data), None)
    if motion_level:
        m, p = data[f"tubular_motion_{motion_level}"], data[f"tubular_pitch_{motion_level}"]
        fig = plt.figure(figsize=(9, 6.6), facecolor=SURFACE)
        axes = styled_axes(fig, 2, 2)
        offsets = np.array(m["offsets"]) * 1e3
        for ax, state, label in ((axes[0, 0], "loaded", "A 3 A, B = C -1.5 A"),
                                 (axes[0, 1], "noload", "no current")):
            series(ax, offsets, [r["force_z"] for r in m["vibestran"] if r["state"] == state],
                   "vibestran", "vibestran MOTION, AGE thrust")
            series(ax, offsets, [r["force_z"] for r in p["femm"] if r["state"] == state], "FEMM",
                   "FEMM, a solve per offset")
            ax.set_title(f"axial force on the mover, {label} (N)", loc="left")
            ax.set_xlabel("mover position (mm)")
            ax.legend(fontsize=7)
        for c, color in zip("ABC", PHASE_COLORS):
            rate = -np.array([r["rate"][c] for r in m["vibestran"] if r["state"] == "noload"])
            femm = anti_periodic_back_emf(m["offsets"], [r["linkage"][c] for r in p["femm"]
                                                         if r["state"] == "noload"])
            axes[1, 0].plot(offsets, rate, color=color, linewidth=2, label=f"{c}, vibestran rate")
            axes[1, 0].plot(offsets, femm, color=color, linewidth=2, linestyle="--", marker="s",
                            markersize=4, markerfacecolor="none", label=f"{c}, FEMM")
            axes[1, 0].annotate(c, (offsets[-1], rate[-1]), xytext=(4, 0), textcoords="offset points",
                                va="center", color=INK)
            axes[1, 1].plot(offsets, rate - femm, color=color, linewidth=2, marker="o",
                            markersize=4, label=c)
        axes[1, 0].set_title("no-load back-EMF per unit speed (V per m/s)", loc="left")
        axes[1, 0].legend(fontsize=7, ncol=3)
        axes[1, 1].set_title("back-EMF, vibestran minus FEMM (V per m/s)", loc="left")
        axes[1, 1].legend(fontsize=7, title="phase", title_fontsize=7)
        for ax in axes[1]:
            ax.set_xlabel("mover position (mm)")
        fig.suptitle(f"MOTION TRANSLATE through the tube air-gap element, one pitch, {motion_level} mesh",
                     x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / "tubular_motion.png", dpi=150)
        written.append("tubular_motion.png")
        plt.close(fig)
    finite_level = next((lvl for lvl in ("fine", "coarse")
                         if all(f"tubular_finite_{v}_{lvl}" in data for v in FINITE_VARIANTS)), None)
    if finite_level:
        runs = {v: data[f"tubular_finite_{v}_{finite_level}"] for v in FINITE_VARIANTS}
        fig = plt.figure(figsize=(9, 6.6), facecolor=SURFACE)
        axes = styled_axes(fig, 2, 2)
        offsets = np.array(FINITE_OFFSETS) * 1e3
        for column, variant in enumerate(FINITE_VARIANTS):
            r = runs[variant]
            ax = axes[0, column]
            for state, solver, name in (("loaded", "vibestran", "vibestran MOTION, loaded"),
                                        ("loaded", "femm", "FEMM, loaded"),
                                        ("noload", "vibestran", "vibestran MOTION, no load"),
                                        ("noload", "femm", "FEMM, no load")):
                y = [x["force_z"] for x in r[solver] if x["state"] == state]
                series(ax, offsets, y, "FEMM" if solver == "femm" else "vibestran", name)
                if state == "noload":
                    ax.lines[-1].set_alpha(0.5)
            ax.set_title(f"force on the rod, {'with steel' if variant == 'steel' else 'no steel'} (N)",
                         loc="left")
            ax.legend(fontsize=7)
            ax = axes[1, column]
            for c, color in zip("ABC", PHASE_COLORS):
                rate = -np.array([x["rate"][c] for x in r["vibestran"] if x["state"] == "noload"])
                femm = [x["emf"][c] for x in r["femm"] if x["state"] == "noload"]
                ax.plot(offsets, rate, color=color, linewidth=2, label=f"{c}, vibestran rate")
                ax.plot(offsets, femm, color=color, linewidth=2, linestyle="--", marker="s",
                        markersize=4, markerfacecolor="none", label=f"{c}, FEMM, +-0.25 mm")
            ax.set_title(f"no-load back-EMF, {'with steel' if variant == 'steel' else 'no steel'} "
                         "(V per m/s)", loc="left")
            ax.legend(fontsize=7, ncol=2)
        for ax in axes.flat:
            ax.set_xlabel("rod position (mm)")
        fig.suptitle(f"Finite tubular motor (one coil set, five magnets), {finite_level} mesh: loaded "
                     "A 15 A, B = C -7.5 A", x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / "tubular_finite.png", dpi=150)
        written.append("tubular_finite.png")
        plt.close(fig)
    key = next((k for k in (f"motor_whole_{lvl}" for lvl in ("graded", "fine", "coarse")) if k in data), None)
    if key:
        r = data[key]
        fig = plt.figure(figsize=(9, 6.4), facecolor=SURFACE)
        axes = styled_axes(fig, 2, 2)
        panels = [(axes[0, 0], "rated", "torque", "rated torque (N m)", "rotor position (deg)"),
                  (axes[0, 1], "cogging", "torque", "cogging torque (N m)", "rotor position (deg)"),
                  (axes[1, 0], "rated", "linkage", "rated phase A linkage (Wb-turn)", "rotor position (deg)")]
        for ax, sweep, quantity, title, xlabel in panels:
            for solver, name in (("vibestran", "vibestran"), ("femm", "FEMM")):
                s = r[solver][sweep]
                y = np.asarray(s[quantity])
                series(ax, s["positions"], y[:, 0] if y.ndim == 2 else y, name)
            ax.set_title(title, loc="left")
            ax.set_xlabel(xlabel)
        ax = axes[1, 1]
        series(ax, GAP_ANGLES, r["vibestran"]["noload"]["gap_br"], "vibestran")
        series(ax, GAP_ANGLES, r["femm"]["noload"]["gap_br"], "FEMM")
        ax.set_title(f"no-load gap B_r at r = {1e3 * GAP_RADIUS:.2f} mm, position 0 (T)", loc="left")
        ax.set_xlabel("angle (deg)")
        ax.set_xlim(0, 360 / motor.POLE_PAIRS * 2)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2)
        fig.suptitle(f"12-slot, 14-pole motor, whole machine, {key.split('_')[-1]} mesh",
                     x=0.01, ha="left", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out / "motor.png", dpi=150)
        written.append("motor.png")
        plt.close(fig)
    return written


def report(data, out):
    lines = ["# vibestran SOL MAGSTAT against xfemm", "",
             "Generated by Magnetic_Validation/run_xfemm.py. Differences are vibestran against FEMM, "
             "in percent of the FEMM value.", ""]
    for case, title in (("core", "U-core electromagnet"), ("magnet", "U-core with a magnet in the yoke")):
        body = core_report(data, case)
        if body:
            lines += [f"## {title}", "", *body]
    body = tubular_report(data)
    if body:
        lines += ["## Tubular stack (axisymmetric)", "",
                  "vibestran MAGAXI against FEMM's axi problem: three alternating axial magnets in a "
                  "tube, nine three-phase coils and a saturating steel sleeve, at static mover "
                  "offsets 1 mm apart over a pole pitch, without current and with A = 3 A, B = C = -1.5 A. Force "
                  "is the axial force on the mover (magnets and tube).", "", *body]
    body = tubular_report(data, "tubular_pitch")
    if body:
        lines += ["## One pitch of the endless tubular stack (MPERIOD SHIFT)", "",
                  "The same stack continued without end, modeled as one anti-periodic pole pitch "
                  "(z -10 to 10 mm, cut at coil boundaries: coils -A, C, -B): vibestran MPERIOD ANTI "
                  "with SHIFT 20 mm and SECTORS 1, FEMM anti-periodic boundaries. Every quantity is "
                  "one pitch's. vibestran's MFORCE surface closes across the periodic sides; FEMM's "
                  "force is its weighted stress tensor, and also a stress line integral along the "
                  "middle of the gap from side to side.", "", *body]
    body = tubular_motion_report(data)
    if body:
        lines += ["## MOTION TRANSLATE through the tube air-gap element", "",
                  "The endless stack's pitch with vibestran's gap (r 6.75 to 7.75 mm) as the air-gap "
                  "element (PAIRGAP, MPERIOD ANTI SHIFT 20 mm), one deck from offset 0 whose MOTION "
                  "TRANSLATE slides the mover (magnets and tube) to the 21 offsets, against the solves "
                  "above of each offset's own geometry: FEMM's, and vibestran's with the gap meshed. "
                  "vibestran's thrust is the element's, its back-EMF the element's linkage rate.", "",
                  *body]
    body = tubular_finite_report(data)
    if body:
        lines += ["## A finite tubular motor (MOTION TRANSLATE, a long period)", "",
                  "tools/magnetic/tubular_finite_example.py's motor: one set of three coils on a rod "
                  "of five magnets, in a 200 mm slice of space that repeats along the axis (vibestran "
                  "MPERIOD PERIODIC SHIFT 0.2, FEMM periodic boundaries), with and without the steel "
                  "teeth and shell. vibestran: one deck at offset 0 whose MOTION TRANSLATE slides "
                  "everything inside the tube air-gap element through the 21 positions; FEMM: a "
                  "geometry and solve per position, its gap meshed. No load, and A = 15 A, "
                  "B = C = -7.5 A.", "", *body]
    body = motor_report(data)
    if body:
        lines += ["## 12-slot, 14-pole motor", "",
                  "Half-model FEMM linkages are doubled: the half model's circuits hold half of each "
                  "phase's coils. Torques are the whole machine's in both solvers. The rated sweep's "
                  "step is half the cogging period, so it does not resolve the torque ripple; the "
                  "cogging sweep does.", "", *body]
    for name in plots(data, out):
        lines += [f"![{name}]({name})", ""]
    (out / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--report-only", action="store_true",
                        help="rewrite summary.md and the plots from OUTPUT/results.json")
    parser.add_argument("--cases", nargs="+", default=["core", "magnet", "motor", "tubular", "tubular_pitch",
                                                       "tubular_motion", "tubular_finite"])
    parser.add_argument("--levels", nargs="+", default=list(MOTOR_LEVELS),
                        help="mesh levels; graded is the motor's only (the core cases skip it)")
    parser.add_argument("--airgap", nargs="+", default=["AGE"], choices=["AGE", "BAND"],
                        help="vibestran's motor air-gap methods (FEMM always uses its AGE)")
    parser.add_argument("--vibestran", default=str(pathlib.Path("build/vibestran").resolve()))
    parser.add_argument("--femm-host", default="bob@bob-desktop.local")
    parser.add_argument("--femmcli", default="~/xfemm-patched/cfemm/bin/femmcli")
    parser.add_argument("--motor-variants", nargs="+", default=["whole", "half"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    store = args.output / "results.json"
    data = json.loads(store.read_text()) if store.exists() else {}
    if args.report_only:
        report(data, args.output)
        print("wrote", args.output / "summary.md")
        return 0
    for case in args.cases:
        for level in args.levels:
            if case == "motor":
                for variant in args.motor_variants:
                    print(f"motor {variant} {level}", flush=True)
                    data[f"motor_{variant}_{level}"] = motor_case(variant, level, args.output, args)
                    store.write_text(json.dumps(data, indent=1))
            elif level in LEVELS:
                print(f"{case} {level}", flush=True)
                if case == "tubular_motion":
                    if f"tubular_pitch_{level}" not in data:
                        print(f"tubular_pitch {level}", flush=True)
                        data[f"tubular_pitch_{level}"] = tubular_case(level, args.output, args, pitch=True)
                    data[f"{case}_{level}"] = tubular_motion_case(level, args.output, args)
                elif case == "tubular_finite":
                    for variant in FINITE_VARIANTS:
                        print(f"tubular_finite {variant} {level}", flush=True)
                        data[f"{case}_{variant}_{level}"] = tubular_finite_case(variant, level, args.output,
                                                                                args)
                        store.write_text(json.dumps(data, indent=1))
                elif case.startswith("tubular"):
                    data[f"{case}_{level}"] = tubular_case(level, args.output, args,
                                                           pitch=case == "tubular_pitch")
                else:
                    data[f"{case}_{level}"] = core_case(case, level, args.output, args)
                store.write_text(json.dumps(data, indent=1))
    report(data, args.output)
    print("wrote", store, "and", args.output / "summary.md")


if __name__ == "__main__":
    sys.exit(main())
