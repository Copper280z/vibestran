"""Shared by the gmsh worked examples in tools/magnetic: building the mesh,
reading saved fields from name.mag.vtkhdf, and the plots' common pieces.

Needs gmsh, numpy and matplotlib (tools/magnetic/requirements.txt plus gmsh and
matplotlib).
"""
import gmsh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common.bdf import real  # noqa: E402  (callers put tools/ on sys.path)

BACKGROUND = "#0d1117"  # the field plots' dark background
OUTLINE = "#c9d1d9"     # region outlines and light text on it
COLORS = ["#e4572e", "#29335c", "#f3a712"]  # the curves' line colors, one per phase

# A simple electrical steel, B (T) against H (A/m).
STEEL_BH = [(0, 0), (.5, 60), (1.0, 120), (1.3, 250), (1.5, 800), (1.6, 1800),
            (1.7, 4500), (1.8, 10000), (1.9, 20000), (2.0, 40000), (2.1, 80000)]


def tablebh(table_id, points=STEEL_BH):
    """Free-field TABLEBH card lines for (B, H) points."""
    numbers = [real(value, 6) for point in points for value in point] + ["ENDT"]
    return [f"TABLEBH,{table_id}"] + ["," + ",".join(numbers[k:k + 8]) for k in range(0, len(numbers), 8)]


# ---------------------------------------------------------------------------
# Meshing
# ---------------------------------------------------------------------------
def fragment_by_priority(shapes):
    """Cut overlapping surfaces into non-overlapping pieces. shapes is a list of
    (surface tag, priority, role); each piece takes the role of the
    highest-priority surface it came from. Returns {(2, piece tag): role}."""
    occ = gmsh.model.occ
    occ.synchronize()
    tags = [(2, tag) for tag, _, _ in shapes]
    _, pieces = occ.fragment(tags[:1], tags[1:])
    occ.synchronize()
    best = {}
    for (_, priority, role), parts in zip(shapes, pieces):
        for part in parts:
            if part not in best or best[part][0] < priority:
                best[part] = (priority, role)
    return {part: role for part, (_, role) in best.items()}


def size_field(expression):
    """Element size from a MathEval expression in x, y alone."""
    field = gmsh.model.mesh.field
    size = field.add("MathEval")
    field.setString(size, "F", expression)
    field.setAsBackgroundMesh(size)
    for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
                   "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(option, 0)


def mesh_triangles(roles):
    """After mesh generation: the grids {tag: (x, y)} and the triangles
    [(role, [grid tags])] of each piece of roles ({(2, tag): role})."""
    node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
    nodes = dict(zip(node_tags.astype(int), coordinates.reshape(-1, 3)[:, :2]))
    triangles = []
    for part, role in roles.items():
        types, _, connectivity = gmsh.model.mesh.getElements(*part)
        for kind, corners in zip(types, connectivity):
            if kind != 2:
                raise ValueError(f"surface {part[1]}: gmsh element type {kind}, expected triangles only")
            for tri in corners.reshape(-1, 3).astype(int):
                triangles.append((role, [int(n) for n in tri]))
    return nodes, triangles


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def read_step(block, step):
    """One saved step of a VTKHDF field block (one partition per step), its
    triangles only: the points (x, y, z), the triangles as point indices, B and
    the element ID per triangle, A per point and the step's value (angle or
    position)."""
    steps = block["Steps"]
    part = int(steps["PartOffsets"][step])
    n_points = int(block["NumberOfPoints"][part])
    n_cells = int(block["NumberOfCells"][part])
    p0 = int(steps["PointOffsets"][step])
    c0 = int(steps["CellOffsets"][step])
    o0 = int(steps["ConnectivityIdOffsets"][step])
    b0 = int(steps["CellDataOffsets/B_T"][step])
    a0 = int(steps["PointDataOffsets/A_normal_Wb_per_m"][step])
    e0 = int(steps["CellDataOffsets/element_id"][step])
    offsets = block["Offsets"][c0 + part:c0 + part + n_cells + 1]
    offsets = offsets - offsets[0]
    connectivity = block["Connectivity"][o0:o0 + offsets[-1]]
    cells = np.flatnonzero(block["Types"][c0:c0 + n_cells] == 5)  # VTK_TRIANGLE
    return {
        "points": block["Points"][p0:p0 + n_points],
        "triangles": connectivity[offsets[cells][:, None] + np.arange(3)],
        "b": block["CellData/B_T"][b0:b0 + n_cells][cells],
        "a": block["PointData/A_normal_Wb_per_m"][a0:a0 + n_points],
        "element": block["CellData/element_id"][e0:e0 + n_cells][cells],
        "value": float(steps["Values"][step]),
    }


def region_smoothed(points, triangles, values, regions):
    """values (one per triangle) averaged to the grids, weighted by area, with
    each region its own copy of its grids: smooth inside a region and sharp
    between regions. Returns the copies' points, the triangles on them and
    the averaged values."""
    p = points[triangles]
    areas = np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                   - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])) / 2
    copies, xy, total, weight, out = {}, [], [], [], []
    for tri, value, area, region in zip(triangles, values, areas, regions):
        corners = []
        for v in tri:
            k = copies.setdefault((v, region), len(xy))
            if k == len(xy):
                xy.append(points[v])
                total.append(0.0)
                weight.append(0.0)
            total[k] += area * value
            weight[k] += area
            corners.append(k)
        out.append(corners)
    return np.array(xy), np.array(out), np.array(total) / np.array(weight)


def region_edges(points, triangles, regions, boundary=False):
    """Segments [[p, q], ...] along the edges between triangles of different
    regions, and along the outside too when boundary is true. points is
    indexable by the triangles' grid IDs."""
    owners = {}
    for tri, region in zip(triangles, regions):
        for k in range(3):
            owners.setdefault(tuple(sorted((tri[k], tri[(k + 1) % 3]))), []).append(region)
    return np.array([[points[a], points[b]] for (a, b), owner in owners.items()
                     if (boundary and len(owner) == 1) or (len(owner) == 2 and owner[0] != owner[1])])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def dark(fig, ax=None):
    """The field plots' dark background on a figure (and an axes)."""
    fig.patch.set_facecolor(BACKGROUND)
    if ax is not None:
        ax.set_facecolor(BACKGROUND)
    return fig


def colorbar(fig, shading, **placement):
    """A |B| colour bar with white labels; placement is cax= or ax=, fraction=, pad=."""
    bar = fig.colorbar(shading, **placement)
    bar.set_label("|B| (T)", color="white")
    bar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(bar.ax.axes, "yticklabels"), color="white")
    return bar


def tidy(axes, filename):
    """Light grids, no top or right spines, tight layout; save and close."""
    for ax in np.ravel(axes):
        ax.grid(alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig = np.ravel(axes)[0].figure
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
