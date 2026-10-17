"""Split every CHEXA20 of a deck into two CPENTA15s.

Each hexahedron is cut through the diagonal of the two faces normal to the
extrusion axis; the new diagonal midside grids are placed on the hexahedron's
own (serendipity) geometry at the face centre, so curved faces stay curved.
The traces of the wedge on its quadrilateral faces are the 8-node serendipity
functions, so FORCE loads on faces parallel to the extrusion axis stay
consistent.

Usage: split_hexa20.py in.bdf out.bdf [thin|x|y|z] [flip]
  thin   extrude along the hexahedron's shortest natural direction (default:
         the triangles lie in the shell surface)
  x|y|z  extrude along the natural direction closest to that basic axis
  flip   cut through the other diagonal
"""
import sys
import numpy as np
from pyNastran.bdf.bdf import read_bdf

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from penta15 import NAT as PNAT, Element  # noqa: E402

HEX_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 5), (2, 6), (3, 7),
             (4, 5), (5, 6), (6, 7), (7, 4)]
HNAT = np.vstack([HEX_CORNERS, [(HEX_CORNERS[a] + HEX_CORNERS[b]) / 2 for a, b in HEX_EDGES]])


def hex_shape(x):
    N = np.zeros(20)
    for i, c in enumerate(HNAT):
        if i < 8:
            f = [1 + x[k] * c[k] for k in range(3)]
            N[i] = f[0] * f[1] * f[2] * (x @ c - 2) / 8
        else:
            z = int(np.flatnonzero(c == 0)[0])
            g = [1 - x[k] ** 2 if k == z else 1 + x[k] * c[k] for k in range(3)]
            N[i] = g[0] * g[1] * g[2] / 4
    return N


def split(path, out, mode="thin", flip=False):
    model = read_bdf(path, xref=False, debug=None)
    # enforced components of every grid: node -> {component: value}
    spc_sid = None
    enforced = {}
    for sid, cards in model.spcs.items():
        spc_sid = sid
        for card in cards:
            if card.type == "SPC1":
                for n in card.nodes:
                    for ch in str(card.components):
                        enforced.setdefault(n, {})[ch] = 0.0
            elif card.type == "SPC":
                for n, comp, en in zip(card.nodes, card.components, card.enforced):
                    for ch in str(comp):
                        enforced.setdefault(n, {})[ch] = en
    new_spcs = []
    xyz = {n: model.nodes[n].get_position() for n in model.nodes}
    next_id = max(model.nodes) + 1
    new_at = {}
    next_eid = max(model.elements) + 1
    for eid in sorted(model.elements):
        e = model.elements[eid]
        if e.type != "CHEXA" or len(e.node_ids) != 20:
            continue
        nids = list(e.node_ids)
        X = np.array([xyz[n] for n in nids])
        dirs = [X[1] - X[0] + X[2] - X[3] + X[5] - X[4] + X[6] - X[7],
                X[3] - X[0] + X[2] - X[1] + X[7] - X[4] + X[6] - X[5],
                X[4] - X[0] + X[5] - X[1] + X[6] - X[2] + X[7] - X[3]]
        if mode == "thin":
            ax = int(np.argmin([np.linalg.norm(d) for d in dirs]))
        else:
            b = "xyz".index(mode)
            ax = int(np.argmax([abs(d[b]) / np.linalg.norm(d) for d in dirs]))
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        # quad corners of the face ax = -1, counter-clockwise in (a1, a2)
        quad = []
        for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.zeros(3)
            p[a1], p[a2], p[ax] = s1, s2, -1
            quad.append(p)
        tris = [(0, 1, 2), (0, 2, 3)] if not flip else [(0, 1, 3), (1, 2, 3)]
        pid = e.pid
        first = True
        for tri in tris:
            bot = [quad[i] for i in tri]
            top = [q + np.eye(3)[ax] * 2 for q in bot]
            corners = bot + top
            # wedge natural point -> hex natural point (affine on corners)
            wn = []
            for xw in PNAT:
                L = [xw[0], xw[1], 1 - xw[0] - xw[1]]
                z = xw[2]
                pb = sum(L[i] * bot[i] for i in range(3))
                p = pb.copy()
                p[ax] = z
                wn.append(p)
            ids = []
            for p in wn:
                k = np.flatnonzero(np.all(np.abs(HNAT - p) < 1e-12, axis=1))
                if len(k):
                    ids.append(nids[k[0]])
                    continue
                pos = hex_shape(p) @ X
                key = tuple(np.round(pos, 9))
                if key not in new_at:
                    new_at[key] = next_id
                    model.add_grid(next_id, list(pos))
                    xyz[next_id] = pos
                    # a grid inside a constrained face inherits the face's
                    # constraints, interpolated with the face's own functions
                    Nh = hex_shape(p)
                    face = [nids[a] for a in range(20) if abs(Nh[a]) > 1e-14 or
                            abs(HNAT[a][ax] - p[ax]) < 1e-12]
                    comps = set("123")
                    for n in face:
                        comps &= set(enforced.get(n, {}))
                    for ch in sorted(comps):
                        val = sum(Nh[a] * enforced[nids[a]][ch] for a in range(20)
                                  if abs(HNAT[a][ax] - p[ax]) < 1e-12)
                        new_spcs.append((next_id, ch, val))
                    next_id += 1
                ids.append(new_at[key])
            Xw = np.array([xyz[n] for n in ids])
            if np.linalg.det(Element(Xw, 1, 0.3, "full")._jac_centroid()) < 0:
                perm = [0, 2, 1, 3, 5, 4, 8, 7, 6, 9, 11, 10, 14, 13, 12]
                ids = [ids[i] for i in perm]
            if first:
                del model.elements[eid]
                model.add_cpenta(eid, pid, ids)
                first = False
            else:
                model.add_cpenta(next_eid, pid, ids)
                next_eid += 1
    for n, ch, val in new_spcs:
        model.add_spc(spc_sid, [n], [ch], [val])
    model.write_bdf(out, size=16, is_double=False)


if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) > 3 else "thin"
    split(sys.argv[1], sys.argv[2], mode, len(sys.argv) > 4 and sys.argv[4] == "flip")
