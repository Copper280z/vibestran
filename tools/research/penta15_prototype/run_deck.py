"""Solve a SOL 101 CPENTA15 (and CHEXA20) deck with a prototype formulation."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from pyNastran.bdf.bdf import read_bdf
from penta15 import Element, shape, gauss, fold

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/hex20_prototype")
import hex20  # noqa: E402


def solve(path, variant, hex_variant="asnl2"):
    model = read_bdf(path, xref=True, debug=None)
    nids = sorted(model.nodes)
    idx = {n: i for i, n in enumerate(nids)}
    xyz = np.array([model.nodes[n].get_position() for n in nids])
    ndof = 3 * len(nids)
    rows, cols, vals = [], [], []
    for eid, e in model.elements.items():
        mat = e.pid_ref.mid_ref
        ids = list(e.node_ids)
        if e.type == "CPENTA" and len(ids) == 15:
            present = [n is not None for n in ids]
            X = np.array([xyz[idx[n]] if n is not None else np.zeros(3) for n in ids])
            for k, (a, b) in enumerate([(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)]):
                if not present[6 + k]:
                    X[6 + k] = 0.5 * (X[a] + X[b])
            K = Element(X, mat.e, mat.nu, variant, present).stiffness()
        elif e.type == "CHEXA" and len(ids) == 20:
            X = xyz[[idx[n] for n in ids]]
            K = hex20.Element(X, mat.e, mat.nu, hex_variant).stiffness()
        else:
            raise NotImplementedError(e.type)
        dofs = np.array([3 * idx[n] + k if n is not None else -1 for n in ids for k in range(3)])
        keep = dofs >= 0
        K = K[np.ix_(keep, keep)]
        dofs = dofs[keep]
        r, c = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(K.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(ndof, ndof))
    sc = model.subcases[1] if 1 in model.subcases else model.subcases[0]
    F = np.zeros(ndof)
    if "LOAD" in sc:
        lid = sc["LOAD"][0]
        for ld in model.loads.get(lid, []):
            if ld.type == "FORCE":
                f = ld.cid_ref.transform_vector_to_global(ld.scaled_vector)
                F[3 * idx[ld.node]: 3 * idx[ld.node] + 3] += f
            elif ld.type == "GRAV":
                g = ld.cid_ref.transform_vector_to_global(ld.scale * np.asarray(ld.N, float))
                for e in model.elements.values():
                    ids = list(e.node_ids)
                    Xe = xyz[[idx[n] for n in ids]]
                    rho = e.pid_ref.mid_ref.rho
                    if e.type == "CPENTA":
                        pts, wts = gauss(7, 3)
                        sh = shape
                    else:
                        pts, wts = hex20.gauss(3)
                        sh = lambda x: hex20.shape(x)
                    for x, w in zip(pts, wts):
                        N, dN = sh(x)
                        J = dN.T @ Xe if e.type == "CPENTA" else Xe.T @ dN
                        dv = w * abs(np.linalg.det(J))
                        for a, n in enumerate(ids):
                            F[3 * idx[n]: 3 * idx[n] + 3] += rho * dv * N[a] * g
            else:
                raise NotImplementedError(ld.type)
    fixed = {}
    sid = sc["SPC"][0]
    for card in model.spcs.get(sid, []):
        if card.type == "SPC1":
            for n in card.nodes:
                for ch in str(card.components):
                    if ch in "123":
                        fixed[3 * idx[n] + int(ch) - 1] = 0.0
        elif card.type == "SPC":
            for n, comp, en in zip(card.nodes, card.components, card.enforced):
                for ch in str(comp):
                    if ch in "123":
                        fixed[3 * idx[n] + int(ch) - 1] = en
        else:
            raise NotImplementedError(card.type)
    # grids without stiffness (none expected)
    u = np.zeros(ndof)
    fd = np.array(sorted(fixed), int)
    u[fd] = [fixed[d] for d in fd]
    free = np.setdiff1d(np.arange(ndof), fd)
    rhs = F[free] - K[free][:, fd] @ u[fd]
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return model, idx, u.reshape(-1, 3), K


if __name__ == "__main__":
    path, variant = sys.argv[1], sys.argv[2]
    model, idx, U, _ = solve(path, variant)
    for n in map(int, sys.argv[3].split(",")):
        print(n, U[idx[n]])
