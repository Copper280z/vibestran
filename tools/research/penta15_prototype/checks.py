"""Element-level checks of the CPENTA15 variants: rank, patch, consistency,
invariance.  Usage: checks.py full,asw,..."""
import sys
import itertools
import numpy as np
from penta15 import Element, NAT, EDGES, shape, gauss, fold, Bmat

rng = np.random.default_rng(7)


def geometry(f):
    """Grid positions from a map of the natural point."""
    return np.array([f(x) for x in NAT])


def unit(x):
    L1, L2, z = x
    return np.array([L1, L2, 0.5 * (z + 1)])


def curved(x):
    L1, L2, z = x
    p = np.array([2 * L1 + 0.4 * L2, 1.7 * L2 + 0.2 * L1, 0.6 * (z + 1)])
    p += 0.15 * np.array([L1 * L2, z * L1, L2 * (1 - z * z)])   # curved edges
    return p


def shell(R=10.0, t=0.1, dth=0.3):
    def f(x):
        L1, L2, z = x
        th = dth * (L1 + 0.5 * L2)
        y = -2.0 * L2
        r = R + 0.5 * t * z
        return np.array([r * np.cos(th), y, r * np.sin(th)])
    return f


def needle(x):
    L1, L2, z = x
    return np.array([L1 * 0.05, L2 * 0.05, 1.0 * (z + 1)])


def slab(x):
    L1, L2, z = x
    return np.array([10 * L1, 10 * L2 + 2 * L1, 0.5 * (z + 1)])


def thin_flat(x):
    L1, L2, z = x
    return np.array([L1 + 0.3 * L2, L2, 0.005 * (z + 1)])


SHAPES = {"unit": unit, "curved": curved, "shell": shell(), "needle": needle,
          "slab": slab, "thin": thin_flat}


def distort(X, amount=0.05):
    return X + amount * rng.standard_normal(X.shape)


def rank_info(K, Kf):
    w = np.sort(np.linalg.eigvalsh(K))
    wf = np.sort(np.linalg.eigvalsh(Kf))
    tol = 1e-9 * w[-1]
    nzero = int(np.sum(w < tol))
    return nzero, w[6] / wf[6]


def patch(el):
    Bb, dV, _ = el.operators()
    err = 0.0
    for c in range(6):
        eps = np.zeros(6)
        eps[c] = 1.0
        # displacement u = E x with sym(E) = eps (engineering shear)
        E = np.zeros((3, 3))
        for r, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]):
            if r < 3:
                E[i, i] = eps[r]
            else:
                E[i, j] += eps[r] / 2
                E[j, i] += eps[r] / 2
        u = (el.X @ E.T).ravel()
        err = max(err, np.abs(Bb @ u - eps[None]).max())
    return err


def consistency(el):
    Bb, dV, pts = el.operators()
    ref = Element(el.X, 1.0, 0.3, "full", el.present)
    B, dVf, _ = ref.operators()
    s = rng.standard_normal(6)
    fa = np.einsum("gji,j,g->i", Bb, s, dV)
    fb = np.einsum("gji,j,g->i", B, s, dVf)
    return np.abs(fa - fb).max() / np.abs(fb).max()


def corner_perms():
    out = []
    for rot in range(3):
        bot = [(i + rot) % 3 for i in range(3)]
        out.append(bot + [b + 3 for b in bot])
        out.append([b + 3 for b in (bot[0], bot[2], bot[1])] + [bot[0], bot[2], bot[1]])
    return out


def relabel(X, p):
    """New element whose corner c is old corner p[c]."""
    idx = list(p)
    for a, b in EDGES:
        pa, pb = p[a], p[b]
        k = next(i for i, (c, d) in enumerate(EDGES) if {c, d} == {pa, pb})
        idx.append(6 + k)
    return X[idx], idx


def invariance(variant, X, nu=0.3):
    K0 = Element(X, 1.0, nu, variant).stiffness()
    err = 0.0
    for p in corner_perms():
        Xp, idx = relabel(X, p)
        Kp = Element(Xp, 1.0, nu, variant).stiffness()
        dof = np.array([3 * i + d for i in idx for d in range(3)])
        err = max(err, np.abs(Kp - K0[np.ix_(dof, dof)]).max() / np.abs(K0).max())
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    Kr = Element(X @ Q.T, 1.0, nu, variant).stiffness()
    R = np.kron(np.eye(15), Q)
    err_r = np.abs(R.T @ Kr @ R - K0).max() / np.abs(K0).max()
    return err, err_r


if __name__ == "__main__":
    variants = sys.argv[1].split(",")
    for name, f in SHAPES.items():
        X = geometry(f)
        if name == "curved":
            X = distort(X, 0.03)
        for nu in (0.3, 0.4999):
            Kf = Element(X, 1.0, nu, "full").stiffness()
            for v in variants:
                el = Element(X, 1.0, nu, v)
                try:
                    K = el.stiffness()
                except Exception as e:
                    print(f"{name:7s} nu={nu} {v:6s} ERROR {e}")
                    continue
                nz, ratio = rank_info(K, Kf)
                line = f"{name:7s} nu={nu:<6} {v:6s} zero={nz} low/full={ratio:9.3e}"
                if nu == 0.3:
                    line += f" patch={patch(el):8.1e} cons={consistency(el):8.1e}"
                    ie, ir = invariance(v, X)
                    line += f" relabel={ie:8.1e} rot={ir:8.1e}"
                print(line, flush=True)
