"""Prototype 15-node wedge (CPENTA15) formulations (research only).

Natural coordinates (L1, L2, zeta), L3 = 1 - L1 - L2; Nastran grid order:
G1-G3 bottom corners (zeta = -1) at L1, L2, L3 = 1, G4-G6 top corners,
G7-G9 midsides of G1-G2, G2-G3, G3-G1, G10-G12 of G1-G4, G2-G5, G3-G6,
G13-G15 of G4-G5, G5-G6, G6-G4.

Variants (all integrate with the 7-point triangle x 3-point Gauss rule):
  full    standard displacement element
  red     3-point triangle x 2-point Gauss (for comparison only)
  asw*    projected assumed strain, as for the CHEXA20 (asnl2): natural
          strain components in a covariant frame, each group projected onto a
          polynomial space, two-sided mean correction, B-bar dilatation.
          The spaces are given by the variant table SPECS below.
Projections are det(J)-weighted L2 projections over the element.
"""
import itertools
import numpy as np

CORNERS = np.array([[1, 0, -1], [0, 1, -1], [0, 0, -1],
                    [1, 0, 1], [0, 1, 1], [0, 0, 1]], float)
EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5), (5, 3)]
NAT = np.vstack([CORNERS, [(CORNERS[a] + CORNERS[b]) / 2 for a, b in EDGES]])
_DL = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, -1.0])]


def shape(x):
    """N (15,), dN/d(L1, L2, zeta) (15,3) at natural point x."""
    L1, L2, z = x
    L = [L1, L2, 1.0 - L1 - L2]
    N = np.zeros(15)
    dN = np.zeros((15, 3))
    for c in range(6):
        i = c % 3
        zc = -1.0 if c < 3 else 1.0
        Li = L[i]
        f = 0.5 * (1 + zc * z)
        N[c] = Li * (2 * Li - 1) * f - 0.5 * Li * (1 - z * z)
        dN[c, :2] = ((4 * Li - 1) * f - 0.5 * (1 - z * z)) * _DL[i]
        dN[c, 2] = 0.5 * zc * Li * (2 * Li - 1) + Li * z
    for k, (a, b) in enumerate(EDGES):
        m = 6 + k
        if 3 <= k <= 5:
            Li = L[a]
            N[m] = Li * (1 - z * z)
            dN[m, :2] = (1 - z * z) * _DL[a]
            dN[m, 2] = -2 * z * Li
        else:
            zc = -1.0 if k < 3 else 1.0
            i, j = a % 3, b % 3
            f = 1 + zc * z
            N[m] = 2 * L[i] * L[j] * f
            dN[m, :2] = 2 * f * (_DL[i] * L[j] + L[i] * _DL[j])
            dN[m, 2] = 2 * zc * L[i] * L[j]
    return N, dN


def fold(nodes_present, N, dN):
    """Fold omitted midside grids into their edge corners."""
    N = N.copy()
    dN = dN.copy()
    for k, (a, b) in enumerate(EDGES):
        m = 6 + k
        if nodes_present[m]:
            continue
        N[a] += 0.5 * N[m]; N[b] += 0.5 * N[m]; N[m] = 0
        dN[a] += 0.5 * dN[m]; dN[b] += 0.5 * dN[m]; dN[m] = 0
    return N, dN


def tri_rule(n):
    if n == 7:
        r = np.sqrt(15.0)
        a1, a2 = (6 - r) / 21, (6 + r) / 21
        w1, w2 = (155 - r) / 1200, (155 + r) / 1200
        pts = [(1 / 3, 1 / 3)] + [(a1, a1), (1 - 2 * a1, a1), (a1, 1 - 2 * a1)] + \
              [(a2, a2), (1 - 2 * a2, a2), (a2, 1 - 2 * a2)]
        w = [9 / 40] + [w1] * 3 + [w2] * 3
        return np.array(pts), 0.5 * np.array(w)
    if n == 3:
        return np.array([(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)]), np.full(3, 1 / 6)
    raise ValueError(n)


def gauss(ntri=7, nz=3):
    tp, tw = tri_rule(ntri)
    zp, zw = np.polynomial.legendre.leggauss(nz)
    pts, wts = [], []
    for k in range(nz):
        for t in range(len(tp)):
            pts.append([tp[t][0], tp[t][1], zp[k]])
            wts.append(tw[t] * zw[k])
    return np.array(pts), np.array(wts)


def D_iso(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    G = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2 * G * np.eye(3)
    D[3:, 3:] = G * np.eye(3)
    return D


def Bmat(dNdx):
    n = dNdx.shape[0]
    B = np.zeros((6, 3 * n))
    for a in range(n):
        dx, dy, dz = dNdx[a]
        c = 3 * a
        B[0, c] = dx
        B[1, c + 1] = dy
        B[2, c + 2] = dz
        B[3, c], B[3, c + 1] = dy, dx
        B[4, c + 1], B[4, c + 2] = dz, dy
        B[5, c], B[5, c + 2] = dz, dx
    return B


PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def natural_transform(J, scale="cov"):
    """T: Cartesian engineering Voigt -> natural (11,22,33,12,23,31).

    J[i, :] = dx/dxi_i.  scale:
      cov   covariant components g_i.eps.g_j (g_i = dx/dxi_i)
      area  covariant, in-plane base vectors divided by sqrt|g1 x g2| and g3
            by |g3| (both invariant under the relabellings)
      unit  unit vectors g_i/|g_i| (not relabelling-invariant in-plane)
    """
    g = [J[i].copy() for i in range(3)]
    if scale == "area":
        a = np.sqrt(np.linalg.norm(np.cross(g[0], g[1])))
        g[0] /= a; g[1] /= a; g[2] /= np.linalg.norm(g[2])
    elif scale == "unit":
        g = [v / np.linalg.norm(v) for v in g]
    T = np.zeros((6, 6))
    for r, (i, j) in enumerate(PAIRS):
        f = 1.0 if i == j else 2.0
        for c, (k, l) in enumerate(PAIRS):
            v = g[i][k] * g[j][k] if c < 3 else 0.5 * (g[i][k] * g[j][l] + g[i][l] * g[j][k])
            T[r, c] = f * v
    return T


def mono(x, exps):
    return np.array([x[0] ** a * x[1] ** b * x[2] ** c for a, b, c in exps])


def tri_space(deg, zdeg):
    return [(a, b, c) for a in range(deg + 1) for b in range(deg + 1 - a) for c in range(zdeg + 1)]


SPACES = {
    "P1Z0": tri_space(1, 0),                 # {1, L1, L2}
    "P1Z1": tri_space(1, 1),                 # linear wedge (6)
    "Q7": tri_space(1, 1) + [(0, 0, 2)],     # affine in-plane strain space (7)
    "P1Z2": tri_space(1, 2),                 # 9
    "P2Z0": tri_space(2, 0),                 # 6
    "P2Z1": tri_space(2, 1),                 # 12
    "A9": tri_space(2, 0) + [(a, b, 1) for a, b, _ in tri_space(1, 0)],  # affine e33 (9)
    "A10": tri_space(2, 0) + [(a, b, 1) for a, b, _ in tri_space(1, 0)] + [(0, 0, 2)],
}

# variant -> (membrane space, thickness-normal space, transverse-shear space,
#             dilatation space or None, frame scaling)
SPECS = {
    "asw":   ("Q7", "P2Z1", "Q7", "P1Z1", "cov"),
    "aswa":  ("Q7", "P2Z1", "Q7", "P1Z1", "area"),
    "aswu":  ("Q7", "P2Z1", "Q7", "P1Z1", "unit"),
    "asws":  ("Q7", "P2Z1", "P1Z1", "P1Z1", "cov"),
    "aswm":  (None, "P2Z1", "Q7", "P1Z1", "cov"),      # shear + dilatation only
    "aswn":  ("Q7", "P2Z1", None, "P1Z1", "cov"),      # membrane + dilatation only
    "aswd":  (None, None, None, "P1Z1", "cov"),        # B-bar only
    "aswb":  ("Q7", "P2Z1", "Q7", None, "cov"),        # no B-bar
    "aswd3": ("Q7", "P2Z1", "Q7", "P1Z0", "cov"),
    "aswm1": ("P1Z1", "P2Z1", "Q7", "P1Z1", "cov"),
    "aswx":  ("Q7", "A9", "Q7", "P1Z1", "cov"),
    "aswk":  ("P1Z1", "P2Z1", "P1Z0", "P1Z1", "cov"),
    "aswl":  ("Q7", "P2Z1", "P1Z0", "P1Z1", "cov"),
    "aswt":  ("P1Z1", "P1Z1", "P1Z0", "P1Z1", "cov"),
    "asw0":  ("P1Z1", "P2Z1", "P1Z0", "P1Z0", "cov"),
    "aswq":  ("P1Z1", "P2Z1", "Q7", "P1Z1", "cov"),
}


class Element:
    def __init__(self, X, E, nu, variant="asw", present=None):
        self.X = np.asarray(X, float)
        self.D = D_iso(E, nu)
        self.variant = variant
        self.present = present if present is not None else [True] * 15

    def _points(self):
        if self.variant == "red":
            return gauss(3, 2)
        return gauss(7, 3)

    def operators(self):
        """Strain operators Bbar (g x 6 x 45), weights dV, points."""
        pts, wts = self._points()
        X = self.X
        Bs, dV, Js = [], [], []
        for x, w in zip(pts, wts):
            N, dN = fold(self.present, *shape(x))
            J = dN.T @ X          # J[i, :] = dx/dxi_i
            dNdx = dN @ np.linalg.inv(J).T
            Bs.append(Bmat(dNdx))
            dV.append(w * np.linalg.det(J))
            Js.append(J)
        Bs, dV = np.array(Bs), np.array(dV)
        if np.any(dV <= 0):
            raise ValueError("non-positive Jacobian")
        v = self.variant
        if v in ("full", "red"):
            return Bs, dV, pts
        sm, sz, ss, sd, scale = SPECS[v]

        def proj(rows, space):
            S = np.array([mono(x, SPACES[space]) for x in pts])
            W = S.T @ (dV[:, None] * S)
            return S @ np.linalg.solve(W, S.T @ (dV[:, None] * rows))

        TN = np.array([natural_transform(J, scale) for J in Js])
        TC = np.array([np.linalg.inv(T) for T in TN])

        def A(Bf):
            nat = np.einsum("gij,gjk->gik", TN, Bf)
            out = nat.copy()
            for rows, sp in (((0, 1, 3), sm), ((2,), sz), ((4, 5), ss)):
                if sp is None:
                    continue
                for r in rows:
                    out[:, r, :] = proj(nat[:, r, :], sp)
            return np.einsum("gij,gjk->gik", TC, out)

        Bm = np.einsum("gik,g->ik", Bs, dV) / dV.sum()
        Bmg = np.repeat(Bm[None], len(pts), axis=0)
        Dv = A(Bs - Bmg)
        Dm = np.einsum("gik,g->ik", Dv, dV) / dV.sum()
        Bb = Dv - Dm[None] + Bmg
        if sd is not None:
            m = np.array([1, 1, 1, 0, 0, 0.0])
            d = np.einsum("i,gik->gk", m, Bb)
            dp = proj(d, sd)
            Bb = Bb + m[None, :, None] * ((dp - d) / 3)[:, None, :]
        return Bb, dV, pts

    def _jac_centroid(self):
        _, dN = shape([1 / 3, 1 / 3, 0.0])
        return dN.T @ self.X

    def stiffness(self):
        Bb, dV, _ = self.operators()
        K = np.einsum("gji,jk,gkl,g->il", Bb, self.D, Bb, dV)
        return 0.5 * (K + K.T)

    def mass(self, rho=1.0):
        pts, wts = gauss(7, 3)
        M = np.zeros((45, 45))
        for x, w in zip(pts, wts):
            N, dN = fold(self.present, *shape(x))
            dv = w * np.linalg.det(dN.T @ self.X)
            M1 = rho * dv * np.outer(N, N)
            for d in range(3):
                M[d::3, d::3] += M1
        return M
