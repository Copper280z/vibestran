#!/usr/bin/env python3
"""Prototype: two-level p-multigrid PCG for the CTETRA10 shear cube.

Fine level: the tet10 stiffness K, used only through products (as a matrix-free
level would be) and its diagonal. Coarse level: the linear-tetrahedron operator
P' K P on the corner grids, where P interpolates each midside grid from the two
corners of its edge. The coarse problem is solved exactly here; in the solver it
would be one cycle of the existing AMG. Reports PCG iterations to 1e-8.

    pmg_prototype.py PREFIX N     (PREFIX_sc1_K.mtx, _F.mtx, _dofs.txt from --dump-system)
"""
import sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.io import mmread

prefix, n = sys.argv[1], int(sys.argv[2])
side = 2 * n + 1
t0 = time.time()
K = sp.csr_matrix(mmread(f"{prefix}_sc1_K.mtx"))           # mmread expands the symmetric file
F = np.asarray(mmread(f"{prefix}_sc1_F.mtx")).ravel()
dofs = np.loadtxt(f"{prefix}_sc1_dofs.txt", dtype=np.int64)  # equation grid component
neq = K.shape[0]
eq_of = {(int(g), int(c)): int(e) - 1 for e, g, c in dofs}

def lattice(g):
    g -= 1
    return g % side, (g // side) % side, g // (side * side)
def gid(i, j, k):
    return 1 + i + side * (j + side * k)

# Coarse equations: the free DOFs of corner grids (all lattice indices even).
coarse_of = {}
for e, g, c in dofs:
    i, j, k = lattice(int(g))
    if i % 2 == 0 and j % 2 == 0 and k % 2 == 0:
        coarse_of[(int(g), int(c))] = len(coarse_of)
rows, cols, vals = [], [], []
for e, g, c in dofs:
    g, c, e = int(g), int(c), int(e) - 1
    i, j, k = lattice(g)
    odd = (i % 2, j % 2, k % 2)
    if odd == (0, 0, 0):
        rows.append(e); cols.append(coarse_of[(g, c)]); vals.append(1.0)
    else:  # midside of the Kuhn edge along the odd directions
        for s in (-1, 1):
            parent = gid(i + s * odd[0], j + s * odd[1], k + s * odd[2])
            if (parent, c) in coarse_of:      # a constrained corner contributes zero
                rows.append(e); cols.append(coarse_of[(parent, c)]); vals.append(0.5)
P = sp.csr_matrix((vals, (rows, cols)), shape=(neq, len(coarse_of)))
Ac = sp.csc_matrix(P.T @ K @ P)
coarse = spla.splu(Ac)
d = K.diagonal()
l1 = np.asarray(abs(K).sum(axis=1)).ravel()
print(f"N={n}: {neq} equations, nnz {K.nnz}; coarse {Ac.shape[0]} equations, nnz {Ac.nnz} "
      f"({100 * Ac.nnz / K.nnz:.1f}% of fine); setup {time.time() - t0:.1f}s", flush=True)

products = 0
def A(x):
    global products
    products += 1
    return K @ x

def lam_max(minv, its=20):
    x = np.random.default_rng(1).standard_normal(neq)
    lam = 1.0
    for _ in range(its):
        y = minv * (K @ x)
        lam = np.linalg.norm(y) / np.linalg.norm(x)
        x = y
    return lam

def jacobi(weight_inv):
    """One sweep each side, x = M f from zero, like the device cycle."""
    def pre(f):
        return weight_inv * f
    def post(f, x):
        return x + weight_inv * (f - A(x))
    return pre, post

def chebyshev(k, ratio):
    """Degree-k Chebyshev on D^-1 K over [lam/ratio, lam]; symmetric, same pre and post."""
    lam = 1.1 * lam_max(1.0 / d)
    lo, hi = lam / ratio, lam
    theta, delta = (hi + lo) / 2, (hi - lo) / 2
    def run(f, x):
        # standard three-term recurrence on the preconditioned residual
        sigma = theta / delta
        rho = 1.0 / sigma
        r = f - A(x) if x is not None else f.copy()
        if x is None:
            x = np.zeros(neq)
        dk = (r / d) / theta
        for it in range(k):
            x = x + dk
            if it == k - 1:
                break
            r = r - A(dk)
            rho_new = 1.0 / (2 * sigma - rho)
            dk = rho_new * rho * dk + (2 * rho_new / delta) * (r / d)
            rho = rho_new
        return x
    return (lambda f: run(f, None)), (lambda f, x: run(f, x))

def two_level(pre, post, keep=1.0):
    """keep < 1 stands for an inexact coarse solve: a cycle that leaves a fraction
    1 - keep of every coarse error component, uniformly."""
    def apply(f):
        x = pre(f)
        r = f - A(x)
        x = x + keep * (P @ coarse.solve(P.T @ r))
        return post(f, x)
    return apply

def pcg(M, tol=1e-8, maxit=500):
    global products
    products = 0
    x = np.zeros(neq); r = F.copy(); nb = np.linalg.norm(F)
    z = M(r); p = z.copy(); rz = r @ z
    for it in range(1, maxit + 1):
        q = A(p)
        alpha = rz / (p @ q)
        x += alpha * p; r -= alpha * q
        if np.linalg.norm(r) <= tol * nb:
            return it, products, x
        z = M(r); rz_new = r @ z
        p = z + (rz_new / rz) * p; rz = rz_new
    return maxit, products, x

lam_l1 = lam_max(1.0 / l1)
w = min(1.9, (4.0 / 3.0) / min(lam_l1, 1.0))
variants = [("l1-Jacobi (the device cycle's smoother)", jacobi(w / l1))]
for k, ratio in ((2, 4), (3, 6), (4, 10)):
    variants.append((f"Chebyshev degree {k}, range lam/{ratio}", chebyshev(k, ratio)))
G = 2.1e11 / 2.6
for name, (pre, post) in variants:
    t = time.time()
    its, prods, x = pcg(two_level(pre, post))
    print(f"  {name:42s} iterations {its:4d}  fine products {prods:5d} ({prods / its:.1f}/iteration)  {time.time() - t:.1f}s", flush=True)
pre, post = variants[0][1]
for keep in (0.7, 0.5, 0.3):
    its, prods, x = pcg(two_level(pre, post, keep))
    print(f"  l1-Jacobi, coarse solve leaving {100 * (1 - keep):.0f}% of the coarse error: iterations {its:4d}  fine products {prods:5d}", flush=True)
