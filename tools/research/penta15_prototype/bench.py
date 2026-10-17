"""Benchmark table of CPENTA15 variants on decks split from the CHEXA20 set.
Usage: bench.py deckdir full,asw,... [filter]"""
import sys, numpy as np
from run_deck import solve
D = sys.argv[1].rstrip("/") + "/"
V = sys.argv[2].split(",")
flt = sys.argv[3] if len(sys.argv) > 3 else ""
def sumc(grids, c): return lambda m, idx, U: sum(U[idx[g]][c] for g in grids)
def meanc(grids, c): return lambda m, idx, U: np.mean([U[idx[g]][c] for g in grids])
tw = (25, 38, 63, 76, 101, 114, 127, 140, 165, 178, 203, 216, 241)
cases = [("CPENTA15_scordelis_lo", sumc((209, 298, 515), 2), -0.9072),
         ("CPENTA15_twisted_beam_inplane", sumc(tw, 2), 0.070512),
         ("CPENTA15_twisted_beam_outofplane", sumc(tw, 1), 0.022802),
         ("CPENTA15_plate_ss", sumc((1, 226, 307), 2), -0.133083),
         ("CPENTA15_plate_clamped", sumc((1, 226, 307), 2), -0.0414519)]
for n, g in [("04", (1, 66, 91)), ("08", (1, 226, 307)), ("12", (1, 482, 651)), ("16", (1, 834, 1123))]:
    cases.append((f"CPENTA15_pinched_hemisphere_n{n}", meanc(g, 0), 0.094))
    cases.append((f"CPENTA15_pinched_cylinder_n{n}", meanc(g, 2), -1.8248e-5))
def patch(m, idx, U):
    err = 0
    for n, i in idx.items():
        x, y, z = m.nodes[n].get_position()
        ex = 1e-3 * np.array([2 * x + y + z, x + 2 * y + z, x + y + 2 * z]) / 2
        err = max(err, abs(U[i] - ex).max())
    return err / 1e-3
def radial(m, idx, U):
    vals = []
    for n, i in idx.items():
        x, y, z = m.nodes[n].get_position(); r = np.hypot(x, y)
        if abs(r - 1) < 1e-6: vals.append((U[i][0] * x + U[i][1] * y) / r)
    return np.mean(vals)
cases += [("patch_15", patch, None), ("cyl_15_0.3", radial, 1.906667e-6),
          ("cyl_15_0.4999", radial, 1.999967e-6)]
import os
print(f"{'deck':40s}" + "".join(f"{v:>10s}" for v in V))
for f, q, ref in cases:
    if flt not in f or not os.path.exists(D + f + ".bdf"):
        continue
    row = []
    for v in V:
        m, idx, U, _ = solve(D + f + ".bdf", v)
        val = q(m, idx, U)
        row.append(f"{100 * val / ref:9.2f}%" if ref else f"{val:10.1e}")
    print(f"{f:40s}" + "".join(row), flush=True)
