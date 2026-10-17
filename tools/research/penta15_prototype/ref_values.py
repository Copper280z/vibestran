"""Prototype (asw) values that tests/integration/test_penta15_reference.cpp
checks vibestran against.  Usage: ref_values.py [deckdir]"""
import sys
import pathlib
import numpy as np
from run_deck import solve
REPO = str(pathlib.Path(__file__).resolve().parents[2])
D = (sys.argv[1] if len(sys.argv) > 1 else REPO + "/tests/integration/data/penta15_reference").rstrip("/") + "/"
tw = (25, 38, 63, 76, 101, 114, 127, 140, 165, 178, 203, 216, 241)
cases = [("CPENTA15_pinched_hemisphere_n08", "mean", 0, (1, 226, 307)),
         ("CPENTA15_pinched_hemisphere_n12", "mean", 0, (1, 482, 651)),
         ("CPENTA15_pinched_cylinder_n08", "mean", 2, (1, 226, 307)),
         ("CPENTA15_pinched_cylinder_n12", "mean", 2, (1, 482, 651)),
         ("CPENTA15_scordelis_lo", "sum", 2, (209, 298, 515)),
         ("CPENTA15_twisted_beam_inplane", "sum", 2, tw),
         ("CPENTA15_twisted_beam_outofplane", "sum", 1, tw),
         ("CPENTA15_plate_ss", "sum", 2, (1, 226, 307))]
for f, k, c, g in cases:
    for v in ("asw", "full"):
        m, idx, U, _ = solve(D + f + ".bdf", v)
        x = [U[idx[n]][c] for n in g]
        x = np.mean(x) if k == "mean" else np.sum(x)
        print(f"{f} {v} {k} {c} {x:.12e}", flush=True)
