#!/usr/bin/env python3
"""The shear-cube generator's --check accepts the exact answer and rejects a wrong one,
whichever way the cube is sheared.

    test_generate_tet10_shear_cube.py [VIBESTRAN]

With the solver's path, small cubes are also generated, solved and checked end to end.
"""
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import generate_tet10_shear_cube as cube

SOLVER = None
G = cube.E / (2 * (1 + cube.NU))


def write_f06(path, n, displacement, linear=False):
    """A displacement table as the solver prints it, with displacement(x, y, z) at every grid."""
    step = 1 if linear else 2
    side = step * n + 1
    lines = ["      D I S P L A C E M E N T S", "   (in global coordinate system at each grid)",
             "           GRID     COORD      T1            T2            T3            R1            R2            R3",
             "                     SYS"]
    for k in range(side):
        for j in range(side):
            for i in range(side):
                u = displacement(i / (step * n), j / (step * n), k / (step * n))
                values = "  ".join("0.0         " if v == 0 else f"{v: .6E}" for v in (*u, 0.0, 0.0, 0.0))
                lines.append(f"{1 + i + side * (j + side * k):>15}{0:>9}  {values}")
    path.write_text("\n".join(lines) + "\n")
    return side ** 3


class Check(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.f06 = Path(self.dir.name) / "cube.f06"

    def tearDown(self):
        self.dir.cleanup()

    def worst(self, tau, displacement, n=2, linear=False):
        grids = write_f06(self.f06, n, displacement, linear)
        worst, count = cube.check(self.f06, n, tau, linear)
        self.assertEqual(count, grids)
        return worst

    def test_the_exact_answer_passes_for_either_sign_of_the_shear(self):
        for tau in (1e6, -1e6):
            gamma = tau / G
            for linear in (False, True):
                # Six decimals of a printed value leave half a millionth of it.
                self.assertLess(self.worst(tau, lambda x, y, z: (gamma * y, 0.0, 0.0), linear=linear), 1e-6, (tau, linear))

    def test_a_wrong_answer_is_reported_at_its_size_for_either_sign_of_the_shear(self):
        # A negative tau made every error negative, so the worst stayed at zero and any
        # F06 passed. The error is a fraction of the strain's magnitude.
        for tau in (1e6, -1e6):
            gamma = tau / G
            self.assertAlmostEqual(self.worst(tau, lambda x, y, z: (0.0, 0.0, 0.0)), 1.0, places=6, msg=tau)
            self.assertAlmostEqual(self.worst(tau, lambda x, y, z: (-gamma * y, 0.0, 0.0)), 2.0, places=6, msg=tau)
            self.assertAlmostEqual(self.worst(tau, lambda x, y, z: (gamma * y, 0.0, 0.25 * gamma * x)), 0.25, places=6, msg=tau)

    def test_a_shear_that_gives_no_strain_to_compare_with_is_refused(self):
        write_f06(self.f06, 2, lambda x, y, z: (0.0, 0.0, 0.0))
        for tau in (0.0, -0.0, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError, msg=tau):
                cube.check(self.f06, 2, tau)

    def test_the_command_refuses_them_too(self):
        write_f06(self.f06, 2, lambda x, y, z: (0.0, 0.0, 0.0))
        script = str(Path(__file__).parent / "generate_tet10_shear_cube.py")
        for tau in ("0", "nan", "inf"):
            run = subprocess.run([sys.executable, script, "--check", str(self.f06), "--cells", "2", f"--tau={tau}"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, (tau, run.stderr))
        wrong = subprocess.run([sys.executable, script, "--check", str(self.f06), "--cells", "2", "--tau=-1e6"],
                               capture_output=True, text=True)
        self.assertEqual(wrong.returncode, 1, wrong.stdout)

    def test_a_solved_cube_matches_for_either_sign_of_the_shear(self):
        if not SOLVER:
            self.skipTest("no solver given")
        for tau in (1e6, -1e6):
            for linear in (False, True):
                deck = Path(self.dir.name) / "cube.bdf"
                cube.write_deck(deck, 2, tau, "f06", False, linear)
                run = subprocess.run([SOLVER, "--backend=cpu", str(deck), str(self.f06)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout[-2000:])
                worst, count = cube.check(self.f06, 2, tau, linear)
                self.assertEqual(count, (3 if linear else 5) ** 3)
                self.assertLess(worst, 1e-6, (tau, linear))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SOLVER = sys.argv.pop(1)
    unittest.main()
