#!/usr/bin/env python3
"""The shear-cube generator's --check accepts the exact answer and rejects a wrong one,
whichever way the cube is sheared, and rejects a table that is not the cube's.

    test_tet10_shear_cube.py [VIBESTRAN]

With the solver's path, small cubes are also generated, solved and checked end to end.
"""
import io
import math
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from decks import tet10_shear_cube as cube  # noqa: E402

SOLVER = None
G = cube.E / (2 * (1 + cube.NU))


def write_f06(path, n, displacement, linear=False, label=lambda grid: grid, skip=()):
    """A displacement table as the solver prints it, with displacement(x, y, z) at every grid.

    label(grid) is the ID printed for a grid, and the grids in skip get no row."""
    step = 1 if linear else 2
    side = step * n + 1
    lines = ["      D I S P L A C E M E N T S", "   (in global coordinate system at each grid)",
             "           GRID     COORD      T1            T2            T3            R1            R2            R3",
             "                     SYS"]
    for k in range(side):
        for j in range(side):
            for i in range(side):
                u = displacement(i / (step * n), j / (step * n), k / (step * n))
                grid = 1 + i + side * (j + side * k)
                if grid in skip:
                    continue
                values = "  ".join("0.0         " if v == 0 else f"{v: .6E}" for v in (*u, 0.0, 0.0, 0.0))
                lines.append(f"{label(grid):>15}{0:>9}  {values}")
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
        script = str(Path(__file__).parent / "tet10_shear_cube.py")
        for tau in ("0", "nan", "inf"):
            run = subprocess.run([sys.executable, script, "--check", str(self.f06), "--cells", "2", f"--tau={tau}"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, (tau, run.stderr))
        wrong = subprocess.run([sys.executable, script, "--check", str(self.f06), "--cells", "2", "--tau=-1e6"],
                               capture_output=True, text=True)
        self.assertEqual(wrong.returncode, 1, wrong.stdout)

    def refusal(self, tau=1e6, n=2, linear=False):
        """The message check() exits with for the table in self.f06."""
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as stopped, redirect_stderr(stderr):
            cube.check(self.f06, n, tau, linear)
        self.assertNotIn(stopped.exception.code, (0, None))
        return str(stopped.exception.code)

    def test_a_translation_that_is_not_a_finite_number_is_rejected(self):
        # A NaN is neither above nor below the worst error so far, so it left that
        # standing and the table passed; here it is at one grid, in the loaded
        # direction and then in one that should be zero, with every other row exact.
        gamma = 1e6 / G
        at = (0.5, 1.0, 0.5)   # grid 1 + 2 + 5 * (4 + 5 * 2) = 73
        for bad in (math.nan, math.inf, -math.inf):
            for component in (0, 2):
                def field(x, y, z, bad=bad, component=component):
                    u = [gamma * y, 0.0, 0.0]
                    if (x, y, z) == at:
                        u[component] = bad
                    return tuple(u)
                write_f06(self.f06, 2, field)
                message = self.refusal()
                self.assertIn("grid 73 ", message, (bad, component))
                self.assertIn("not a finite number", message, (bad, component))

    def test_every_grid_of_the_cube_needs_exactly_one_row(self):
        gamma = 1e6 / G
        exact = lambda x, y, z: (gamma * y, 0.0, 0.0)
        # The eight rows of a one-cell linear cube, all of them grid 1: the right
        # number of rows, each one exact for the grid it names.
        write_f06(self.f06, 1, lambda x, y, z: (0.0, 0.0, 0.0), linear=True, label=lambda grid: 1)
        self.assertIn("grid 1 has more than one", self.refusal(n=1, linear=True))
        # One grid's row printed under another's ID: still 125 rows.
        write_f06(self.f06, 2, exact, label=lambda grid: 72 if grid == 73 else grid)
        self.assertIn("grid 72 has more than one", self.refusal())
        # A row for a grid the cube does not have, in place of one it does.
        write_f06(self.f06, 2, exact, label=lambda grid: 126 if grid == 73 else grid)
        self.assertIn("grid 126 is not one of the cube's 125", self.refusal())
        # A row missing.
        write_f06(self.f06, 2, exact, skip={73})
        self.assertIn("124 of the cube's 125 grids; grid 73 is the first without one", self.refusal())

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
        # The solver's own table with one displacement replaced by NaN.
        table = self.f06.read_text()
        spoiled, replaced = re.subn(r"(?m)^(\s*\d+\s+0\s+)-?\d\.\d+E[+-]\d+", r"\g<1>NaN", table, count=1)
        self.assertEqual(replaced, 1)
        self.f06.write_text(spoiled)
        self.assertIn("not a finite number", self.refusal(tau=-1e6, linear=True))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SOLVER = sys.argv.pop(1)
    unittest.main()
