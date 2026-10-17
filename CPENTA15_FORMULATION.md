# CPENTA15 formulation

Status (2026-10-17): implemented as `SolidPenta15` (`include/elements/solid_penta15.hpp`,
`src/elements/solid_penta15.cpp`). The numbers below come from the numpy prototype in
`tools/research/penta15_prototype/` (run with `MYSTRAN/.venv/bin/python`); vibestran reproduces them to 2e-6
or better (`tests/integration/test_penta15_reference.cpp`).

## 1. Choice

The 15-node wedge is used in three ways: as a filler in hexahedral meshes, in boundary layers, and as an
extruded triangle mesh of a thin structure with one or two elements through the thickness. The third use
is where the standard displacement element fails. On the CHEXA20 shell decks, with every hexahedron split
into two wedges whose triangles lie in the shell surface, it locks badly: 12% of the pinched-hemisphere
reference at 8x8 and 66% at 16x16. It also locks volumetrically (Lame cylinder at nu = 0.4999: 95.7%).

The CHEXA20's projected assumed strain (`CHEXA20_PLAN.md`, asnl2) carries over to the wedge, with one
change of frame. Its parts are:

- the mean strain;
- natural strain components projected onto polynomial spaces;
- a two-sided zero-mean correction;
- a B-bar dilatation.

It has no internal parameters and no stabilization. Because the correction holds for any linear projection
operator, the patch test with curved, off-centre midside nodes is exact by construction, as for the
CHEXA20. The default (ISOP blank, REDUCED or EAS) is this element. ISOP = FULL is the standard
displacement element, which is what MSC Nastran's CPENTA15 with ISOP = FULL computes (vibestran matches its
F06 for `nas_s30_penta` to every printed digit).

## 2. Formulation

Natural coordinates xi = (L1, L2, zeta), L3 = 1 - L1 - L2. The displacement space is
P2(L) x {1, zeta} + P1(L) x {zeta^2}, and its trace on a quadrilateral face is the 8-node serendipity
element. The element is integrated with the 7-point degree-5 triangle rule x 3-point Gauss (21 points),
which is exact for the affine stiffness and the consistent mass.

1. B_m = (1/V) int B dV.
2. Covariant frame: g_i = dx/dxi_i (not normalised). T maps Cartesian engineering strain to
   (e11, e22, e33, 2e12, 2e23, 2e31), with e_ij = g_i.eps.g_j. C = T^-1.
3. Spaces (det J-weighted L2 projections over the element):
   - membrane e11, e22, 2e12 -> M = P1(L) x {1, zeta} + {zeta^2} (7). This is exactly the in-plane
     strain space of an affine wedge, so the projection changes nothing on affine elements. On curved
     elements it removes the parasitic membrane strain of inextensional bending, as the linear membrane
     strains of the MITC6 shell do.
   - thickness e33 -> Z = P2(L) x {1, zeta} (12). This drops only the zeta^2 part, which an affine
     element does not have.
   - transverse shear 2e23, 2e31 -> M. The affine space also holds the quadratic in-plane terms
     (P2(L) x 1), so this is a genuine reduction: it relieves shear locking, like the CHEXA20's P8 shear.
   - dilatation -> L = P1(L) x {1, zeta} (6, the linear wedge), applied by B-bar.
4. D_g = A(B - B_m)_g, Bs = B_m + D - (1/V) int D dV, and Bbar = Bs + m/3 (Pi_L(m'Bs) - m'Bs).
5. K = int Bbar' D Bbar dV. The thermal load int Bbar' D eps_th dV and the recovery
   sigma = D (Bbar u - eps_th) use the same Bbar. Recovery is at the centre and the 6 corners; where a
   corner's scaled Jacobian is not positive (a quarter-point corner, for example), the operator is
   extrapolated linearly from the 3x2 Gauss points. The mass uses the compatible N; HRZ lumping is
   positive.

**Why the frame is covariant, not normalised.** The CHEXA20 uses unit vectors g_i/|g_i|. The six
orientation-preserving relabellings of a hexahedron permute and negate the axes, and a per-axis scaling
commutes with that. The relabellings of a wedge include triangle rotations, which map (g_1, g_2) by a
constant unimodular matrix. Unnormalised covariant components transform by that constant map, and every
space above is invariant under the affine maps of the triangle and zeta -> -zeta. So the projection
commutes with relabelling exactly. A unit-vector frame breaks this by 5e-3 on a curved element (variant
`aswu`), and an area-scaled one (`aswa`) gave the same benchmarks as the covariant frame. Mirrored
numberings, with a negative Jacobian throughout, are accepted and give the same element (|det J| is used).

**Omitted midside grids.** These are folded through `midside_nodes.hpp` with `kPenta15Edges`. Since Bbar
is linear in B column by column, and the geometry equals the grid at its edge midpoint, the element with
an omitted grid equals the complete element constrained by u_m = (u_a + u_b)/2. The unit and MPC tests
check this.

## 3. Results

Element checks (`tools/research/penta15_prototype/checks.py`, `tests/unit/test_solid_penta15.cpp`):

- Shapes: parent, curved-distorted, needle, slab, sheared prism and a thin shell segment (R/t = 250),
  at nu = 0.3 and 0.4999. Each has exactly 6 rigid modes. The deformation spectrum is never below 0.017
  of the standard element's at nu = 0.3, where the thin segment's locked bending is relieved. At
  nu = 0.4999 it is about 3e-3, from the B-bar.
- Constant strain is exact at all 21 points and 7 recovery points.
- Nodal forces of a constant stress equal the compatible element's to 1e-11.
- The 12 numberings and an arbitrary rotation leave K unchanged to 1e-12.
- Whole unconstrained meshes (patch, twisted beam, cylinder) have exactly 6 zero modes.

Benchmarks. The decks are the CHEXA20 decks split into wedges (`split_hexa20.py`), one element through
the thickness, plus a generated curved patch (`make_patch.py`). Values are % of the reference.

| deck | full | red (3x2) | **asw** | asw, no membrane proj. | asw, no shear proj. | B-bar only |
|---|---:|---:|---:|---:|---:|---:|
| Scordelis-Lo roof | 93.69 | 97.69 | **97.83** | 97.03 | 94.79 | 94.04 |
| twisted beam, in-plane | 98.52 | 99.05 | **99.02** | 98.69 | 98.89 | 98.56 |
| twisted beam, out-of-plane | 99.12 | 99.59 | **99.55** | 99.30 | 99.42 | 99.17 |
| plate, simply supported | 98.47 | 99.47 | **99.56** | 99.56 | 98.47 | 98.47 |
| plate, clamped | 94.78 | 96.33 | **96.45** | 96.45 | 94.78 | 94.78 |
| hemisphere 4x4 | 0.93 | 5.01 | **3.89** | 1.98 | 1.74 | 1.17 |
| hemisphere 8x8 | 11.93 | 37.54 | **32.63** | 20.38 | 19.59 | 14.34 |
| hemisphere 12x12 | 39.48 | 72.50 | **68.33** | 54.49 | 53.21 | 44.37 |
| hemisphere 16x16 | 66.40 | 88.01 | **85.96** | 78.03 | 77.00 | 70.53 |
| cylinder 4x4 | 13.15 | 35.08 | **34.41** | 31.26 | 16.49 | 14.71 |
| cylinder 8x8 | 47.43 | 69.95 | **69.34** | 65.95 | 53.42 | 50.49 |
| cylinder 12x12 | 72.96 | 86.64 | **86.37** | 84.96 | 75.99 | 74.59 |
| cylinder 16x16 | 85.39 | 93.67 | **93.48** | 92.91 | 86.66 | 86.08 |
| Lame cylinder, nu = 0.3 | 99.96 | 99.97 | **99.89** | 99.93 | 99.91 | 99.96 |
| Lame cylinder, nu = 0.4999 | 95.70 | 99.91 | **99.80** | 99.86 | 99.84 | 99.90 |
| curved patch, max u error / 1e-3 | 2.4e-15 | 5.2e-4 | **3.7e-15** | 4.4e-15 | 3.4e-15 | 2.2e-15 |

The assumed strain roughly triples the coarse-mesh hemisphere and cylinder results and comes within a few
points of 3x2 reduced integration, the accuracy ceiling here. Reduced integration fails the curved patch
test and has three spurious modes per element. Both projections are needed: dropping either loses most of
the gain on curved shells. Flat plates gain from the shear projection only, as expected, since their
membrane projection is exact.

Split triangles still converge more slowly than the CHEXA20 on these inextensional benchmarks: at 8x8 the
CHEXA20 gives 97.9% / 96.4%. This is a property of the 6-node triangle, which reduced integration does not
remove either. For thin curved shells meshed with wedges, refine more or use CHEXA20 where the mesh
allows. Locking-free 6-node triangles need special tying schemes (MITC6 with membrane and shear tying);
those are a possible later step and do not fit the projection framework without losing exactness or
invariance.

## 4. Alternatives considered

- **Standard displacement element as the default.** It passes every consistency check, but the table shows
  its membrane, shear and volumetric locking. It is kept for ISOP = FULL, which is Nastran's meaning of
  FULL.
- **MYSTRAN's reduced shear integration** (`PENTA` in `SOLID_ELEMENTS.f03`, ISOP blank). With the
  7x3 rule, it evaluates the shear rows at the 3x2 points and writes them over the shear rows of only
  the first six of the 21 points. Its stress recovery uses the compatible B, which is not the operator
  of the stiffness. Not adopted; the suite's CPENTA15 decks use ISOP = FULL anyway.
- **Plain 3x2 integration.** Three spurious modes per element and a failed curved patch test (5e-4).
- **Transverse shear onto P1(L) (no zeta).** The single element was full rank, but the mesh had
  mechanisms: the twisted beam gave 347% and 3968%. Rejected.
- **Unit-vector frame (as the CHEXA20).** It breaks relabelling invariance (5e-3). The area-scaled
  covariant frame keeps it, but it gave the same numbers as the plain covariant frame, so the simpler one
  was kept.
