#pragma once
// include/elements/solid_penta15.hpp
// CPENTA15: 15-node quadratic wedge with a projected assumed strain (PSOLID
// ISOP blank, REDUCED or EAS) or the standard displacement element (ISOP =
// FULL), both integrated with the 7-point triangle x 3-point Gauss rule.
// CPENTA15_FORMULATION.md has the derivation and the benchmarks that
// selected it.
//
// The construction is the CHEXA20's (solid_hexa20.hpp), adapted to the
// triangle.  The compatible strain B (6x45, Cartesian engineering Voigt) is
// replaced by
//
//   Bm     = (1/V) int B dV                          (mean strain)
//   A(F)   = C [ Pi_M(TF)_11, Pi_M(TF)_22, Pi_M(TF)_12,      (membrane)
//                Pi_Z(TF)_33,                                (thickness)
//                Pi_M(TF)_23, Pi_M(TF)_31 ]                  (transverse shear)
//   Bs     = Bm + A(B - Bm) - (1/V) int A(B - Bm) dV
//   Bbar   = Bs + m/3 (Pi_L(m'Bs) - m'Bs),   m = (1, 1, 1, 0, 0, 0)
//
// T(xi) maps Cartesian strains to the covariant components
// e_ij = g_i.eps.g_j (engineering shears 2 e_ij) of the natural base vectors
// g_i = dx/dxi_i, xi = (L1, L2, zeta); C = T^-1.  Pi is the det(J)-weighted
// L2 projection over the element onto a polynomial space in (L1, L2, zeta):
//   M = P1(L1, L2) x {1, zeta} + {zeta^2}  (7; the in-plane strain space of
//       an affine wedge);
//   Z = P2(L1, L2) x {1, zeta}             (12);
//   L = P1(L1, L2) x {1, zeta}             (6; the linear wedge).
//
// * The in-plane strains of an affine wedge lie in M, so the membrane
//   projection changes nothing there; on a curved element it removes the
//   parasitic membrane strain of inextensional bending (membrane locking),
//   as the linear membrane strains of the MITC6 shell do.
// * The thickness normal strain loses only its zeta^2 part: nothing on
//   affine elements.
// * Projecting the transverse shear onto M relieves shear locking (its
//   affine space also has the quadratic in-plane terms), and the B-bar onto
//   the linear wedge relieves volumetric locking.
// * Bm and the zero-mean correction make the element reproduce constant
//   strain exactly on any shape and do no work against constant stress: the
//   patch test with curved, off-centre midside nodes.
// * Unlike the CHEXA20's unit frame, the covariant frame is not normalised.
//   The six orientation-preserving relabellings of a wedge include triangle
//   rotations, which mix g_1 and g_2 by a constant unimodular map; covariant
//   components transform by that same constant map, and every space is
//   invariant under it, so the projection commutes with relabelling.  A
//   pointwise normalisation would break this (by 5e-3 on a curved element).
// * K = int Bbar' D Bbar dV is positive semidefinite for any material.
//
// Bbar is used for the stiffness, the thermal load and stress/strain
// recovery; the mass uses the compatible shape functions.  Recovery is at
// the centre and the six corners, as in Nastran.  At a corner whose scaled
// Jacobian is not positive the recovery operator is extrapolated linearly
// from the 3x2 Gauss points.
//
// Either handedness of the grid numbering is accepted (the Jacobian is then
// negative throughout and |det J| is used); a Jacobian that changes sign
// inside the element is an error.
//
// Any of the 9 midside grids may be omitted (NodeId{0}): that edge is then
// linear, its shape function folded into the corners (midside_nodes.hpp),
// and the omitted grid has no DOFs.

#include "elements/element_base.hpp"
#include <array>
#include <span>

namespace vibestran {

class SolidPenta15 : public ElementBase {
public:
  static constexpr int NUM_NODES = 15;
  static constexpr int NUM_DOFS = 45;

  enum class Formulation { AssumedStrain, Full };

  SolidPenta15(ElementId eid, PropertyId pid, std::array<NodeId, NUM_NODES> node_ids,
               const Model &model);

  [[nodiscard]] ElementType type() const noexcept override { return ElementType::CPENTA15; }
  [[nodiscard]] ElementId id() const noexcept override { return eid_; }
  [[nodiscard]] int num_dofs() const noexcept override { return NUM_DOFS; }

  [[nodiscard]] LocalKe stiffness_matrix() const override;
  [[nodiscard]] LocalKe mass_matrix() const override;
  [[nodiscard]] LocalFe thermal_load(std::span<const double> temperatures,
                                     double t_ref) const override;
  [[nodiscard]] std::vector<EqIndex> global_dof_indices(const DofMap &dof_map) const override;
  [[nodiscard]] std::span<const NodeId> node_ids() const noexcept override {
    return {nodes_.data(), NUM_NODES};
  }

  [[nodiscard]] Formulation formulation() const noexcept { return formulation_; }

  /// Total strain (Bbar u, engineering shear, order xx yy zz xy yz zx) and
  /// stress D (strain - thermal strain) at one recovery point, in basic.
  struct PointResponse {
    Eigen::Matrix<double, 6, 1> strain{Eigen::Matrix<double, 6, 1>::Zero()};
    Eigen::Matrix<double, 6, 1> stress{Eigen::Matrix<double, 6, 1>::Zero()};
  };

  /// Response at the centre (index 0) and the corners G1..G6 (1..6) for the
  /// element displacements (45 values, T1 T2 T3 per grid).  `temperatures`
  /// holds the 15 grid temperatures (empty: none) and t_ref the material
  /// reference temperature.
  [[nodiscard]] std::array<PointResponse, 7>
  recover(std::span<const double> displacements, std::span<const double> temperatures,
          double t_ref) const;

  /// The strain operator at the 21 integration points (Bbar, or B for
  /// ISOP = FULL); only used in tests.
  [[nodiscard]] std::vector<Eigen::Matrix<double, 6, NUM_DOFS>>
  integration_point_strain_operators() const;

private:
  ElementId eid_;
  PropertyId pid_;
  std::array<NodeId, NUM_NODES> nodes_;
  const Model &model_;
  Formulation formulation_;
};

} // namespace vibestran
