#pragma once
// include/elements/rbe_constraints.hpp
// Expand RBE2 and RBE3 elements into MPC equations.

#include "core/model.hpp"
#include <unordered_map>
#include <vector>

namespace vibestran {

/// Expand an RBE2 element into MPC equations.
/// For each dependent node gm and each constrained DOF d in rbe.cm, generates
/// rigid-body MPCs coupling gm to the independent node gn.
/// Rotation DOFs that are already constrained (solid-only nodes) are skipped
/// by not generating MPCs for them; the solver will silently skip them.
/// With ALPHA and nodal temperatures, each dependent grid also moves by the
/// free thermal expansion alpha (T - TREF) r of its offset r from gn, the
/// right-hand side of its translation equations; T is the average
/// temperature of the element's grids (TREF for a grid without one).
/// @param rbe          The RBE2 definition.
/// @param model        Used to look up node positions.
/// @param out          Appended with the generated MPC equations.
/// @param temperatures Nodal temperatures for thermal expansion; empty for none.
void expand_rbe2(const Rbe2& rbe, const Model& model, std::vector<Mpc>& out,
                 const std::unordered_map<NodeId, double>& temperatures = {});

/// Expand an RBE3 element into MPC equations.
/// Generates one MPC per constrained DOF in rbe.refc, expressing the reference
/// node motion as a weighted average of independent node motions. Each
/// equation's first term is its preferred dependent DOF: a REFC component of
/// the reference grid, or with UM, one of the UM components.
/// With ALPHA and nodal temperatures, the independent grids' motion is fitted
/// after removing the free thermal expansion alpha (T - TREF) r_i about the
/// reference grid, which gives the equations a right-hand side; T is the
/// average temperature of the element's grids (TREF for a grid without one).
/// @param rbe          The RBE3 definition.
/// @param model        Used to look up node positions.
/// @param out          Appended with the generated MPC equations.
/// @param temperatures Nodal temperatures for thermal expansion; empty for none.
void expand_rbe3(const Rbe3& rbe, const Model& model, std::vector<Mpc>& out,
                 const std::unordered_map<NodeId, double>& temperatures = {});

} // namespace vibestran
