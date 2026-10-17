#pragma once
// include/elements/penta15_shape.hpp
// Shape functions of the 15-node wedge in Nastran's CPENTA grid order.
// Natural coordinates (L1, L2, zeta), L3 = 1 - L1 - L2:
//   G1..G3   bottom corners (zeta = -1) at L1 = 1, L2 = 1, L3 = 1;
//   G4..G6   top corners (zeta = +1) above G1..G3;
//   G7..G9   midside nodes of the bottom edges G1-G2, G2-G3, G3-G1;
//   G10..G12 midside nodes of the vertical edges G1-G4, G2-G5, G3-G6;
//   G13..G15 midside nodes of the top edges G4-G5, G5-G6, G6-G4.
// The functions span P2(L1, L2) x {1, zeta} + P1(L1, L2) x {zeta^2}; their
// trace on a quadrilateral face is the 8-node serendipity element, so the
// CPENTA15 conforms to the CHEXA20.

#include <array>
#include <cstddef>

namespace vibestran {

struct Penta15ShapeData {
  std::array<double, 15> N{};
  /// dN[a][k] = dN_a / dxi_k, xi = (L1, L2, zeta).
  std::array<std::array<double, 3>, 15> dN{};
};

/// Natural coordinates (L1, L2, zeta) of the 15 grids.
inline constexpr std::array<std::array<double, 3>, 15> kPenta15Nodes{{
    {1, 0, -1},     {0, 1, -1},     {0, 0, -1},     {1, 0, 1},     {0, 1, 1},
    {0, 0, 1},      {0.5, 0.5, -1}, {0, 0.5, -1},   {0.5, 0, -1},  {1, 0, 0},
    {0, 1, 0},      {0, 0, 0},      {0.5, 0.5, 1},  {0, 0.5, 1},   {0.5, 0, 1},
}};

/// The two corners (0-based) of the edge of midside node 6..14.
inline constexpr std::array<std::array<int, 2>, 9> kPenta15Edges{{
    {0, 1}, {1, 2}, {2, 0},
    {0, 3}, {1, 4}, {2, 5},
    {3, 4}, {4, 5}, {5, 3},
}};

[[nodiscard]] inline Penta15ShapeData penta15_shape_functions(double L1, double L2,
                                                              double zeta) {
  const std::array<double, 3> L{L1, L2, 1.0 - L1 - L2};
  // dL_i / d(L1, L2)
  static constexpr std::array<std::array<double, 2>, 3> dL{{{1, 0}, {0, 1}, {-1, -1}}};
  const double b = 1.0 - zeta * zeta;
  Penta15ShapeData s;
  for (std::size_t c = 0; c < 6; ++c) {
    // N = L_i (2 L_i - 1) (1 + zc zeta) / 2 - L_i (1 - zeta^2) / 2
    const std::size_t i = c % 3;
    const double zc = c < 3 ? -1.0 : 1.0;
    const double f = 0.5 * (1.0 + zc * zeta);
    const double Li = L[i];
    s.N[c] = Li * (2.0 * Li - 1.0) * f - 0.5 * Li * b;
    const double dNdL = (4.0 * Li - 1.0) * f - 0.5 * b;
    s.dN[c][0] = dNdL * dL[i][0];
    s.dN[c][1] = dNdL * dL[i][1];
    s.dN[c][2] = 0.5 * zc * Li * (2.0 * Li - 1.0) + Li * zeta;
  }
  for (std::size_t k = 0; k < 9; ++k) {
    const std::size_t m = 6 + k;
    const auto i = static_cast<std::size_t>(kPenta15Edges[k][0] % 3);
    const auto j = static_cast<std::size_t>(kPenta15Edges[k][1] % 3);
    if (k >= 3 && k < 6) {
      // Vertical edge: N = L_i (1 - zeta^2)
      s.N[m] = L[i] * b;
      s.dN[m][0] = b * dL[i][0];
      s.dN[m][1] = b * dL[i][1];
      s.dN[m][2] = -2.0 * zeta * L[i];
    } else {
      // Triangle edge: N = 2 L_i L_j (1 + zc zeta)
      const double zc = k < 3 ? -1.0 : 1.0;
      const double f = 1.0 + zc * zeta;
      s.N[m] = 2.0 * L[i] * L[j] * f;
      for (std::size_t d = 0; d < 2; ++d)
        s.dN[m][d] = 2.0 * f * (dL[i][d] * L[j] + L[i] * dL[j][d]);
      s.dN[m][2] = 2.0 * zc * L[i] * L[j];
    }
  }
  return s;
}

} // namespace vibestran
