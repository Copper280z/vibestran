// y = K x for a Kuhn-split cube of straight-edged CTETRA10s, without storing K.
//
// A prototype for a matrix-free quadratic level: how long one product takes per
// element, to compare with the product of an assembled matrix (about 84 nonzeros a
// row). Each element's force is B' D B u at four Gauss points, exact for a
// straight-edged quadratic tetrahedron. Cells are coloured by the parity of their
// indices so that cells of one colour share no grid: threads then add into y
// without races and each grid's sum has a fixed order.
//
//   g++ -O3 -march=native -fopenmp tet10_matfree_bench.cpp -o tet10_matfree_bench
//   ./tet10_matfree_bench N [repeats]
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
const double kE = 2.1e11, kNu = 0.3;
const double kLambda = kE * kNu / ((1 + kNu) * (1 - 2 * kNu)), kMu = kE / (2 * (1 + kNu));
// Corners, then midsides of edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4.
const int kEdges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};

struct Mesh {
  int n, side;
  std::vector<std::array<int, 10>> elements; // six per cell, cell by cell
  std::vector<double> xyz;
};

Mesh make_mesh(int n) {
  Mesh m{n, 2 * n + 1, {}, {}};
  const int side = m.side;
  m.xyz.resize(std::size_t(side) * side * side * 3);
  for (int k = 0; k < side; ++k)
    for (int j = 0; j < side; ++j)
      for (int i = 0; i < side; ++i) {
        const std::size_t g = std::size_t(i) + std::size_t(side) * (j + std::size_t(side) * k);
        m.xyz[3 * g] = double(i) / (2 * n);
        m.xyz[3 * g + 1] = double(j) / (2 * n);
        m.xyz[3 * g + 2] = double(k) / (2 * n);
      }
  const int paths[6][2][3] = {{{1, 0, 0}, {1, 1, 0}}, {{0, 1, 0}, {0, 1, 1}}, {{0, 0, 1}, {1, 0, 1}},
                              {{1, 1, 0}, {0, 1, 0}}, {{0, 1, 1}, {0, 0, 1}}, {{1, 0, 1}, {1, 0, 0}}};
  m.elements.reserve(std::size_t(6) * n * n * n);
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        for (const auto& path : paths) {
          const int c[4][3] = {{0, 0, 0}, {path[0][0], path[0][1], path[0][2]}, {path[1][0], path[1][1], path[1][2]}, {1, 1, 1}};
          std::array<int, 10> e{};
          const auto grid = [&](int a, int b) {
            return (2 * i + c[a][0] + c[b][0]) + side * ((2 * j + c[a][1] + c[b][1]) + side * (2 * k + c[a][2] + c[b][2]));
          };
          for (int a = 0; a < 4; ++a) e[a] = grid(a, a);
          for (int q = 0; q < 6; ++q) e[4 + q] = grid(kEdges[q][0], kEdges[q][1]);
          m.elements.push_back(e);
        }
  return m;
}

// dN/dL at the four Gauss points: [point][node][barycentric coordinate].
struct Rule {
  double dndl[4][10][4];
  Rule() {
    const double a = 0.5854101966249685, b = 0.1381966011250105;
    for (int g = 0; g < 4; ++g) {
      double l[4] = {b, b, b, b};
      l[g] = a;
      for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) dndl[g][i][k] = i == k ? 4 * l[i] - 1 : 0.0;
      for (int q = 0; q < 6; ++q)
        for (int k = 0; k < 4; ++k)
          dndl[g][4 + q][k] = 4 * ((kEdges[q][0] == k ? l[kEdges[q][1]] : 0.0) + (kEdges[q][1] == k ? l[kEdges[q][0]] : 0.0));
    }
  }
};

inline void element_product(const Rule& rule, const std::array<int, 10>& e, const double* xyz, const double* x, double* y) {
  // Gradients of the barycentric coordinates: rows of J^-1, and minus their sum.
  const double* p0 = xyz + 3 * e[0];
  double jm[3][3];
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) jm[r][c] = xyz[3 * e[c + 1] + r] - p0[r];
  const double det = jm[0][0] * (jm[1][1] * jm[2][2] - jm[1][2] * jm[2][1]) - jm[0][1] * (jm[1][0] * jm[2][2] - jm[1][2] * jm[2][0]) +
                     jm[0][2] * (jm[1][0] * jm[2][1] - jm[1][1] * jm[2][0]);
  const double inv = 1 / det;
  double gl[4][3];
  gl[1][0] = (jm[1][1] * jm[2][2] - jm[1][2] * jm[2][1]) * inv;
  gl[1][1] = (jm[0][2] * jm[2][1] - jm[0][1] * jm[2][2]) * inv;
  gl[1][2] = (jm[0][1] * jm[1][2] - jm[0][2] * jm[1][1]) * inv;
  gl[2][0] = (jm[1][2] * jm[2][0] - jm[1][0] * jm[2][2]) * inv;
  gl[2][1] = (jm[0][0] * jm[2][2] - jm[0][2] * jm[2][0]) * inv;
  gl[2][2] = (jm[0][2] * jm[1][0] - jm[0][0] * jm[1][2]) * inv;
  gl[3][0] = (jm[1][0] * jm[2][1] - jm[1][1] * jm[2][0]) * inv;
  gl[3][1] = (jm[0][1] * jm[2][0] - jm[0][0] * jm[2][1]) * inv;
  gl[3][2] = (jm[0][0] * jm[1][1] - jm[0][1] * jm[1][0]) * inv;
  for (int c = 0; c < 3; ++c) gl[0][c] = -(gl[1][c] + gl[2][c] + gl[3][c]);

  double u[10][3], f[10][3] = {};
  for (int a = 0; a < 10; ++a)
    for (int c = 0; c < 3; ++c) u[a][c] = x[3 * e[a] + c];
  const double weight = std::abs(det) / 24; // volume / 4
  for (int g = 0; g < 4; ++g) {
    double dn[10][3];
    for (int a = 0; a < 10; ++a)
      for (int c = 0; c < 3; ++c)
        dn[a][c] = rule.dndl[g][a][0] * gl[0][c] + rule.dndl[g][a][1] * gl[1][c] + rule.dndl[g][a][2] * gl[2][c] + rule.dndl[g][a][3] * gl[3][c];
    double h[3][3] = {}; // displacement gradient
    for (int a = 0; a < 10; ++a)
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) h[r][c] += u[a][r] * dn[a][c];
    const double trace = h[0][0] + h[1][1] + h[2][2];
    double s[3][3];
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) s[r][c] = weight * (kMu * (h[r][c] + h[c][r]) + (r == c ? kLambda * trace : 0.0));
    for (int a = 0; a < 10; ++a)
      for (int r = 0; r < 3; ++r) f[a][r] += s[r][0] * dn[a][0] + s[r][1] * dn[a][1] + s[r][2] * dn[a][2];
  }
  for (int a = 0; a < 10; ++a)
    for (int c = 0; c < 3; ++c) y[3 * e[a] + c] += f[a][c];
}

void product(const Mesh& m, const Rule& rule, const std::vector<double>& x, std::vector<double>& y) {
  const std::ptrdiff_t n = m.n;
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(y.size()); ++i) y[i] = 0;
  for (int colour = 0; colour < 8; ++colour) {
    const int ci = colour & 1, cj = (colour >> 1) & 1, ck = (colour >> 2) & 1;
#pragma omp parallel for collapse(2) schedule(static)
    for (std::ptrdiff_t k = ck; k < n; k += 2)
      for (std::ptrdiff_t j = cj; j < n; j += 2)
        for (std::ptrdiff_t i = ci; i < n; i += 2) {
          const std::size_t cell = std::size_t(i) + std::size_t(n) * (j + std::size_t(n) * k);
          for (int t = 0; t < 6; ++t) element_product(rule, m.elements[6 * cell + t], m.xyz.data(), x.data(), y.data());
        }
  }
}
} // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 40;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 10;
  const Mesh m = make_mesh(n);
  const Rule rule;
  const std::size_t dofs = m.xyz.size();
  std::vector<double> x(dofs), y(dofs), z(dofs), kx(dofs), kz(dofs);

  // The exact shear field u = (gamma y, 0, 0) has constant stress: no force at any interior grid.
  for (std::size_t g = 0; g < dofs / 3; ++g) { x[3 * g] = 1e-5 * m.xyz[3 * g + 1]; x[3 * g + 1] = x[3 * g + 2] = 0; }
  product(m, rule, x, y);
  double interior = 0, boundary = 0;
  const int side = m.side;
  for (int k = 0; k < side; ++k)
    for (int j = 0; j < side; ++j)
      for (int i = 0; i < side; ++i) {
        const std::size_t g = std::size_t(i) + std::size_t(side) * (j + std::size_t(side) * k);
        const bool inside = i > 0 && j > 0 && k > 0 && i < side - 1 && j < side - 1 && k < side - 1;
        for (int c = 0; c < 3; ++c) (inside ? interior : boundary) = std::max(inside ? interior : boundary, std::abs(y[3 * g + c]));
      }
  // Symmetry: x'K z = z'K x on random vectors.
  std::mt19937_64 random(1);
  std::uniform_real_distribution<double> uniform(-1, 1);
  for (auto& v : x) v = uniform(random);
  for (auto& v : z) v = uniform(random);
  product(m, rule, x, kx);
  product(m, rule, z, kz);
  double xkz = 0, zkx = 0;
  for (std::size_t i = 0; i < dofs; ++i) { xkz += x[i] * kz[i]; zkx += z[i] * kx[i]; }
  std::printf("N=%d: %zu elements, %zu equations\n", n, m.elements.size(), dofs);
  std::printf("  shear field: largest interior force %.3e, largest boundary force %.3e (ratio %.1e)\n", interior, boundary, interior / boundary);
  std::printf("  symmetry: |x'Kz - z'Kx| / |x'Kz| = %.1e\n", std::abs(xkz - zkx) / std::abs(xkz));

  double best = 1e300;
  for (int r = 0; r < repeats; ++r) {
    const auto start = std::chrono::steady_clock::now();
    product(m, rule, x, y);
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  const double per_element = best / double(m.elements.size());
  std::printf("  product: %.1f ms, %.1f ns per element; at 8M elements %.2f s\n", best * 1e3, per_element * 1e9, per_element * 8e6);
  return 0;
}
