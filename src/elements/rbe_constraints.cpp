// src/elements/rbe_constraints.cpp
// Expand RBE2 / RBE3 elements into MPC equations.

#include "elements/rbe_constraints.hpp"
#include "core/coord_sys.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <map>

namespace vibestran {

namespace {

// The temperature change a rigid element's ALPHA acts on: the mean over its
// grids less TREF. A grid without a temperature is at TREF.
double rigid_temperature_change(
    std::vector<NodeId> grids, const double tref,
    const std::unordered_map<NodeId, double>& temperatures) {
    std::sort(grids.begin(), grids.end(),
              [](NodeId a, NodeId b) { return a.value < b.value; });
    grids.erase(std::unique(grids.begin(), grids.end()), grids.end());
    double sum = 0.0;
    for (const NodeId grid : grids) {
        const auto it = temperatures.find(grid);
        sum += it != temperatures.end() ? it->second : tref;
    }
    return sum / static_cast<double>(grids.size()) - tref;
}

} // namespace

// RBE2 rigid-body constraint: gm moves with gn as a rigid body, plus the
// free thermal expansion of its offset when the element has ALPHA.
void expand_rbe2(const Rbe2& rbe, const Model& model, std::vector<Mpc>& out,
                 const std::unordered_map<NodeId, double>& temperatures) {
    const Vec3 pos_n = model.node(rbe.gn).position;
    double strain = 0.0;
    if (rbe.alpha > 0.0 && !temperatures.empty()) {
        std::vector<NodeId> grids{rbe.gn};
        grids.insert(grids.end(), rbe.gm.begin(), rbe.gm.end());
        strain = rbe.alpha *
                 rigid_temperature_change(std::move(grids), rbe.tref, temperatures);
    }

    for (NodeId gm : rbe.gm) {
        const Vec3 pos_m = model.node(gm).position;
        Vec3 r{pos_m.x - pos_n.x, pos_m.y - pos_n.y, pos_m.z - pos_n.z};
        MpcSetId sid{0};

        auto make_mpc = [&](std::initializer_list<MpcTerm> terms,
                            const double rhs = 0.0) {
            Mpc mpc;
            mpc.sid = sid;
            mpc.terms = std::vector<MpcTerm>(terms);
            mpc.rhs = rhs;
            out.push_back(std::move(mpc));
        };

        // u_m = u_n + theta_n x r + strain r
        if (rbe.cm.has(1)) {
            make_mpc({{gm, 1, +1.0}, {rbe.gn, 1, -1.0},
                      {rbe.gn, 5, -r.z}, {rbe.gn, 6, +r.y}}, strain * r.x);
        }
        if (rbe.cm.has(2)) {
            make_mpc({{gm, 2, +1.0}, {rbe.gn, 2, -1.0},
                      {rbe.gn, 4, +r.z}, {rbe.gn, 6, -r.x}}, strain * r.y);
        }
        if (rbe.cm.has(3)) {
            make_mpc({{gm, 3, +1.0}, {rbe.gn, 3, -1.0},
                      {rbe.gn, 4, -r.y}, {rbe.gn, 5, +r.x}}, strain * r.z);
        }
        if (rbe.cm.has(4))
            make_mpc({{gm, 4, +1.0}, {rbe.gn, 4, -1.0}});
        if (rbe.cm.has(5))
            make_mpc({{gm, 5, +1.0}, {rbe.gn, 5, -1.0}});
        if (rbe.cm.has(6))
            make_mpc({{gm, 6, +1.0}, {rbe.gn, 6, -1.0}});
    }
}

namespace {

Eigen::Matrix3d displacement_axes(const Model& model, const NodeId node) {
    const Mat3 axes = model.displacement_axes(node);
    Eigen::Matrix3d result;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            result(row, col) = axes(row, col);
    return result;
}

struct Rbe3Column {
    NodeId node{0};
    int component{0};
    Eigen::Matrix3d axes{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d offset{Eigen::Vector3d::Zero()}; // from the reference grid, basic
};

using DofKey = std::pair<NodeId, int>; // grid, 1-based basic component

// The temperature change an RBE3's ALPHA acts on, over the reference and
// independent grids.
double rbe3_temperature_change(
    const Rbe3& rbe, const std::unordered_map<NodeId, double>& temperatures) {
    std::vector<NodeId> grids{rbe.ref_node};
    for (const auto& group : rbe.weight_groups)
        grids.insert(grids.end(), group.nodes.begin(), group.nodes.end());
    return rigid_temperature_change(std::move(grids), rbe.tref, temperatures);
}

// The basic DOF that stands for each UM component as an equation's pivot:
// the basic axis with the largest share of the component's direction, each
// axis used once per grid and block. A grid in the basic system gets the
// component itself, as Nastran's m-set does.
std::vector<DofKey> um_pivots(const Rbe3& rbe, const Model& model) {
    std::vector<DofKey> pivots;
    std::map<std::pair<NodeId, int>, std::array<bool, 3>> used;
    for (const Rbe3DependentDofs& entry : rbe.um) {
        const Mat3 axes = model.displacement_axes(entry.node);
        for (int component = 1; component <= 6; ++component) {
            if (!entry.components.has(component))
                continue;
            const int block = component <= 3 ? 0 : 3;
            const int axis = component - 1 - block;
            auto& taken = used[{entry.node, block}];
            int best = -1;
            for (int basic = 0; basic < 3; ++basic)
                if (!taken[static_cast<size_t>(basic)] &&
                    (best < 0 || std::abs(axes(basic, axis)) >
                                     std::abs(axes(best, axis))))
                    best = basic;
            taken[static_cast<size_t>(best)] = true;
            pivots.push_back({entry.node, block + best + 1});
        }
    }
    return pivots;
}

Eigen::MatrixXd select_matrix(const Eigen::MatrixXd& matrix,
                              const std::vector<int>& rows,
                              const std::vector<int>& cols) {
    Eigen::MatrixXd selected(rows.size(), cols.size());
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < cols.size(); ++j)
            selected(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                matrix(rows[i], cols[j]);
    return selected;
}

Eigen::MatrixXd select_rows(const Eigen::MatrixXd& matrix,
                            const std::vector<int>& rows) {
    Eigen::MatrixXd selected(rows.size(), matrix.cols());
    for (size_t i = 0; i < rows.size(); ++i)
        selected.row(static_cast<Eigen::Index>(i)) = matrix.row(rows[i]);
    return selected;
}

} // namespace

// Weighted least-squares fit of independent scalar DOFs to the six rigid-body
// motions at the reference grid. A = sum(w H H^T), B_j = -w H. Components
// omitted from REFC are eliminated with a generalized Schur complement.
void expand_rbe3(const Rbe3& rbe, const Model& model, std::vector<Mpc>& out,
                 const std::unordered_map<NodeId, double>& temperatures) {
    const GridPoint& reference = model.node(rbe.ref_node);
    const Eigen::Vector3d reference_position{
        reference.position.x, reference.position.y, reference.position.z};
    const Eigen::Matrix3d reference_axes =
        displacement_axes(model, rbe.ref_node);

    Eigen::Matrix<double, 6, 6> a =
        Eigen::Matrix<double, 6, 6>::Zero();
    std::vector<Eigen::Matrix<double, 6, 1>> b_columns;
    std::vector<Rbe3Column> columns;

    for (const auto& group : rbe.weight_groups) {
        for (const NodeId node : group.nodes) {
            const GridPoint& independent = model.node(node);
            const Eigen::Vector3d position{
                independent.position.x, independent.position.y,
                independent.position.z};
            const Eigen::Vector3d relative =
                reference_axes.transpose() * (position - reference_position);
            const Eigen::Matrix3d independent_axes =
                displacement_axes(model, node);
            const Eigen::Matrix3d axes_in_reference =
                reference_axes.transpose() * independent_axes;

            for (int component = 1; component <= 6; ++component) {
                if (!group.component.has(component))
                    continue;
                Eigen::Matrix<double, 6, 1> h =
                    Eigen::Matrix<double, 6, 1>::Zero();
                const Eigen::Vector3d direction = axes_in_reference.col(
                    component <= 3 ? component - 1 : component - 4);
                if (component <= 3) {
                    h.head<3>() = direction;
                    h.tail<3>() = relative.cross(direction);
                } else {
                    h.tail<3>() = direction;
                }
                a.noalias() += group.weight * h * h.transpose();
                b_columns.push_back(-group.weight * h);
                columns.push_back({node, component, independent_axes,
                                   position - reference_position});
            }
        }
    }

    if (columns.empty())
        throw SolverError(std::format(
            "RBE3 {} has no active independent DOFs", rbe.eid.value));

    Eigen::MatrixXd b(6, static_cast<Eigen::Index>(b_columns.size()));
    for (size_t col = 0; col < b_columns.size(); ++col)
        b.col(static_cast<Eigen::Index>(col)) = b_columns[col];

    std::vector<int> retained;
    std::vector<int> discarded;
    for (int component = 0; component < 6; ++component) {
        if (rbe.refc.has(component + 1))
            retained.push_back(component);
        else
            discarded.push_back(component);
    }
    if (retained.empty())
        throw SolverError(std::format(
            "RBE3 {} has no active REFC components", rbe.eid.value));

    Eigen::MatrixXd a_reduced = select_matrix(a, retained, retained);
    Eigen::MatrixXd b_reduced = select_rows(b, retained);
    if (!discarded.empty()) {
        const Eigen::MatrixXd a_dd = select_matrix(a, discarded, discarded);
        const Eigen::MatrixXd a_dr = select_matrix(a, discarded, retained);
        const Eigen::MatrixXd a_rd = select_matrix(a, retained, discarded);
        const Eigen::MatrixXd b_d = select_rows(b, discarded);
        Eigen::MatrixXd rhs(a_dr.rows(), a_dr.cols() + b_d.cols());
        rhs << a_dr, b_d;

        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> decomposition(a_dd);
        decomposition.setThreshold(1e-12);
        const Eigen::MatrixXd eliminated = decomposition.solve(rhs);
        const double residual = (a_dd * eliminated - rhs).cwiseAbs().maxCoeff();
        const double scale = std::max(1.0, rhs.cwiseAbs().maxCoeff());
        if (residual > 1e-10 * scale) {
            throw SolverError(std::format(
                "RBE3 {} has an inconsistent rank-deficient omitted-component "
                "system (residual {:.3e})", rbe.eid.value, residual));
        }
        a_reduced.noalias() -= a_rd * eliminated.leftCols(
            static_cast<Eigen::Index>(retained.size()));
        b_reduced.noalias() -= a_rd * eliminated.rightCols(b_d.cols());
    }

    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> rank_check(a_reduced);
    rank_check.setThreshold(1e-12);
    if (rank_check.rank() < static_cast<Eigen::Index>(retained.size())) {
        throw SolverError(std::format(
            "RBE3 {} cannot determine all {} requested REFC components; rank is {}",
            rbe.eid.value, retained.size(), rank_check.rank()));
    }

    // Thermal expansion: each independent translation is measured from its
    // freely expanded position, A u_ref + B (u - t) = 0, so B t is the
    // right-hand side. Rotations do not expand.
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(retained.size()));
    if (rbe.alpha > 0.0 && !temperatures.empty()) {
        const double strain =
            rbe.alpha * rbe3_temperature_change(rbe, temperatures);
        Eigen::VectorXd expansion = Eigen::VectorXd::Zero(b_reduced.cols());
        for (size_t col = 0; col < columns.size(); ++col) {
            const Rbe3Column& source = columns[col];
            if (source.component <= 3)
                expansion(static_cast<Eigen::Index>(col)) =
                    strain * source.offset.dot(
                                 source.axes.col(source.component - 1));
        }
        rhs = b_reduced * expansion;
    }

    // Each reduced equation on the basic components of its DOFs.
    std::vector<std::map<DofKey, double>> rows(retained.size());
    for (size_t row = 0; row < retained.size(); ++row) {
        std::map<DofKey, double>& coefficients = rows[row];
        for (size_t col = 0; col < retained.size(); ++col) {
            const int local_component = retained[col];
            const int offset = local_component < 3 ? 0 : 3;
            const Eigen::Vector3d axis =
                reference_axes.col(local_component % 3);
            for (int basic = 0; basic < 3; ++basic) {
                coefficients[{rbe.ref_node, offset + basic + 1}] +=
                    a_reduced(static_cast<Eigen::Index>(row),
                              static_cast<Eigen::Index>(col)) * axis(basic);
            }
        }
        for (size_t col = 0; col < columns.size(); ++col) {
            const Rbe3Column& source = columns[col];
            const int offset = source.component <= 3 ? 0 : 3;
            const Eigen::Vector3d axis = source.axes.col(
                source.component <= 3 ? source.component - 1
                                      : source.component - 4);
            for (int basic = 0; basic < 3; ++basic) {
                coefficients[{source.node, offset + basic + 1}] +=
                    b_reduced(static_cast<Eigen::Index>(row),
                              static_cast<Eigen::Index>(col)) * axis(basic);
            }
        }
    }

    const auto row_tolerance = [](const std::map<DofKey, double>& row) {
        double scale = 0.0;
        for (const auto& [key, coefficient] : row)
            scale = std::max(scale, std::abs(coefficient));
        return 10.0 * std::numeric_limits<double>::epsilon() * scale;
    };

    if (!rbe.um.empty()) {
        // UM names the dependent set: solve the equations for it, so each
        // row has one UM pivot with coefficient 1 and none of the others.
        const std::vector<DofKey> pivots = um_pivots(rbe, model);
        if (pivots.size() != rows.size())
            throw SolverError(std::format(
                "RBE3 {} UM lists {} components for {} equations",
                rbe.eid.value, pivots.size(), rows.size()));
        std::map<DofKey, Eigen::Index> key_index;
        for (const auto& row : rows)
            for (const auto& [key, coefficient] : row)
                key_index.try_emplace(key, 0);
        Eigen::Index next = 0;
        for (auto& [key, index] : key_index)
            index = next++;
        const auto n = static_cast<Eigen::Index>(rows.size());
        Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(n, next);
        for (Eigen::Index row = 0; row < n; ++row)
            for (const auto& [key, coefficient] : rows[static_cast<size_t>(row)])
                dense(row, key_index.at(key)) = coefficient;
        Eigen::MatrixXd pivot_block = Eigen::MatrixXd::Zero(n, n);
        for (Eigen::Index col = 0; col < n; ++col) {
            const auto it = key_index.find(pivots[static_cast<size_t>(col)]);
            if (it != key_index.end())
                pivot_block.col(col) = dense.col(it->second);
        }
        Eigen::FullPivLU<Eigen::MatrixXd> lu(pivot_block);
        lu.setThreshold(1e-10);
        if (lu.rank() < n)
            throw SolverError(std::format(
                "RBE3 {}: its {} equations cannot be solved for the UM "
                "components (rank {}); choose UM components the element's "
                "equations determine",
                rbe.eid.value, n, lu.rank()));
        const Eigen::MatrixXd solved = lu.solve(dense);
        const Eigen::VectorXd solved_rhs = lu.solve(rhs);
        for (Eigen::Index row = 0; row < n; ++row) {
            std::map<DofKey, double> coefficients;
            for (const auto& [key, index] : key_index)
                coefficients[key] = solved(row, index);
            // The other pivots are zero in this row by construction.
            for (Eigen::Index other = 0; other < n; ++other)
                if (other != row)
                    coefficients.erase(pivots[static_cast<size_t>(other)]);
            const DofKey pivot = pivots[static_cast<size_t>(row)];
            const double tolerance = row_tolerance(coefficients);
            Mpc mpc;
            mpc.sid = MpcSetId{0};
            mpc.rhs = solved_rhs(row);
            mpc.terms.push_back({pivot.first, pivot.second, coefficients.at(pivot)});
            coefficients.erase(pivot);
            for (const auto& [key, coefficient] : coefficients)
                if (std::abs(coefficient) > tolerance)
                    mpc.terms.push_back({key.first, key.second, coefficient});
            out.push_back(std::move(mpc));
        }
        return;
    }

    for (size_t row = 0; row < retained.size(); ++row) {
        std::map<DofKey, double>& coefficients = rows[row];
        const double tolerance = row_tolerance(coefficients);
        Mpc mpc;
        mpc.sid = MpcSetId{0};
        mpc.rhs = rhs(static_cast<Eigen::Index>(row));

        auto preferred = coefficients.end();
        for (auto it = coefficients.begin(); it != coefficients.end(); ++it) {
            if (it->first.first != rbe.ref_node ||
                std::abs(it->second) <= tolerance)
                continue;
            if (preferred == coefficients.end() ||
                std::abs(it->second) > std::abs(preferred->second))
                preferred = it;
        }
        if (preferred == coefficients.end())
            throw SolverError(std::format(
                "RBE3 {} reduced equation {} has no reference-grid pivot",
                rbe.eid.value, row + 1));
        mpc.terms.push_back(
            {preferred->first.first, preferred->first.second, preferred->second});
        coefficients.erase(preferred);
        // Coupled rows can prefer the same reference pivot. Try the other
        // reference DOFs before any attachment DOF: node-ID ordering must not
        // reverse the dependency and leave large lever arms in the solve.
        for (const bool reference_first : {true, false})
            for (const auto& [key, coefficient] : coefficients)
                if ((key.first == rbe.ref_node) == reference_first &&
                    std::abs(coefficient) > tolerance)
                    mpc.terms.push_back({key.first, key.second, coefficient});
        out.push_back(std::move(mpc));
    }
}

} // namespace vibestran
