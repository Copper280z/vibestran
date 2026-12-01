// src/solver/modal.cpp
// Modal analysis pipeline (SOL 103).

#include "solver/modal.hpp"
#include "core/coord_sys.hpp"
#include "core/factor_ratio_check.hpp"
#include "core/logger.hpp"
#include "core/mpc_handler.hpp"
#include "io/system_dump.hpp"
#include "elements/element_factory.hpp"
#include "elements/rbe_constraints.hpp"
#include "assembly_parallel.hpp"
#include "solver/analysis_support.hpp"
#include "solver/eigensolver_backend.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <numbers>
#include <spdlog/spdlog.h>

namespace vibestran {

namespace {

/// NORM=MAX sets the largest independent component to one, in the frame it is
/// reported in. The reduced vector was scaled with basic components, which are
/// those of a grid without CD; a CD grid's own components can be larger, and its
/// dependent ones cannot be told apart from them, so all of them count. A model
/// with no CD grid is already normalized. Returns the divisor it applied.
[[nodiscard]] double renormalize_to_unit_max_in_grid_frames(
    const MpcHandler& mpc_handler, std::vector<NodeDisplacement>& shape) {
    const auto on_cd_grid = [](const NodeDisplacement& nd) { return nd.coord.value != 0; };
    if (std::ranges::none_of(shape, on_cd_grid))
        return 1.0;
    const DofMap& dof_map = mpc_handler.full_dof_map();
    double largest = 0.0;
    for (const NodeDisplacement& nd : shape) {
        for (int d = 0; d < 6; ++d) {
            if (!on_cd_grid(nd)) {
                const EqIndex eq = dof_map.eq_index(nd.node, d);
                if (eq == CONSTRAINED_DOF ||
                    mpc_handler.reduced_index(eq) == CONSTRAINED_DOF)
                    continue;
            }
            largest = std::max(largest, std::abs(nd.d[static_cast<size_t>(d)]));
        }
    }
    if (largest <= 1e-30)
        return 1.0;
    for (NodeDisplacement& nd : shape)
        for (double& value : nd.d)
            value /= largest;
    return largest;
}

/// A mode whose backward error passes this is not an eigenpair of the model. It finds garbage:
/// being relative to ||K||, it can't see a small error in a low mode. Healthy modes measure at
/// most 1.5e-9 on the validation decks and free plates to 80 kHz, and a 1% error in a chain's
/// first eigenvalue 2e-4.
constexpr double kEigenpairBackwardError = 1e-7;

/// The shift for the lowest modes, below zero so that K - sigma M is positive definite. Lanczos
/// finds each 1/(lambda - sigma) to about eps times the largest of them, so a mode loses about
/// eps (lambda - sigma)/(lambda_lowest - sigma) of its accuracy, which only a free body's
/// rigid-body modes make large. A |sigma| far above the modes wanted bunches them up instead,
/// and takes Lanczos more restarts. So this sits at about the lowest modes of a large structure,
/// from a median K_ii/M_ii, about the largest eigenvalue. Measured: tube decks need no more
/// restarts than with a shift of -1 from 1e-8 down (1e-6 takes 1.5x the time), and a free steel
/// plate's backward error at 50 kHz is 1e-9 against 4e-8. A model with no such row can take any
/// shift.
[[nodiscard]] double default_shift(const Eigen::SparseMatrix<double>& K,
                                   const Eigen::SparseMatrix<double>& M) {
    constexpr double kShiftFraction = 1e-10;
    const Eigen::VectorXd K_diagonal = K.diagonal();
    const Eigen::VectorXd M_diagonal = M.diagonal();
    std::vector<double> ratios;
    for (Eigen::Index i = 0; i < K_diagonal.size(); ++i)
        if (K_diagonal(i) > 0.0 && M_diagonal(i) > 0.0)
            ratios.push_back(K_diagonal(i) / M_diagonal(i));
    if (ratios.empty())
        return -1.0;
    const auto middle = ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2);
    std::ranges::nth_element(ratios, middle);
    return -kShiftFraction * *middle;
}

/// The largest absolute row sum of a symmetric matrix stored as its lower triangle.
[[nodiscard]] double symmetric_norm(const Eigen::SparseMatrix<double>& lower) {
    Eigen::VectorXd sums = Eigen::VectorXd::Zero(lower.rows());
    for (int col = 0; col < lower.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(lower, col); it; ++it) {
            sums(it.row()) += std::abs(it.value());
            if (it.row() != it.col())
                sums(it.col()) += std::abs(it.value());
        }
    }
    return sums.size() > 0 ? sums.maxCoeff() : 0.0;
}

/// The pivots of K over the massless rows, by row of K, or nothing when every row has mass.
///
/// This is where a modal solve can tell a singular model. A mechanism with no mass has no
/// frequency, and it is the only singularity K - sigma M can't absorb: x in the null space of
/// the massless block has K x = 0 and M x = 0 (K is semi-definite). The pivots of K - sigma M
/// don't show it. There D_i is about |sigma| m on any free row, so K_ii/D_i only measures K
/// against the shift, whatever K's null space holds.
[[nodiscard]] std::optional<PivotReport> massless_block_pivots(
    const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& M, Notices& notices) {
    const auto n = static_cast<int>(K.rows());
    std::vector<int> block_row(static_cast<std::size_t>(n), -1);
    {
        std::vector<char> massed(static_cast<std::size_t>(n), 0);
        for (const int row : massed_dof_indices(M))
            massed[static_cast<std::size_t>(row)] = 1;
        int count = 0;
        for (int row = 0; row < n; ++row)
            if (massed[static_cast<std::size_t>(row)] == 0)
                block_row[static_cast<std::size_t>(row)] = count++;
        if (count == 0)
            return std::nullopt;
    }
    std::vector<int> rows;
    for (int row = 0; row < n; ++row)
        if (block_row[static_cast<std::size_t>(row)] >= 0)
            rows.push_back(row);

    std::vector<Eigen::Triplet<double>> entries;
    for (int col = 0; col < K.outerSize(); ++col) {
        const int c = block_row[static_cast<std::size_t>(col)];
        if (c < 0)
            continue;
        for (Eigen::SparseMatrix<double>::InnerIterator it(K, col); it; ++it) {
            const int r = block_row[static_cast<std::size_t>(it.row())];
            if (r >= c)
                entries.emplace_back(r, c, it.value());
        }
    }
    const auto size = static_cast<Eigen::Index>(rows.size());
    Eigen::SparseMatrix<double> block(size, size);
    block.setFromTriplets(entries.begin(), entries.end());
    block.makeCompressed();

    LdltSolverBackend library;
    auto factor = library.factor(lower_csr(block));
    if (auto* e = std::get_if<Error>(&factor))
        throw SolverError(std::format("the massless block of K: {}", e->message));
    for (std::string& notice : library.notices().take())
        notices.add(std::move(notice));

    std::optional<PivotReport> pivots = std::get<std::unique_ptr<LinearFactor>>(factor)->pivot_report();
    if (pivots) {
        if (pivots->max_ratio_row >= 0)
            pivots->max_ratio_row = rows[static_cast<std::size_t>(pivots->max_ratio_row)];
        std::ranges::transform(pivots->held_rows, pivots->held_rows.begin(),
                               [&](int row) { return rows[static_cast<std::size_t>(row)]; });
    }
    return pivots;
}

[[nodiscard]] double frequency_of(double eigenvalue) {
    return std::sqrt(std::max(eigenvalue, 0.0)) / (2.0 * std::numbers::pi);
}

/// Checks the modes against the pivots of the factorization that found them, with none made for
/// the purpose. By Sylvester's law of inertia the congruence K - sigma M = L D L^T keeps the signs
/// of the eigenvalues, so D has as many negative pivots as the model has eigenvalues below sigma:
/// the Sturm count. The massless rows add only their own block's negative pivots, by Haynsworth's
/// inertia formula. It can't see above sigma: a mode Lanczos skipped there leaves only good
/// eigenpairs behind, and the default shift has every mode above it. Returns the line for the F06,
/// and reports a disagreement through `report`. negative_at_sigma: the count, where the solve could
/// see pivots. massless_negative: the negative pivots of K's massless block.
[[nodiscard]] std::string check_modes_below_shift(const Eigen::SparseMatrix<double>& M,
                                                  const std::vector<EigenPair>& pairs, double sigma,
                                                  std::optional<int> negative_at_sigma,
                                                  int massless_negative, double K_norm,
                                                  const std::function<void(std::string)>& report) {
    if (!negative_at_sigma)
        return "not checked, this solve gives no pivots of K - sigma M";
    // Already past the limit on the backward error.
    if (std::ranges::any_of(pairs, [](const EigenPair& pair) { return !std::isfinite(pair.eigenvalue); }))
        return "not checked, a mode is not finite";

    // How far a computed eigenvalue can be from the true one, so that a mode this close to sigma
    // can count on either side. With phi^T M phi = 1, rounding of K moves lambda by
    // eps ||K|| ||phi||^2, which is what rigid-body modes sit at.
    constexpr double kRoundingFactor = 1e3;
    constexpr double kRelativeWidth = 1e-6;
    const auto margin = [&](const EigenPair& pair) {
        const Eigen::VectorXd M_phi = M.selfadjointView<Eigen::Lower>() * pair.eigenvector;
        const double generalized_mass = pair.eigenvector.dot(M_phi);
        const double rounding = generalized_mass > 0.0
                                    ? kRoundingFactor * std::numeric_limits<double>::epsilon() * K_norm *
                                          pair.eigenvector.squaredNorm() / generalized_mass
                                    : 0.0;
        return std::max(kRelativeWidth * std::abs(pair.eigenvalue), rounding);
    };
    const auto reported_below = [&](double side) {
        return static_cast<int>(std::ranges::count_if(pairs, [&](const EigenPair& pair) {
            return pair.eigenvalue + side * margin(pair) < sigma;
        }));
    };
    const int below = *negative_at_sigma - massless_negative;
    const int reported = std::clamp(below, reported_below(1.0), reported_below(-1.0));
    const std::string modes = std::format("{} mode{}", below, below == 1 ? "" : "s");

    if (reported > below)
        report(std::format("the Sturm count finds {} below the shift of {:.6g} but {} were reported there: "
                           "{} of them {} of the model, a mode reported twice for one",
                           modes, sigma, reported, reported - below,
                           reported - below == 1 ? "is not a mode" : "are not modes"));
    // With no V1 these are to be the lowest modes. With one, the ND nearest it may leave some out.
    else if (sigma <= 0.0 && below > reported)
        report(std::format("the Sturm count finds {} below the shift of {:.6g} and {} reported there: "
                           "the lowest modes are missing from these results",
                           modes, sigma, reported));
    return std::format("{} below the shift of {:.6g}{}, {} reported; modes above it are not counted", modes,
                       sigma, sigma > 0.0 ? std::format(" ({:.6g} Hz)", frequency_of(sigma)) : "", reported);
}

} // namespace

ModalSolver::ModalSolver(std::unique_ptr<EigensolverBackend> backend)
    : backend_(std::move(backend)) {}

ModalSolverResults ModalSolver::solve(const Model& model) {
    model.validate();
    ModalSolverResults results;
    results.summary.solution = solution_section(model, "SOL 103 normal modes");
    results.summary.solver = solver_section(*backend_);
    for (const auto& sc : model.analysis.subcases) {
        results.subcases.push_back(solve_subcase(model, sc, results.summary));
        const std::string context = std::format("Subcase {}", sc.id);
        collect_fatals(results.summary, backend_->notices().take_fatals(), context);
        collect_notices(results.summary, backend_->notices().take(), context);
    }
    return results;
}

ModalSubCaseResults ModalSolver::solve_subcase(const Model& model,
                                               const SubCase& sc,
                                               SolveSummary& summary) {
    using Clock = std::chrono::steady_clock;
    using Ms    = std::chrono::duration<double, std::milli>;
    const auto t0 = Clock::now();

    // ── Find EIGRL ────────────────────────────────────────────────────────────
    auto eigrl_it = model.eigrls.find(sc.eigrl_id);
    if (eigrl_it == model.eigrls.end())
        throw SolverError(std::format(
            "[subcase {}] METHOD {} references unknown EIGRL",
            sc.id, sc.eigrl_id));
    const EigRL& eigrl = eigrl_it->second;

    // ── WTMASS ────────────────────────────────────────────────────────────────
    const double wtmass = model.param_real("WTMASS").value_or(1.0);

    // ── 1. DOF map ────────────────────────────────────────────────────────────
    const std::vector<Spc> spcs = analysis_spcs(model, sc);
    DofMap dof_map = build_dof_map(model, sc, spcs);
    const auto t1 = Clock::now();
    spdlog::debug("[modal sc {}] build_dof_map: {:.3f} ms  ({} free DOFs)",
                  sc.id, Ms(t1 - t0).count(), dof_map.num_free_dofs());

    // ── 2. MPC system ─────────────────────────────────────────────────────────
    MpcHandler mpc_handler;
    build_mpc_system(model, sc, spcs, dof_map, mpc_handler);
    const int n = mpc_handler.num_reduced();
    const auto t2 = Clock::now();
    spdlog::debug("[modal sc {}] build_mpc_system: {:.3f} ms  ({} reduced DOFs)",
                  sc.id, Ms(t2 - t1).count(), n);

    // ── 3. Assemble K and M ───────────────────────────────────────────────────
    SparseMatrixBuilder K_builder(n);
    SparseMatrixBuilder M_builder(n);

    assemble_stiffness(model, mpc_handler, K_builder);
    assemble_mass(model, mpc_handler, M_builder, wtmass);
    const auto t3 = Clock::now();
    spdlog::debug("[modal sc {}] assemble K+M: {:.3f} ms", sc.id, Ms(t3 - t2).count());

    // ── 4. Convert to Eigen::SparseMatrix ─────────────────────────────────────
    auto to_eigen = [](const SparseMatrixBuilder::CsrData& csr)
        -> Eigen::SparseMatrix<double>
    {
        using ESMR = Eigen::SparseMatrix<double, Eigen::RowMajor>;
        using ESM = Eigen::SparseMatrix<double>;

        Eigen::Map<const ESMR> mat_row(csr.n, csr.n, csr.nnz,
                                       csr.row_ptr.data(),
                                       csr.col_ind.data(),
                                       csr.values.data());
        ESM mat(mat_row);
        mat.makeCompressed();
        return mat;
    };

    auto K_csr = K_builder.build_csr();
    auto M_csr = M_builder.build_csr();
    if (!dump_prefix_.empty()) {
        write_matrix_market(system_dump_path(dump_prefix_, sc.id, "K.mtx"), K_csr);
        write_matrix_market(system_dump_path(dump_prefix_, sc.id, "M.mtx"), M_csr);
        write_dof_map(system_dump_path(dump_prefix_, sc.id, "dofs.txt"), model, mpc_handler);
        spdlog::info("[modal sc {}] wrote K, M and the DOF map to {}_sc{}_*", sc.id,
                     dump_prefix_, sc.id);
    }

    Eigen::SparseMatrix<double> K_eigen = to_eigen(K_csr);
    Eigen::SparseMatrix<double> M_eigen = to_eigen(M_csr);
    const auto t4 = Clock::now();
    spdlog::debug("[modal sc {}] build sparse matrices: {:.3f} ms  (K nnz={}, M nnz={})",
                  sc.id, Ms(t4 - t3).count(), K_csr.nnz, M_csr.nnz);

    // ── 5. Eigensolver ────────────────────────────────────────────────────────
    // σ = (2π·V1)² if V1 > 0, else below zero, which makes K - σM positive definite.
    const double sigma = (eigrl.v1 > 0.0)
        ? std::pow(2.0 * std::numbers::pi * eigrl.v1, 2.0)
        : default_shift(K_eigen, M_eigen);

    spdlog::debug("[modal sc {}] launching {} (nd={}, sigma={:.6g})",
                  sc.id, backend_->name(), eigrl.nd, sigma);

    const FactorRatioCheckPolicy factor_ratio_policy =
        build_factor_ratio_check_policy(
            model, std::format("[modal sc {}]", sc.id), "shift matrix");
    const FactorRatioCheckPolicy massless_policy = build_factor_ratio_check_policy(
        model, std::format("[modal sc {}]", sc.id), "massless block of K");
    // Where a mass block had a null space, K and M are solved along its axes.
    const std::optional<TurnedMass> turned = semi_definite_mass_axes(M_eigen);
    Eigen::SparseMatrix<double> K_turned;
    if (turned) {
        const Eigen::SparseMatrix<double> K_full = K_eigen.selfadjointView<Eigen::Lower>();
        const Eigen::SparseMatrix<double> K_all = turned->turn.transpose() * K_full * turned->turn;
        K_turned = K_all.triangularView<Eigen::Lower>();
    }
    const Eigen::SparseMatrix<double>& K_solved = turned ? K_turned : K_eigen;
    const Eigen::SparseMatrix<double>& M_solved = turned ? turned->mass : M_eigen;
    std::vector<EquationDof> dofs;
    const auto equation_name = [&](int row) {
        if (dofs.empty())
            dofs = reduced_equation_dofs(model, mpc_handler);
        const std::string unknown = equation_dof_name(dofs.at(static_cast<std::size_t>(row)));
        return turned && turned->turn.col(row).nonZeros() > 1
                   ? std::format("a mix of unknowns around {}", unknown)
                   : unknown;
    };

    std::vector<EigenPair> pairs;
    std::optional<PivotReport> massless_pivots;
    std::optional<PivotReport> shift_pivots;
    try {
        // Before the solve, which a singular block may stop: the fatal names what's wrong.
        massless_pivots = massless_block_pivots(K_solved, M_solved, backend_->notices());
        if (massless_pivots)
            report_pivots(*massless_pivots, massless_policy, equation_name, backend_->notices());
        pairs = backend_->solve(K_solved, M_solved, eigrl.nd, sigma, &factor_ratio_policy);
        if (turned)
            for (EigenPair& pair : pairs)
                pair.eigenvector = (turned->turn * pair.eigenvector).eval();
        shift_pivots = backend_->last_pivot_report();
    } catch (const SolverError& e) {
        // The other subcases are still solved, and this one's failure leads the F06.
        backend_->notices().add_fatal(e.what());
        summary.solution.add(std::format("Subcase {}", sc.id),
                             std::format("{} equation{}; EIGRL {}: no modes, see the fatal message",
                                         n, n == 1 ? "" : "s", sc.eigrl_id));
        ModalSubCaseResults failed;
        failed.id = sc.id;
        failed.label = sc.label;
        return failed;
    }
    const auto t5 = Clock::now();
    spdlog::debug("[modal sc {}] eigensolver: {:.3f} ms  ({} modes)",
                  sc.id, Ms(t5 - t4).count(), pairs.size());

    const bool massless_held = massless_pivots && !massless_pivots->held_rows.empty();
    const bool massless_singular =
        massless_held || (massless_pivots && massless_pivots->max_ratio > massless_policy.fatal_ratio);
    // A zero pivot of K - sigma M that the massless block doesn't explain is a shift on an
    // eigenvalue. Its K_ii/D_i says nothing, see massless_block_pivots.
    if (shift_pivots && !shift_pivots->held_rows.empty() && !massless_held) {
        shift_pivots->max_ratio = 0.0;
        shift_pivots->max_ratio_row = -1;
        report_pivots(*shift_pivots, factor_ratio_policy, equation_name, backend_->notices());
    }

    // The backward error ||K*φ - λM*φ|| / ((||K|| + |λ| ||M||) ||φ||), the size of the change to
    // K and M that makes this an exact eigenpair. ||K*φ - λM*φ|| / ||K*φ|| would not do: a
    // rigid-body mode has K*φ = 0.
    const double K_norm = symmetric_norm(K_eigen);
    const double M_norm = symmetric_norm(M_eigen);
    double max_backward_error = 0.0;
    const auto report_check = [&](std::string text) {
        if (factor_ratio_policy.fatal)
            backend_->notices().add_fatal(std::move(text));
        else
            backend_->notices().add(std::move(text));
    };
    for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
        const double lambda = pairs[i].eigenvalue;
        const Eigen::VectorXd Kphi =
            K_eigen.selfadjointView<Eigen::Lower>() * pairs[i].eigenvector;
        const Eigen::VectorXd Mphi =
            M_eigen.selfadjointView<Eigen::Lower>() * pairs[i].eigenvector;
        const Eigen::VectorXd res = Kphi - lambda * Mphi;
        const double backward_error =
            res.lpNorm<Eigen::Infinity>() /
            ((K_norm + std::abs(lambda) * M_norm) * pairs[i].eigenvector.lpNorm<Eigen::Infinity>());
        const double freq_hz = frequency_of(lambda);
        spdlog::info("[modal sc {}] mode {} ({:.4g} Hz): backward error {:.3e}",
                     sc.id, i + 1, freq_hz, backward_error);
        // NaN counts as past the limit.
        if (!(backward_error <= kEigenpairBackwardError))
            report_check(std::format(
                "mode {} ({:.4g} Hz) is not an eigenpair of the model: its backward error "
                "||K*phi - lambda*M*phi|| / ((||K|| + |lambda|*||M||)*||phi||) is {:.3e}, above {:.1e}",
                i + 1, freq_hz, backward_error, kEigenpairBackwardError));
        if (!std::isnan(max_backward_error))
            max_backward_error = std::isnan(backward_error)
                                     ? backward_error
                                     : std::max(max_backward_error, backward_error);
    }

    const std::string range = eigrl.v2 < 1e29
        ? std::format("{:.6g} to {:.6g} Hz", eigrl.v1, eigrl.v2)
        : std::format("above {:.6g} Hz", eigrl.v1);
    summary.solution.add(
        std::format("Subcase {}", sc.id),
        std::format("{} equation{}; EIGRL {} ({}, ND={}); {} {} found, "
                    "largest backward error {:.3e}; WTMASS={:.6g}",
                    n, n == 1 ? "" : "s", sc.eigrl_id, range, eigrl.nd, pairs.size(),
                    pairs.size() == 1 ? "mode" : "modes", max_backward_error, wtmass));
    // The count needs K's massless block to be sound: a mechanism's pivot there is rounding,
    // of either sign, and it already stopped the run.
    if (!pairs.empty()) {
        const std::string counted =
            massless_singular
                ? std::string("not checked, K is singular over the massless rows")
                : check_modes_below_shift(M_eigen, pairs, sigma,
                                          shift_pivots ? std::optional<int>(shift_pivots->negative_pivots)
                                                       : std::nullopt,
                                          massless_pivots ? massless_pivots->negative_pivots : 0, K_norm,
                                          report_check);
        spdlog::info("[modal sc {}] Sturm count: {}", sc.id, counted);
        summary.solution.add(std::format("Subcase {} Sturm count", sc.id), counted);
    }

    // ── 6. Build ModalSubCaseResults ──────────────────────────────────────────
    ModalSubCaseResults msc;
    msc.id          = sc.id;
    msc.label       = sc.label;
    // In SOL 103, DISPLACEMENT is an alias for EIGENVECTOR.
    // Map both disp_print and disp_plot → eigvec_print (F06 text output).
    // Map disp_plot → eigvec_plot (OP2 binary output).
    msc.eigvec_print = sc.eigvec_print || sc.disp_print || sc.disp_plot;
    msc.eigvec_plot  = sc.eigvec_plot  || sc.disp_plot;

    for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
        const EigenPair& ep = pairs[i];
        ModeResult mr;
        mr.mode_number      = i + 1;
        mr.eigenvalue       = ep.eigenvalue;
        mr.radians_per_sec  = std::sqrt(std::max(ep.eigenvalue, 0.0));
        mr.cycles_per_sec   = mr.radians_per_sec / (2.0 * std::numbers::pi);

        // Generalised mass φᵀ M φ of the shape as reported.
        const auto generalized_mass = [&](const Eigen::VectorXd& v) {
            return v.dot(M_eigen.selfadjointView<Eigen::Lower>() * v);
        };

        // Normalise if needed (Spectra mass-normalises, but apply NORM=MAX)
        Eigen::VectorXd phi = ep.eigenvector;
        if (eigrl.norm == EigRL::Norm::Max) {
            double max_abs = phi.cwiseAbs().maxCoeff();
            if (max_abs > 1e-30) phi /= max_abs;
            mr.shape = recover_mode_shape(model, mpc_handler, phi);
            const double divisor =
                renormalize_to_unit_max_in_grid_frames(mpc_handler, mr.shape);
            mr.gen_mass = generalized_mass(phi) / (divisor * divisor);
        } else {
            // Mass normalisation: φ / sqrt(φᵀMφ)
            const double unscaled = generalized_mass(phi);
            if (unscaled > 1e-30)
                phi /= std::sqrt(unscaled);
            mr.gen_mass = 1.0;
            mr.shape = recover_mode_shape(model, mpc_handler, phi);
        }
        msc.modes.push_back(std::move(mr));
    }

    const auto t6 = Clock::now();
    spdlog::debug("[modal sc {}] total: {:.3f} ms", sc.id, Ms(t6 - t0).count());

    return msc;
}

// ── DOF map (identical to LinearStaticSolver::build_dof_map) ─────────────────

DofMap ModalSolver::build_dof_map(const Model& model, const SubCase& sc,
                                  std::span<const Spc> spcs) {
    return build_analysis_dof_map(model, sc, spcs);
}

// ── MPC system (identical to LinearStaticSolver::build_mpc_system) ────────────

void ModalSolver::build_mpc_system(const Model& model, const SubCase& sc,
                                   std::span<const Spc> spcs, DofMap& dof_map,
                                   MpcHandler& mpc_handler) {
    build_analysis_mpc_system(model, sc, spcs, dof_map, mpc_handler,
                              /*use_spc_values=*/false);
}

// ── Assemble stiffness ────────────────────────────────────────────────────────

void ModalSolver::assemble_stiffness(const Model& model,
                                     const MpcHandler& mpc_handler,
                                     SparseMatrixBuilder& K_builder) {
    detail::assemble_element_matrix(
        model, mpc_handler, K_builder,
        [](const ElementBase& elem) { return elem.stiffness_matrix(); });
}

// ── Assemble mass ─────────────────────────────────────────────────────────────

void ModalSolver::assemble_mass(const Model& model,
                                const MpcHandler& mpc_handler,
                                SparseMatrixBuilder& M_builder,
                                double wtmass) {
    detail::assemble_element_matrix(
        model, mpc_handler, M_builder,
        [wtmass, &model](const ElementBase& elem) {
            LocalKe mass = element_mass_matrix(elem, model);
            if (wtmass != 1.0)
                mass *= wtmass;
            return mass;
        });
}

// ── Mode shape recovery ───────────────────────────────────────────────────────

std::vector<NodeDisplacement>
ModalSolver::recover_mode_shape(const Model& model,
                                const MpcHandler& mpc_handler,
                                const Eigen::VectorXd& phi_reduced) const {
    // Expand reduced → full (pre-MPC) DOFs
    const int n_full = mpc_handler.full_dof_map().num_free_dofs();
    std::vector<double> phi_full(static_cast<size_t>(n_full), 0.0);

    std::vector<double> phi_vec(static_cast<size_t>(phi_reduced.size()));
    for (int i = 0; i < phi_reduced.size(); ++i)
        phi_vec[static_cast<size_t>(i)] = phi_reduced(i);

    mpc_handler.recover_dependent_dofs(phi_full, phi_vec);

    const DofMap& dof_map = mpc_handler.full_dof_map();

    // Collect node IDs sorted for consistent output ordering
    std::vector<NodeId> sorted_nodes;
    sorted_nodes.reserve(model.nodes.size());
    for (const auto& [nid, _] : model.nodes)
        sorted_nodes.push_back(nid);
    std::sort(sorted_nodes.begin(), sorted_nodes.end());

    std::vector<NodeDisplacement> shape;
    shape.reserve(sorted_nodes.size());

    for (NodeId nid : sorted_nodes) {
        NodeDisplacement nd;
        nd.node = nid;
        nd.scalar = model.node(nid).scalar;
        for (int d = 0; d < 6; ++d) {
            EqIndex eq = dof_map.eq_index(nid, d);
            nd.d[d] = (eq != CONSTRAINED_DOF &&
                       eq < static_cast<int>(phi_full.size()))
                      ? phi_full[static_cast<size_t>(eq)]
                      : 0.0;
        }
        const CoordId cd = model.node(nid).cd;
        if (cd.value != 0) {
            nd.d = to_grid_frame(model, nid, nd.d);
            nd.coord = cd;
        }
        shape.push_back(nd);
    }
    return shape;
}

} // namespace vibestran
