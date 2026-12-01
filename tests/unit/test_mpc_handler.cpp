// tests/unit/test_mpc_handler.cpp
// Unit tests for MpcHandler: master-slave elimination.

#include "core/dof_map.hpp"
#include "core/mpc_handler.hpp"
#include "core/model.hpp"
#include "core/sparse_matrix.hpp"
#include "elements/rbe_constraints.hpp"
#include "io/bdf_parser.hpp"
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <unordered_map>
#include <map>
#include <cmath>
#include <algorithm>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

using namespace vibestran;

// ── Helper: build a minimal model with n nodes (all shell) ───────────────────
static Model make_model_n_nodes(int n) {
    Model m;
    for (int i = 1; i <= n; ++i) {
        GridPoint gp;
        gp.id = NodeId{i};
        gp.position = Vec3{static_cast<double>(i), 0, 0};
        m.nodes[gp.id] = gp;
    }
    return m;
}

// Build a DofMap for n nodes, all 6 DOFs free, no SPCs
static DofMap make_full_dof_map(const Model& model) {
    DofMap dm;
    dm.build(model.nodes, 6);
    return dm;
}

// ── Test 1: Simple pair constraint u1 + u2 = 0 ───────────────────────────────
// Two nodes, only DOF 1 (T1) active. MPC: u_node1_T1 + u_node2_T1 = 0.
// After elimination: 1 free DOF instead of 2.
TEST(MpcHandler, SimplePairConstraint) {
    Model model = make_model_n_nodes(2);
    DofMap dof_map = make_full_dof_map(model);

    // Constrain all except T1 on both nodes (simulate solid-only, minimal test)
    {
        std::vector<std::pair<NodeId, int>> rot_cons;
        for (int n = 1; n <= 2; ++n)
            for (int d = 1; d < 6; ++d)  // constrain DOFs 1-5 (leave DOF 0 = T1 free)
                rot_cons.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(rot_cons);
    }
    // Now 2 free DOFs: node1 T1 (eq 0) and node2 T1 (eq 1)
    ASSERT_EQ(dof_map.num_free_dofs(), 2);

    // MPC: 1*u[node1,T1] + 1*u[node2,T1] = 0
    Mpc mpc;
    mpc.sid = MpcSetId{1};
    mpc.terms = {
        {NodeId{1}, 1, 1.0},
        {NodeId{2}, 1, 1.0},
    };

    MpcHandler handler;
    std::vector<const Mpc*> mpc_ptrs = {&mpc};
    handler.build(mpc_ptrs, dof_map);

    // After elimination: 1 free DOF
    EXPECT_EQ(handler.num_reduced(), 1);
    // One elimination recorded
    EXPECT_TRUE(handler.has_constraints());
}

// ── Test 2: Rigid translation constraint u_dep - u_ind = 0 ───────────────────
// Two spring bars in series via MPC. Both nodes free in T1.
// MPC: u[node1,T1] - u[node2,T1] = 0 → both nodes move together.
// Apply force at node2 T1 = 1000 N. Result: u = F / (2*k) (two springs in parallel).
// Actually: with MPC u1 = u2, the spring between (fixed end and node1) plus spring
// between (node1 and node2) with no direct connection acts differently.
// Simpler: verify K transformation gives correct result.
TEST(MpcHandler, RigidTranslationConstraint) {
    // Two nodes: node 1 (T1 constrained by SPC → eq = CONSTRAINED_DOF after SPC)
    // Actually, let's do it differently: use a spring-like test.
    // 3 nodes, 1 DOF each (T1 only).
    // Node 1: fixed by SPC.
    // Node 2: free.
    // Node 3: free, MPC: u3 = u2 (rigid connection).
    // Spring 1-2 with k=1, spring 2-3 with k=1.
    // Apply F=1 at node3 → should give u2=u3=2/3? Actually with MPC u3=u2:
    // K_red = K transformed. Let me just verify the handler reduces DOF count.

    Model model = make_model_n_nodes(3);
    DofMap dof_map = make_full_dof_map(model);

    // Constrain all except T1
    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 3; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }
    // SPC: fix node1 T1
    dof_map.constrain(NodeId{1}, 0);
    // Now 2 free DOFs: node2 T1 (eq 0), node3 T1 (eq 1)
    ASSERT_EQ(dof_map.num_free_dofs(), 2);

    // MPC: u[node3,T1] - u[node2,T1] = 0
    Mpc mpc;
    mpc.sid = MpcSetId{1};
    mpc.terms = {
        {NodeId{3}, 1, 1.0},
        {NodeId{2}, 1, -1.0},
    };

    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&mpc};
    handler.build(ptrs, dof_map);

    // After MPC elimination: 1 reduced DOF
    EXPECT_EQ(handler.num_reduced(), 1);

    // Verify that the pre-MPC eq for node2 is in the handler
    EqIndex eq2 = handler.full_dof_map().eq_index(NodeId{2}, 0);
    EqIndex eq3 = handler.full_dof_map().eq_index(NodeId{3}, 0);
    EXPECT_NE(eq2, CONSTRAINED_DOF);
    EXPECT_NE(eq3, CONSTRAINED_DOF);
    // One of eq2, eq3 should map to reduced (the independent one)
    EqIndex r2 = handler.reduced_index(eq2);
    EqIndex r3 = handler.reduced_index(eq3);
    // One should be 0 (independent), one CONSTRAINED_DOF (dependent)
    EXPECT_TRUE((r2 == 0 && r3 == CONSTRAINED_DOF) ||
                (r3 == 0 && r2 == CONSTRAINED_DOF));
}

// ── reduced_equations: the rows an element's matrix reaches ─────────────────
// Assembly by windows of rows skips an element in a window none of its equations is
// in, so reduced_equations() must name every equation apply_to_stiffness() hands the
// builder: one left out would leave that row without the element's stiffness. Six
// nodes with T1 only; node 1 fixed, u6 = u2 + 2 u3, u5 = u4.
TEST(MpcHandler, ReducedEquationsAreTheOnesStiffnessIsAssembledTo) {
    Model model = make_model_n_nodes(6);
    DofMap dof_map = make_full_dof_map(model);
    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 6; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }
    dof_map.constrain(NodeId{1}, 0);
    Mpc first, second;
    first.sid = second.sid = MpcSetId{1};
    first.terms = {{NodeId{6}, 1, 1.0}, {NodeId{2}, 1, -1.0}, {NodeId{3}, 1, -2.0}};
    second.terms = {{NodeId{5}, 1, 1.0}, {NodeId{4}, 1, -1.0}};
    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&first, &second};
    handler.build(ptrs, dof_map);
    ASSERT_EQ(handler.num_reduced(), 3);

    const auto eq = [&](int node) { return handler.full_dof_map().eq_index(NodeId{node}, 0); };
    // The rows and columns of what an element with these nodes assembles, from a
    // matrix with no zero and no cancellation in T' Ke T.
    const auto assembled = [&](const std::vector<int>& nodes) {
        std::vector<EqIndex> gdofs(nodes.size());
        std::ranges::transform(nodes, gdofs.begin(), eq);
        const auto n = gdofs.size();
        std::vector<double> ke(n * n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) ke[i * n + j] = (i == j ? 10.0 * double(n) : 1.0) + 0.25 * double(i + j);
        SparseMatrixBuilder builder(handler.num_reduced());
        handler.apply_to_stiffness(gdofs, ke, builder);
        std::vector<EqIndex> reached;
        for (const Triplet& t : builder.triplets()) {
            reached.push_back(t.row);
            reached.push_back(t.col);
        }
        std::ranges::sort(reached);
        reached.erase(std::unique(reached.begin(), reached.end()), reached.end());
        std::vector<EqIndex> named;
        handler.reduced_equations(gdofs, named);
        std::ranges::sort(named);
        return std::pair{reached, named};
    };

    // No dependent DOF: its own equations, and none for the fixed node.
    {
        const auto [reached, named] = assembled({1, 2, 3});
        EXPECT_EQ(reached.size(), 2u);
        EXPECT_EQ(named, reached);
    }
    // A dependent DOF brings in the independents of its constraint, which need not be
    // the element's own: node 6 reaches the equations of nodes 2 and 3.
    {
        const auto [reached, named] = assembled({4, 6});
        EXPECT_EQ(reached.size(), 3u);
        EXPECT_EQ(named, reached);
    }
    // A dependent DOF beside its own independent: one equation, named once.
    {
        const auto [reached, named] = assembled({5, 4});
        EXPECT_EQ(reached.size(), 1u);
        EXPECT_EQ(named, reached);
    }
    // A degenerate element with a node twice assembles (i, j) and (j, i) to the same
    // row, so its equation is named once for each: the bound on a row's triplets
    // counts them.
    {
        std::vector<EqIndex> named;
        const std::vector<EqIndex> gdofs{eq(2), eq(3), eq(2), eq(1)};
        handler.reduced_equations(gdofs, named);
        EXPECT_EQ(named.size(), 3u);
        EXPECT_EQ(std::ranges::count(named, handler.reduced_index(eq(2))), 2);
    }
}

// ── Test 3: Multi-term constraint u1 + 2*u2 + 3*u3 = 0 ──────────────────────
TEST(MpcHandler, MultiTermConstraint) {
    Model model = make_model_n_nodes(3);
    DofMap dof_map = make_full_dof_map(model);

    // Keep only T1 for each node
    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 3; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }
    ASSERT_EQ(dof_map.num_free_dofs(), 3);

    // MPC: 1*u1 + 2*u2 + 3*u3 = 0
    // Nastran defines the first term (node1) as dependent.
    Mpc mpc;
    mpc.sid = MpcSetId{1};
    mpc.terms = {
        {NodeId{1}, 1, 1.0},
        {NodeId{2}, 1, 2.0},
        {NodeId{3}, 1, 3.0},
    };

    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&mpc};
    handler.build(ptrs, dof_map);

    EXPECT_EQ(handler.num_reduced(), 2);
    EXPECT_TRUE(handler.has_constraints());

    // Verify elimination: u1 = -2*u2 - 3*u3.
    EqIndex eq1 = handler.full_dof_map().eq_index(NodeId{1}, 0);
    EXPECT_EQ(handler.reduced_index(eq1), CONSTRAINED_DOF);
}

// ── Test 4: Recover dependent DOFs after mock solve ──────────────────────────
TEST(MpcHandler, RecoverDependentDofs) {
    // MPC: u1 + u2 = 0 → u2 = -u1
    Model model = make_model_n_nodes(2);
    DofMap dof_map = make_full_dof_map(model);
    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 2; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }

    Mpc mpc;
    mpc.sid = MpcSetId{1};
    mpc.terms = {
        {NodeId{1}, 1, 1.0},
        {NodeId{2}, 1, 1.0},
    };

    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&mpc};
    handler.build(ptrs, dof_map);
    ASSERT_EQ(handler.num_reduced(), 1);

    // Mock solution: the independent DOF has value 5.0
    std::vector<double> u_reduced = {5.0};
    int n_full = handler.full_dof_map().num_free_dofs();
    std::vector<double> u_full(static_cast<size_t>(n_full), 0.0);
    handler.recover_dependent_dofs(u_full, u_reduced);

    // Verify: one DOF = 5.0 (independent), other = -5.0 (dependent)
    EXPECT_NEAR(std::abs(u_full[0]) + std::abs(u_full[1]), 10.0, 1e-10);
    EXPECT_NEAR(u_full[0] + u_full[1], 0.0, 1e-10); // MPC satisfied
}

// ── Test 5: SPC and MPC on different DOFs ─────────────────────────────────────
TEST(MpcHandler, SpcAndMpcNoOverlap) {
    // 3 nodes. Node1 T1 SPC'd. Node2 T1 and Node3 T1 connected by MPC.
    // Total free before MPC: 2. After MPC: 1.
    Model model = make_model_n_nodes(3);
    DofMap dof_map = make_full_dof_map(model);

    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 3; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }
    dof_map.constrain(NodeId{1}, 0); // SPC on node1 T1
    ASSERT_EQ(dof_map.num_free_dofs(), 2); // node2 T1 and node3 T1

    Mpc mpc;
    mpc.sid = MpcSetId{1};
    mpc.terms = {
        {NodeId{2}, 1, 1.0},
        {NodeId{3}, 1, -1.0},
    };

    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&mpc};
    handler.build(ptrs, dof_map);

    EXPECT_EQ(handler.num_reduced(), 1);
}

// ── Test 6: Redundant circular equation ───────────────────────────────────────
TEST(MpcHandler, RedundantCircularEquationIsIgnored) {
    // MPC 1: u1 = u2
    // MPC 2: u2 = u1  (circular!)
    // → both u1 and u2 would be dependent on each other.
    Model model = make_model_n_nodes(2);
    DofMap dof_map = make_full_dof_map(model);

    {
        std::vector<std::pair<NodeId, int>> c;
        for (int n = 1; n <= 2; ++n)
            for (int d = 1; d < 6; ++d)
                c.emplace_back(NodeId{n}, d);
        dof_map.constrain_batch(c);
    }

    Mpc mpc1, mpc2;
    mpc1.sid = MpcSetId{1};
    mpc1.terms = {{NodeId{1}, 1, 1.0}, {NodeId{2}, 1, -1.0}};

    mpc2.sid = MpcSetId{1};
    mpc2.terms = {{NodeId{2}, 1, 1.0}, {NodeId{1}, 1, -1.0}};

    MpcHandler handler;
    std::vector<const Mpc*> ptrs = {&mpc1, &mpc2};
    handler.build(ptrs, dof_map);
    ASSERT_EQ(handler.num_reduced(), 1);
    std::vector<double> full(2, 0.0);
    handler.recover_dependent_dofs(full, {3.0});
    EXPECT_DOUBLE_EQ(full[0], 3.0);
    EXPECT_DOUBLE_EQ(full[1], 3.0);
}

// ── Test 7: BdfParser MPC multi-line card ────────────────────────────────────
TEST(MpcHandler, BdfParser_MPC_MultiLine) {
    const std::string bdf = R"(
BEGIN BULK
MPC,    1,  101, 1, 1.0,  102, 1, -0.5,  103, 1,
+,                                          -0.5
ENDDATA
)";
    Model model = BdfParser::parse_string(bdf);
    ASSERT_EQ(model.mpcs.size(), 1u);
    const Mpc& mpc = model.mpcs[0];
    EXPECT_EQ(mpc.sid.value, 1);
    // Terms: (101,1,1.0), (102,1,-0.5), (103,1,-0.5)
    ASSERT_EQ(mpc.terms.size(), 3u);
    EXPECT_EQ(mpc.terms[0].node.value, 101);
    EXPECT_NEAR(mpc.terms[0].coeff, 1.0, 1e-12);
    EXPECT_EQ(mpc.terms[1].node.value, 102);
    EXPECT_NEAR(mpc.terms[1].coeff, -0.5, 1e-12);
    EXPECT_EQ(mpc.terms[2].node.value, 103);
    EXPECT_NEAR(mpc.terms[2].coeff, -0.5, 1e-12);
}

TEST(MpcHandler, BdfParserFixedFieldMpcContinuation) {
    const std::string bdf = R"(
BEGIN BULK
MPC            1      28       1  -1.0+0      24       1   2.5-1        +
+                      4       1   2.5-1      25       1   2.5-1        +
+                     27       1   2.5-1
ENDDATA
)";
    const Model model = BdfParser::parse_string(bdf);
    ASSERT_EQ(model.mpcs.size(), 1u);
    ASSERT_EQ(model.mpcs[0].terms.size(), 5u);
    EXPECT_EQ(model.mpcs[0].terms[2].node.value, 4);
    EXPECT_EQ(model.mpcs[0].terms[4].node.value, 27);
}

TEST(MpcHandler, ChainedConstraintsAreSubstituted) {
    Model model = make_model_n_nodes(3);
    DofMap dof_map = make_full_dof_map(model);
    std::vector<std::pair<NodeId, int>> constrained;
    for (int node = 1; node <= 3; ++node)
        for (int dof = 1; dof < 6; ++dof)
            constrained.emplace_back(NodeId{node}, dof);
    dof_map.constrain_batch(constrained);

    Mpc mpc1, mpc2;
    mpc1.terms = {{NodeId{1}, 1, 1.0}, {NodeId{2}, 1, -1.0}};
    mpc2.terms = {{NodeId{2}, 1, 1.0}, {NodeId{3}, 1, -2.0}};
    std::vector<const Mpc*> ptrs{&mpc1, &mpc2};
    MpcHandler handler;
    handler.build(ptrs, dof_map);

    ASSERT_EQ(handler.num_reduced(), 1);
    std::vector<double> full(3, 0.0);
    handler.recover_dependent_dofs(full, {4.0});
    EXPECT_DOUBLE_EQ(full[2], 4.0);
    EXPECT_DOUBLE_EQ(full[1], 8.0);
    EXPECT_DOUBLE_EQ(full[0], 8.0);
}

TEST(MpcHandler, SharedPreferredDependentUsesAnotherPivot) {
    Model model = make_model_n_nodes(3);
    DofMap dof_map = make_full_dof_map(model);
    std::vector<std::pair<NodeId, int>> constrained;
    for (int node = 1; node <= 3; ++node)
        for (int dof = 1; dof < 6; ++dof)
            constrained.emplace_back(NodeId{node}, dof);
    dof_map.constrain_batch(constrained);

    Mpc first, second;
    first.terms = {{NodeId{1}, 1, 1.0}, {NodeId{2}, 1, -1.0}};
    second.terms = {{NodeId{1}, 1, 1.0}, {NodeId{3}, 1, -1.0}};
    std::vector<const Mpc*> ptrs{&first, &second};
    MpcHandler handler;
    handler.build(ptrs, dof_map);

    ASSERT_EQ(handler.num_reduced(), 1);
    std::vector<double> full(3, 0.0);
    handler.recover_dependent_dofs(full, {7.0});
    EXPECT_DOUBLE_EQ(full[0], 7.0);
    EXPECT_DOUBLE_EQ(full[1], 7.0);
    EXPECT_DOUBLE_EQ(full[2], 7.0);
}

TEST(MpcHandler, CoupledFullRankDependenciesUsePivotedSolve) {
    Model model = make_model_n_nodes(4);
    DofMap dof_map = make_full_dof_map(model);
    std::vector<std::pair<NodeId, int>> constrained;
    for (int node = 1; node <= 4; ++node)
        for (int dof = 1; dof < 6; ++dof)
            constrained.emplace_back(NodeId{node}, dof);
    dof_map.constrain_batch(constrained);

    Mpc first, second;
    first.terms = {{NodeId{1}, 1, 1.0}, {NodeId{2}, 1, -1.0},
                   {NodeId{3}, 1, -1.0}};
    second.terms = {{NodeId{1}, 1, 1.0}, {NodeId{2}, 1, 1.0},
                    {NodeId{4}, 1, -1.0}};
    std::vector<const Mpc*> ptrs{&first, &second};
    MpcHandler handler;
    handler.build(ptrs, dof_map);

    ASSERT_EQ(handler.num_reduced(), 2);
    std::vector<double> full(4, 0.0);
    handler.recover_dependent_dofs(full, {2.0, 6.0});
    EXPECT_DOUBLE_EQ(full[0], 4.0);
    EXPECT_DOUBLE_EQ(full[1], 2.0);
    EXPECT_DOUBLE_EQ(full[2], 2.0);
    EXPECT_DOUBLE_EQ(full[3], 6.0);
}

// n nodes whose only free DOF is T1, so node k is equation k - 1.
static DofMap axial_dof_map(const Model& model, int n) {
    DofMap dof_map = make_full_dof_map(model);
    std::vector<std::pair<NodeId, int>> constrained;
    constrained.reserve(static_cast<std::size_t>(n) * 5);
    for (int node = 1; node <= n; ++node)
        for (int dof = 1; dof < 6; ++dof)
            constrained.emplace_back(NodeId{node}, dof);
    dof_map.constrain_batch(constrained);
    return dof_map;
}

static Mpc axial_difference(int a, int b, double rhs = 0.0) {
    Mpc mpc;
    mpc.terms = {{NodeId{a}, 1, 1.0}, {NodeId{b}, 1, -1.0}};
    mpc.rhs = rhs;
    return mpc;
}

static std::vector<const Mpc*> pointers_to(const std::vector<Mpc>& mpcs) {
    std::vector<const Mpc*> out(mpcs.size());
    std::ranges::transform(mpcs, out.begin(), [](const Mpc& mpc) { return &mpc; });
    return out;
}

// The closing equation of a ring is a combination of all the others, and of no fewer,
// so its dependence can only be seen through the whole block. Other rows are around it.
TEST(MpcHandler, RingOfEquationsIsJudgedThroughItsWholeBlock) {
    const int n = 7;
    const auto build = [&](double closing_rhs) {
        Model model = make_model_n_nodes(n);
        DofMap dof_map = axial_dof_map(model, n);
        std::vector<Mpc> mpcs{axial_difference(6, 7), axial_difference(1, 2, 1.0), axial_difference(2, 3, 2.0),
                              axial_difference(3, 4, 3.0), axial_difference(4, 5, 4.0),
                              axial_difference(5, 1, closing_rhs)};
        const std::vector<const Mpc*> ptrs = pointers_to(mpcs);
        MpcHandler handler;
        handler.build(ptrs, dof_map);
        return handler;
    };

    const MpcHandler handler = build(-10.0);
    ASSERT_EQ(handler.num_reduced(), 2);
    std::vector<double> full(n, 0.0);
    handler.recover_dependent_dofs(full, {3.0, 5.0});
    const std::vector<double> expected{13.0, 12.0, 10.0, 7.0, 3.0, 5.0, 5.0};
    for (int i = 0; i < n; ++i) EXPECT_NEAR(full[static_cast<std::size_t>(i)], expected[static_cast<std::size_t>(i)], 1e-13) << i;

    EXPECT_THROW(build(-9.0), SolverError);
}

// A pivot depends on its own equations. A stiff row with nothing in common used to
// raise the rank threshold above them, which moved the dependent to the wrong term.
TEST(MpcHandler, UnrelatedRowsDoNotChangeWhichTermIsDependent) {
    const int n = 5;
    Model model = make_model_n_nodes(n);
    DofMap dof_map = axial_dof_map(model, n);
    Mpc stiff;
    stiff.terms = {{NodeId{3}, 1, 1e13}, {NodeId{4}, 1, -1.0}};
    const Mpc through = axial_difference(5, 1);
    const Mpc chained = axial_difference(1, 2);
    std::vector<const Mpc*> ptrs{&stiff, &through, &chained};
    MpcHandler handler;
    handler.build(ptrs, dof_map);

    ASSERT_EQ(handler.num_reduced(), 2);
    EXPECT_EQ(handler.reduced_index(0), CONSTRAINED_DOF) << "the first term of its equation is the dependent";
    EXPECT_NE(handler.reduced_index(1), CONSTRAINED_DOF);
    std::vector<double> full(n, 0.0);
    handler.recover_dependent_dofs(full, {2.0, 1e13});
    EXPECT_DOUBLE_EQ(full[0], 2.0);
    EXPECT_DOUBLE_EQ(full[4], 2.0);
    EXPECT_DOUBLE_EQ(full[2], 1.0);
}

// Thousands of chained pairs, as a deck of many small rigid elements has. A check on
// the whole pivot matrix is quartic in the rows, and doesn't finish here.
TEST(MpcHandler, SeparateChainsOfManyElementsAreEachTheirOwnBlock) {
    const int triples = 3000, n = 3 * triples;
    Model model = make_model_n_nodes(n);
    DofMap dof_map = axial_dof_map(model, n);
    std::vector<Mpc> mpcs;
    mpcs.reserve(2 * static_cast<std::size_t>(triples));
    for (int t = 0; t < triples; ++t) {
        mpcs.push_back(axial_difference(3 * t + 1, 3 * t + 2));
        mpcs.push_back(axial_difference(3 * t + 2, 3 * t + 3));
    }
    const std::vector<const Mpc*> ptrs = pointers_to(mpcs);
    MpcHandler handler;
    handler.build(ptrs, dof_map);

    ASSERT_EQ(handler.num_reduced(), triples);
    std::vector<double> reduced(static_cast<std::size_t>(triples));
    for (int t = 0; t < triples; ++t) reduced[static_cast<std::size_t>(t)] = t + 0.5;
    std::vector<double> full(static_cast<std::size_t>(n), 0.0);
    handler.recover_dependent_dofs(full, reduced);
    for (int i = 0; i < n; ++i) ASSERT_DOUBLE_EQ(full[static_cast<std::size_t>(i)], i / 3 + 0.5) << i;
}

TEST(MpcHandler, InconsistentDuplicateAffineEquationIsRejected) {
    Model model = make_model_n_nodes(1);
    DofMap dof_map = make_full_dof_map(model);
    for (int dof = 1; dof < 6; ++dof)
        dof_map.constrain(NodeId{1}, dof);

    Mpc first, second;
    first.terms = {{NodeId{1}, 1, 1.0}};
    first.rhs = 1.0;
    second.terms = {{NodeId{1}, 1, 1.0}};
    second.rhs = 0.0;
    std::vector<const Mpc*> ptrs{&first, &second};
    MpcHandler handler;
    EXPECT_THROW(handler.build(ptrs, dof_map), SolverError);
}

TEST(MpcHandler, AffineConstraintRecoveryAndLoad) {
    Model model = make_model_n_nodes(2);
    DofMap dof_map = make_full_dof_map(model);
    std::vector<std::pair<NodeId, int>> constrained;
    for (int node = 1; node <= 2; ++node)
        for (int dof = 1; dof < 6; ++dof)
            constrained.emplace_back(NodeId{node}, dof);
    dof_map.constrain_batch(constrained);

    Mpc prescribed;
    prescribed.terms = {{NodeId{1}, 1, 1.0}};
    prescribed.rhs = 2.0;
    MpcHandler handler;
    std::vector<const Mpc*> ptrs{&prescribed};
    handler.build(ptrs, dof_map);

    const EqIndex eq1 = handler.full_dof_map().eq_index(NodeId{1}, 0);
    const EqIndex eq2 = handler.full_dof_map().eq_index(NodeId{2}, 0);
    const std::array<EqIndex, 2> gdofs{eq1, eq2};
    const std::array<double, 4> stiffness{1.0, -1.0, -1.0, 1.0};
    std::vector<double> force(1, 0.0);
    handler.apply_prescribed_displacement_load(gdofs, stiffness, force);
    EXPECT_DOUBLE_EQ(force[0], 2.0);

    std::vector<double> full(2, 0.0);
    handler.recover_dependent_dofs(full, {2.0});
    EXPECT_DOUBLE_EQ(full[0], 2.0);
    EXPECT_DOUBLE_EQ(full[1], 2.0);
}

// ── Test 8: BdfParser MPCADD merges sets ─────────────────────────────────────
TEST(MpcHandler, BdfParser_MPCADD) {
    const std::string bdf = R"(
BEGIN BULK
MPC,   10,  1, 1, 1.0,  2, 1, -1.0
MPC,   20,  3, 1, 1.0,  4, 1, -1.0
MPCADD, 99,  10,  20
ENDDATA
)";
    Model model = BdfParser::parse_string(bdf);
    // After MPCADD, set 99 should contain 2 MPCs (merged from sets 10 and 20)
    auto v = model.mpcs_for_set(MpcSetId{99});
    EXPECT_EQ(v.size(), 2u);
}

TEST(Rbe3Expansion, TranslationalWeightsProduceAverage) {
    Model model = make_model_n_nodes(3);
    model.nodes.at(NodeId{1}).position = Vec3{0.0, 0.0, 0.0};
    model.nodes.at(NodeId{2}).position = Vec3{-1.0, 0.0, 0.0};
    model.nodes.at(NodeId{3}).position = Vec3{1.0, 0.0, 0.0};
    Rbe3 rbe;
    rbe.eid = ElementId{10};
    rbe.ref_node = NodeId{1};
    rbe.refc = DofSet::from_nastran_string("1");
    rbe.weight_groups.push_back(
        {1.0, DofSet::from_nastran_string("1"), {NodeId{2}, NodeId{3}}});

    std::vector<Mpc> equations;
    expand_rbe3(rbe, model, equations);
    ASSERT_EQ(equations.size(), 1u);
    ASSERT_EQ(equations[0].terms.size(), 3u);
    EXPECT_EQ(equations[0].terms[0].node, NodeId{1});
    EXPECT_NEAR(equations[0].terms[0].coeff, 2.0, 1e-12);
    EXPECT_NEAR(equations[0].terms[1].coeff, -1.0, 1e-12);
    EXPECT_NEAR(equations[0].terms[2].coeff, -1.0, 1e-12);
}

TEST(Rbe3Expansion, TranslationsDetermineReferenceRotation) {
    Model model = make_model_n_nodes(3);
    model.nodes.at(NodeId{1}).position = Vec3{0.0, 0.0, 0.0};
    model.nodes.at(NodeId{2}).position = Vec3{0.0, 1.0, 0.0};
    model.nodes.at(NodeId{3}).position = Vec3{0.0, -1.0, 0.0};
    Rbe3 rbe;
    rbe.eid = ElementId{11};
    rbe.ref_node = NodeId{1};
    rbe.refc = DofSet::from_nastran_string("6");
    rbe.weight_groups.push_back(
        {1.0, DofSet::from_nastran_string("1"), {NodeId{2}, NodeId{3}}});

    std::vector<Mpc> equations;
    expand_rbe3(rbe, model, equations);
    ASSERT_EQ(equations.size(), 1u);
    ASSERT_EQ(equations[0].terms.size(), 3u);
    EXPECT_EQ(equations[0].terms[0].node, NodeId{1});
    EXPECT_EQ(equations[0].terms[0].dof, 6);
    EXPECT_NEAR(equations[0].terms[0].coeff, 2.0, 1e-12);
    EXPECT_NEAR(equations[0].terms[1].coeff, 1.0, 1e-12);
    EXPECT_NEAR(equations[0].terms[2].coeff, -1.0, 1e-12);
}

namespace {
// Four grids at the corners of a 2 x 2 square, grid 2 with a displacement
// frame turned 30 degrees about z, and an RBE3 reference grid off the
// square's center, its six components fitted to the corners' translations.
Model rbe3_square(const std::string &um) {
    const Model model = BdfParser::parse_string(R"(BEGIN BULK
CORD2R,7,,0.,0.,0.,0.,0.,1.,+
+,.8660254037844387,.5,0.
GRID,1,,0.,0.,0.
GRID,2,,2.,0.,0.,7
GRID,3,,2.,2.,0.
GRID,4,,0.,2.,0.
GRID,10,,.5,.7,1.
RBE3,1,,10,123456,1.,123,1,3,2.,123,+
+,2,4)" + um + "\nENDDATA\n");
    return model;
}

using Key = std::pair<int, int>;
Eigen::MatrixXd dense_rows(const std::vector<Mpc> &rows, const std::map<Key, int> &columns) {
    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(rows.size()),
                                                  static_cast<Eigen::Index>(columns.size()));
    for (size_t r = 0; r < rows.size(); ++r)
        for (const MpcTerm &term : rows[r].terms)
            dense(static_cast<Eigen::Index>(r), columns.at({term.node.value, term.dof})) +=
                term.coeff;
    return dense;
}
} // namespace

TEST(Rbe3Expansion, UmSolvesTheSameEquationsForTheUmComponents) {
    std::vector<Mpc> plain, um;
    const Model without_um = rbe3_square("");
    expand_rbe3(without_um.rbe3s.at(0), without_um, plain);
    const Model with_um = rbe3_square(",+\n+,UM,1,123,2,23,4,3");
    expand_rbe3(with_um.rbe3s.at(0), with_um, um);
    ASSERT_EQ(plain.size(), 6u);
    ASSERT_EQ(um.size(), 6u);

    // Each row's first term is its UM component, with coefficient 1, and no
    // row holds another row's UM component. Grid 2's components 2 and 3 are
    // in frame 7, so their pivots are the basic axes closest to them.
    const std::vector<Key> pivots{{1, 1}, {1, 2}, {1, 3}, {2, 2}, {2, 3}, {4, 3}};
    for (size_t row = 0; row < um.size(); ++row) {
        EXPECT_EQ(um[row].terms.front().node.value, pivots[row].first) << row;
        EXPECT_EQ(um[row].terms.front().dof, pivots[row].second) << row;
        EXPECT_NEAR(um[row].terms.front().coeff, 1.0, 1e-12) << row;
        for (size_t term = 1; term < um[row].terms.size(); ++term) {
            const Key key{um[row].terms[term].node.value, um[row].terms[term].dof};
            EXPECT_EQ(std::count(pivots.begin(), pivots.end(), key), 0) << row;
        }
    }

    // Both are the same constraint: the UM rows lie in the span of the
    // plain rows, which have full rank.
    std::map<Key, int> columns;
    for (const auto *rows : {&plain, &um})
        for (const Mpc &mpc : *rows)
            for (const MpcTerm &term : mpc.terms)
                columns.try_emplace({term.node.value, term.dof}, 0);
    int next = 0;
    for (auto &[key, index] : columns)
        index = next++;
    const Eigen::MatrixXd a = dense_rows(plain, columns);
    Eigen::MatrixXd stacked(12, a.cols());
    stacked << a, dense_rows(um, columns);
    Eigen::FullPivLU<Eigen::MatrixXd> plain_rank(a), stacked_rank(stacked);
    plain_rank.setThreshold(1e-10);
    stacked_rank.setThreshold(1e-10);
    EXPECT_EQ(plain_rank.rank(), 6);
    EXPECT_EQ(stacked_rank.rank(), 6);
}

TEST(Rbe3Expansion, UmTheEquationsCannotDetermineIsAnError) {
    // Grids on the y axis: their y translations do not enter the rotation
    // about z, the one REFC component, so UM cannot name grid 2's T2.
    Model model = make_model_n_nodes(3);
    model.nodes.at(NodeId{1}).position = Vec3{0.0, 0.0, 0.0};
    model.nodes.at(NodeId{2}).position = Vec3{0.0, 1.0, 0.0};
    model.nodes.at(NodeId{3}).position = Vec3{0.0, -1.0, 0.0};
    Rbe3 rbe;
    rbe.eid = ElementId{11};
    rbe.ref_node = NodeId{1};
    rbe.refc = DofSet::from_nastran_string("6");
    rbe.weight_groups.push_back(
        {1.0, DofSet::from_nastran_string("12"), {NodeId{2}, NodeId{3}}});
    rbe.um.push_back({NodeId{2}, DofSet::from_nastran_string("2")});
    std::vector<Mpc> equations;
    try {
        expand_rbe3(rbe, model, equations);
        ADD_FAILURE() << "expected an error";
    } catch (const SolverError &e) {
        EXPECT_NE(std::string(e.what()).find("cannot be solved for the UM components"),
                  std::string::npos) << e.what();
    }
    // T1 enters it, so it can be the dependent DOF.
    rbe.um = {{NodeId{2}, DofSet::from_nastran_string("1")}};
    EXPECT_NO_THROW(expand_rbe3(rbe, model, equations));
}

TEST(Rbe3Expansion, ThermalExpansionIsTheRightHandSide) {
    // Reference at x = 0, grids at x = -1 and 3: 2 u1 - u2 - u3 = rhs. With
    // strain e = alpha (T - TREF), the grids' free expansion is -e and 3e, so
    // rhs = -(-e) - 3e = -2e and, with the grids held, u1 = -e = e (0 - 1):
    // the reference moves away from the grids' centroid at x = 1.
    Model model = make_model_n_nodes(3);
    model.nodes.at(NodeId{1}).position = Vec3{0.0, 0.0, 0.0};
    model.nodes.at(NodeId{2}).position = Vec3{-1.0, 0.0, 0.0};
    model.nodes.at(NodeId{3}).position = Vec3{3.0, 0.0, 0.0};
    Rbe3 rbe;
    rbe.eid = ElementId{12};
    rbe.ref_node = NodeId{1};
    rbe.refc = DofSet::from_nastran_string("1");
    rbe.weight_groups.push_back(
        {1.0, DofSet::from_nastran_string("1"), {NodeId{2}, NodeId{3}}});
    rbe.alpha = 1e-3;
    rbe.tref = 100.0;

    const auto rhs_with = [&](const std::unordered_map<NodeId, double> &temperatures) {
        std::vector<Mpc> equations;
        expand_rbe3(rbe, model, equations, temperatures);
        EXPECT_EQ(equations.size(), 1u);
        EXPECT_NEAR(equations.at(0).terms.at(0).coeff, 2.0, 1e-12);
        return equations.at(0).rhs;
    };
    // All grids at 200: e = 0.1.
    EXPECT_NEAR(rhs_with({{NodeId{1}, 200.}, {NodeId{2}, 200.}, {NodeId{3}, 200.}}), -0.2,
                1e-14);
    // The element's temperature is the mean over its grids, a grid without
    // one at TREF: (400 + 100 + 100) / 3 - 100 = 100, e = 0.1 again.
    EXPECT_NEAR(rhs_with({{NodeId{2}, 400.}}), -0.2, 1e-14);
    // At TREF, or without temperatures, there is no expansion.
    EXPECT_EQ(rhs_with({{NodeId{1}, 100.}, {NodeId{2}, 100.}, {NodeId{3}, 100.}}), 0.0);
    EXPECT_EQ(rhs_with({}), 0.0);
}

TEST(Rbe2Expansion, ThermalExpansionOfTheOffsetIsTheTranslationRightHandSide) {
    // u_m = u_n + theta x r + e r with r = (2, -1, 3) and e = alpha (T - TREF).
    Model model = make_model_n_nodes(2);
    model.nodes.at(NodeId{1}).position = Vec3{1.0, 1.0, 0.0};
    model.nodes.at(NodeId{2}).position = Vec3{3.0, 0.0, 3.0};
    Rbe2 rbe;
    rbe.eid = ElementId{5};
    rbe.gn = NodeId{1};
    rbe.cm = DofSet::from_nastran_string("123456");
    rbe.gm = {NodeId{2}};
    rbe.alpha = 1e-3;
    rbe.tref = 50.0;

    const auto rhs_with = [&](const std::unordered_map<NodeId, double> &temperatures) {
        std::vector<Mpc> equations;
        expand_rbe2(rbe, model, equations, temperatures);
        EXPECT_EQ(equations.size(), 6u);
        std::vector<double> rhs(equations.size());
        std::transform(equations.begin(), equations.end(), rhs.begin(),
                       [](const Mpc &mpc) { return mpc.rhs; });
        return rhs;
    };
    // Both grids at 150: e = 0.1; rotations do not expand.
    const auto uniform = rhs_with({{NodeId{1}, 150.}, {NodeId{2}, 150.}});
    const std::vector<double> expected{0.2, -0.1, 0.3, 0., 0., 0.};
    for (size_t k = 0; k < 6; ++k)
        EXPECT_NEAR(uniform[k], expected[k], 1e-15) << k;
    // The element's temperature is the mean over its grids, a grid without
    // one at TREF: (250 + 50) / 2 - 50 = 100, e = 0.1 again.
    const auto mean = rhs_with({{NodeId{1}, 250.}});
    for (size_t k = 0; k < 6; ++k)
        EXPECT_NEAR(mean[k], expected[k], 1e-15) << k;
    // Without temperatures there is no expansion.
    for (const double value : rhs_with({}))
        EXPECT_EQ(value, 0.0);
}

TEST(MpcForceRecovery, CoupledBlockAndChainTransmitLoadsToSupport) {
    // Two coupled constraints tie nodes 2/3 to node 1; node 4 follows 3.
    // Loads 7, 11 and 13 must reach node 1, regardless of row order or
    // whether its support is eliminated directly or represented affinely.
    Model model = make_model_n_nodes(4);
    Mpc coupled_a, coupled_b, chain, support;
    coupled_a.terms = {{NodeId{2}, 1, 2.0}, {NodeId{3}, 1, -1.0},
                       {NodeId{1}, 1, -0.4}, {NodeId{1}, 1, -0.6}};
    coupled_b.terms = {{NodeId{3}, 1, 3.0}, {NodeId{2}, 1, -1.0},
                       {NodeId{1}, 1, -2.0}};
    chain.terms = {{NodeId{4}, 1, 1.0}, {NodeId{3}, 1, -1.0}};
    support.terms = {{NodeId{1}, 1, 1.0}};
    support.rhs = 0.5;
    support.is_spc = true;
    NodalForces residual;
    residual[NodeId{1}][0] = 2.0;
    residual[NodeId{2}][0] = -7.0;
    residual[NodeId{3}][0] = -11.0;
    residual[NodeId{4}][0] = -13.0;

    const std::array<std::array<const Mpc*, 3>, 2> orderings{{
        {&coupled_a, &coupled_b, &chain}, {&chain, &coupled_b, &coupled_a}}};
    MpcHandler handler;
    for (const bool affine : {false, true}) {
        for (const auto& ordering : orderings) {
            SCOPED_TRACE(::testing::Message() << "affine=" << affine
                << " first node=" << ordering.front()->terms.front().node.value);
            DofMap map = make_full_dof_map(model);
            if (!affine)
                map.constrain(NodeId{1}, 0);
            std::vector<const Mpc*> rows;
            if (affine)
                rows.push_back(&support);
            rows.insert(rows.end(), ordering.begin(), ordering.end());
            handler.build(rows, map);
            const auto recovery = handler.recover_mpc_forces(residual);
            ASSERT_TRUE(std::holds_alternative<NodalForces>(recovery));
            const auto& forces = std::get<NodalForces>(recovery);
            EXPECT_NEAR(forces.at(NodeId{1})[0], 31.0, 1e-12);
            for (int n : {2, 3, 4})
                EXPECT_NEAR(forces.at(NodeId{n})[0], residual.at(NodeId{n})[0], 1e-12);
            double resultant = 0.0;
            for (const auto& [nid, force] : forces)
                resultant += force[0];
            EXPECT_NEAR(resultant, 0.0, 1e-12);
        }
    }
}

TEST(MpcForceRecovery, CoupledRecoveryIsInvariantToEquationAndLoadScale) {
    const Model model = make_model_n_nodes(4);
    for (const double equation_scale : {1e-12, 1., 1e12}) {
        Mpc a, b, chain;
        a.terms = {{NodeId{2}, 1, 2.*equation_scale},
                   {NodeId{3}, 1, -equation_scale},
                   {NodeId{1}, 1, -equation_scale}};
        b.terms = {{NodeId{3}, 1, 3.*equation_scale},
                   {NodeId{2}, 1, -equation_scale},
                   {NodeId{1}, 1, -2.*equation_scale}};
        chain.terms = {{NodeId{4}, 1, equation_scale},
                       {NodeId{3}, 1, -equation_scale}};
        const std::array<std::array<const Mpc*, 3>, 2> orderings{{
            {&a, &b, &chain}, {&chain, &b, &a}}};
        for (const auto& rows : orderings) {
            auto map = make_full_dof_map(model);
            map.constrain(NodeId{1}, 0);
            MpcHandler handler;
            handler.build(rows, map);
            // The largest scale would overflow an unscaled sum of squared
            // residuals. A zero load must also avoid a 0/0 error estimate.
            for (const double load_scale : {0., 1e-150, 1., 1e150, 1e307}) {
                SCOPED_TRACE(::testing::Message() << "equation=" << equation_scale
                    << " load=" << load_scale << " first=" << rows.front()->terms[0].node.value);
                NodalForces residual;
                residual[NodeId{2}][0] = -.7*load_scale;
                residual[NodeId{3}][0] = -1.1*load_scale;
                residual[NodeId{4}][0] = -1.3*load_scale;
                const auto recovery = handler.recover_mpc_forces(residual);
                const auto* error = std::get_if<MpcForceRecoveryError>(&recovery);
                ASSERT_EQ(error, nullptr) << (error ? error->message : "");
                const auto& forces = std::get<NodalForces>(recovery);
                const double scale = load_scale == 0. ? 1. : load_scale;
                EXPECT_NEAR(forces.at(NodeId{1})[0]/scale,
                            load_scale == 0. ? 0. : 3.1, 1e-12);
                for (int nid : {2, 3, 4})
                    EXPECT_NEAR(forces.at(NodeId{nid})[0]/scale,
                                residual.at(NodeId{nid})[0]/scale, 1e-12);
            }
        }
    }
}

TEST(MpcForceRecovery, NonfiniteResidualReturnsDiagnosticInsteadOfForces) {
    const Model model = make_model_n_nodes(2);
    auto map = make_full_dof_map(model);
    map.constrain(NodeId{1}, 0);
    Mpc constraint;
    constraint.terms = {{NodeId{2}, 1, 1.}, {NodeId{1}, 1, -1.}};
    const std::array<const Mpc*, 1> rows{&constraint};
    MpcHandler handler;
    handler.build(rows, map);
    for (const double value : {std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity()}) {
        NodalForces residual;
        residual[NodeId{2}][0] = value;
        const auto recovery = handler.recover_mpc_forces(residual);
        const auto* error = std::get_if<MpcForceRecoveryError>(&recovery);
        ASSERT_NE(error, nullptr);
        EXPECT_NE(error->message.find("nonfinite residual"), std::string::npos);
        EXPECT_NE(error->message.find("GRID 2 component 1"), std::string::npos);
    }
}

TEST(MpcForceRecovery, FiniteInputsWithOverflowReturnDiagnosticsInsteadOfPartialForces) {
    const Model model = make_model_n_nodes(3);
    // These systems are full rank. Each overflows at a different stage of
    // recovery despite finite input coefficients and nodal residuals.
    for (int scenario = 0; scenario < 4; ++scenario) {
        SCOPED_TRACE(scenario);
        auto map = make_full_dof_map(model);
        map.constrain(NodeId{1}, 0);
        Mpc a, b;
        a.terms = {{NodeId{2}, 1, 1.}, {NodeId{1}, 1, -1.}};
        b.terms = {{NodeId{3}, 1, 1.}, {NodeId{1}, 1, -1.}};
        NodalForces residual;
        residual[NodeId{2}][0] = 1e308;
        residual[NodeId{3}][0] = 1e308;
        std::string expected;
        if (scenario == 0) {
            a.terms[1].coeff = -1e200;
            residual[NodeId{2}][0] = 1e200;
            expected = "nonfinite force at GRID 1 component 1";
        } else if (scenario == 1) {
            expected = "force accumulation overflow at GRID 1 component 1";
        } else if (scenario == 2) {
            b.terms[1].node = NodeId{2};
            expected = "residual propagation overflow at GRID 2 component 1";
        } else {
            a.terms.push_back({NodeId{3}, 1, -1.});
            b.terms.push_back({NodeId{2}, 1, -(1.-1e-8)});
            residual[NodeId{2}][0] = 1e307;
            residual[NodeId{3}][0] = 1e307;
            expected = "nonfinite multipliers";
        }
        const std::array<const Mpc*, 2> rows{&a, &b};
        MpcHandler handler;
        handler.build(rows, map);
        const auto recovery = handler.recover_mpc_forces(residual);
        const auto* error = std::get_if<MpcForceRecoveryError>(&recovery);
        ASSERT_NE(error, nullptr);
        EXPECT_NE(error->message.find(expected), std::string::npos) << error->message;
    }
}

TEST(Rbe3Expansion, OffsetReferencePreservesIndependentDofsAndLoadResultants) {
    Model model = make_model_n_nodes(5);
    model.nodes.at(NodeId{1}).position = {0., 0., 20.};
    model.nodes.at(NodeId{2}).position = {20., 0., 20.};
    model.nodes.at(NodeId{3}).position = {20., 60., 20.};
    model.nodes.at(NodeId{4}).position = {0., 60., 20.};
    model.nodes.at(NodeId{5}).position = {60., 30., 210.};
    Rbe3 rbe;
    rbe.eid = ElementId{10};
    rbe.ref_node = NodeId{5};
    rbe.refc = DofSet::from_int(123456);
    rbe.weight_groups = {{1., DofSet::from_int(123), {NodeId{1}, NodeId{2}}},
                         {2., DofSet::from_int(123), {NodeId{3}, NodeId{4}}}};
    std::vector<Mpc> rows;
    expand_rbe3(rbe, model, rows);
    std::vector<const Mpc*> ptrs;
    std::transform(rows.begin(), rows.end(), std::back_inserter(ptrs),
                   [](const Mpc& row) { return &row; });
    auto map = make_full_dof_map(model);
    MpcHandler handler;
    handler.build(ptrs, map);
    // Large lever arms must not turn an independent attachment into a
    // dependent DOF just because two rows prefer the same reference pivot.
    for (int d = 0; d < 6; ++d)
        EXPECT_FALSE(map.is_free(NodeId{5}, d));
    for (int node = 1; node <= 4; ++node)
        for (int d = 0; d < 3; ++d)
            ASSERT_TRUE(map.is_free(NodeId{node}, d));
    const auto& reference = handler.full_dof_map().block(NodeId{5}).eq;
    const std::array<double, 6> load{3., 8., -10., 0., 0., 0.};
    std::vector<double> distributed(static_cast<size_t>(handler.num_reduced()), 0.0);
    handler.apply_to_force(reference, load, distributed);
    Vec3 sum_force{}, sum_moment{};
    for (int n = 1; n <= 4; ++n) {
        const auto& eq = map.block(NodeId{n}).eq;
        const Vec3 force{distributed[eq[0]], distributed[eq[1]], distributed[eq[2]]};
        sum_force = sum_force + force;
        sum_moment = sum_moment + model.node(NodeId{n}).position.cross(force);
    }
    const Vec3 expected_moment = model.node(NodeId{5}).position.cross({3., 8., -10.});
    EXPECT_NEAR(sum_force.x, 3., 1e-9);
    EXPECT_NEAR(sum_force.y, 8., 1e-9);
    EXPECT_NEAR(sum_force.z, -10., 1e-9);
    EXPECT_NEAR(sum_moment.x, expected_moment.x, 1e-7);
    EXPECT_NEAR(sum_moment.y, expected_moment.y, 1e-7);
    EXPECT_NEAR(sum_moment.z, expected_moment.z, 1e-7);
}
