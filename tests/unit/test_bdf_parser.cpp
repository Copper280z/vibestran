// tests/unit/test_bdf_parser.cpp
// Tests for BDF field parsing: numeric formats, card splitting, model population.

#include <gtest/gtest.h>
#include "io/bdf_parser.hpp"
#include "elements/element_factory.hpp"
#include "core/logger.hpp"
#include "core/model.hpp"
#include "core/factor_ratio_check.hpp"
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <spdlog/spdlog.h>

using namespace vibestran;

namespace {

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

} // namespace

// ── Numeric format parsing ────────────────────────────────────────────────────

TEST(BdfParser, ParseSimpleBdf) {
    // Minimal valid BDF: one node, one material, one property, one element, one SPC
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  LOAD = 1
  SPC  = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
MAT1,1,2.0E7,,0.3
PSHELL,1,1,0.1
CQUAD4,1,1,1,2,3,4
SPC1,1,123456,1,2,3,4
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    EXPECT_EQ(m.nodes.size(), 4u);
    EXPECT_EQ(m.elements.size(), 1u);
    EXPECT_EQ(m.materials.size(), 1u);
    EXPECT_EQ(m.properties.size(), 1u);
    EXPECT_EQ(m.spcs.size(), 4u);
}

TEST(BdfParser, SmallFieldGridCard) {
    const std::string bdf = R"(
BEGIN BULK
GRID           1       0     1.5     2.5     3.5
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const auto& n = m.nodes.at(NodeId{1});
    EXPECT_DOUBLE_EQ(n.position.x, 1.5);
    EXPECT_DOUBLE_EQ(n.position.y, 2.5);
    EXPECT_DOUBLE_EQ(n.position.z, 3.5);
}

TEST(BdfParser, FreeFieldWithCommas) {
    const std::string bdf = R"(
BEGIN BULK
GRID,10,,3.14,2.72,1.41
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const auto& n = m.nodes.at(NodeId{10});
    EXPECT_NEAR(n.position.x, 3.14, 1e-10);
    EXPECT_NEAR(n.position.y, 2.72, 1e-10);
    EXPECT_NEAR(n.position.z, 1.41, 1e-10);
}

TEST(BdfParser, NastranImplicitExponent) {
    // "1.5+3" is Nastran shorthand for 1.5E3 = 1500
    const std::string bdf = R"(
BEGIN BULK
MAT1,1,2.9+7,,3.0-1
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.materials.size(), 1u);
    const Mat1& mat = m.materials.at(MaterialId{1});
    EXPECT_NEAR(mat.E,  2.9e7, 1.0);
    EXPECT_NEAR(mat.nu, 0.30,  1e-10);
}

TEST(BdfParser, Mat1DerivedShearModulus) {
    // If G is blank, G = E / (2*(1+nu))
    const std::string bdf = R"(
BEGIN BULK
MAT1,1,2.0E7,,0.25
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    const Mat1& mat = m.materials.at(MaterialId{1});
    double G_expected = 2.0e7 / (2.0 * 1.25);
    EXPECT_NEAR(mat.G, G_expected, 1.0);
}

TEST(BdfParser, ParsesMat2WithContinuations) {
    const std::string bdf = R"(
BEGIN BULK
MAT2,20,11.0,12.0,13.0,22.0,23.0,33.0,7.8,+M2
+M2,1.1,1.2,1.3,25.0,0.02,100.0,90.0,80.0,+M3
+M3,42
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.mat2_materials.size(), 1u);
    const Mat2& mat = m.mat2_materials.at(MaterialId{20});
    EXPECT_DOUBLE_EQ(mat.g11, 11.0);
    EXPECT_DOUBLE_EQ(mat.g33, 33.0);
    EXPECT_DOUBLE_EQ(mat.rho, 7.8);
    EXPECT_DOUBLE_EQ(mat.a1, 1.1);
    EXPECT_DOUBLE_EQ(mat.a12, 1.3);
    EXPECT_DOUBLE_EQ(mat.ref_temp, 25.0);
    EXPECT_DOUBLE_EQ(mat.ge, 0.02);
    EXPECT_DOUBLE_EQ(mat.st, 100.0);
    EXPECT_DOUBLE_EQ(mat.sc, 90.0);
    EXPECT_DOUBLE_EQ(mat.ss, 80.0);
    EXPECT_EQ(mat.mcsid.value, 42);
}

TEST(BdfParser, ParsesMat3WithContinuation) {
    const std::string bdf = R"(
BEGIN BULK
MAT3,30,100.0,110.0,120.0,0.25,0.26,0.27,1.5,+M3
+M3,40.0,50.0,60.0,1.1e-5,1.2e-5,1.3e-5,75.0,0.03
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.mat3_materials.size(), 1u);
    const Mat3Material& mat = m.mat3_materials.at(MaterialId{30});
    EXPECT_DOUBLE_EQ(mat.ex, 100.0);
    EXPECT_DOUBLE_EQ(mat.ey, 110.0);
    EXPECT_DOUBLE_EQ(mat.ez, 120.0);
    EXPECT_DOUBLE_EQ(mat.nuxy, 0.25);
    EXPECT_DOUBLE_EQ(mat.nuyz, 0.26);
    EXPECT_DOUBLE_EQ(mat.nuzx, 0.27);
    EXPECT_DOUBLE_EQ(mat.rho, 1.5);
    EXPECT_DOUBLE_EQ(mat.gxy, 40.0);
    EXPECT_DOUBLE_EQ(mat.gyz, 50.0);
    EXPECT_DOUBLE_EQ(mat.gzx, 60.0);
    EXPECT_DOUBLE_EQ(mat.ax, 1.1e-5);
    EXPECT_DOUBLE_EQ(mat.ay, 1.2e-5);
    EXPECT_DOUBLE_EQ(mat.az, 1.3e-5);
    EXPECT_DOUBLE_EQ(mat.ref_temp, 75.0);
    EXPECT_DOUBLE_EQ(mat.ge, 0.03);
}

TEST(BdfParser, ParsesMat4AndMat5Cards) {
    const std::string bdf = R"(
BEGIN BULK
MAT4,40,0.6,0.2
MAT5,50,1.0,0.1,0.2,2.0,0.3,3.0,0.4
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.mat4_materials.size(), 1u);
    ASSERT_EQ(m.mat5_materials.size(), 1u);

    const Mat4& mat4 = m.mat4_materials.at(MaterialId{40});
    EXPECT_DOUBLE_EQ(mat4.k, 0.6);
    EXPECT_DOUBLE_EQ(mat4.cp, 0.2);

    const Mat5& mat5 = m.mat5_materials.at(MaterialId{50});
    EXPECT_DOUBLE_EQ(mat5.kxx, 1.0);
    EXPECT_DOUBLE_EQ(mat5.kxy, 0.1);
    EXPECT_DOUBLE_EQ(mat5.kxz, 0.2);
    EXPECT_DOUBLE_EQ(mat5.kyy, 2.0);
    EXPECT_DOUBLE_EQ(mat5.kyz, 0.3);
    EXPECT_DOUBLE_EQ(mat5.kzz, 3.0);
    EXPECT_DOUBLE_EQ(mat5.cp, 0.4);
}

TEST(BdfParser, ParsesMat6WithThreeContinuations) {
    const std::string bdf = R"(
BEGIN BULK
MAT6,60,11.,12.,13.,14.,15.,16.,22.,+M1
+M1,23.,24.,25.,26.,33.,34.,35.,36.,+M2
+M2,44.,45.,46.,55.,56.,66.,7.7,1.1,+M3
+M3,1.2,1.3,1.4,1.5,1.6,25.0,0.04
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.mat6_materials.size(), 1u);
    const Mat6& mat = m.mat6_materials.at(MaterialId{60});
    EXPECT_DOUBLE_EQ(mat.g11, 11.0);
    EXPECT_DOUBLE_EQ(mat.g26, 26.0);
    EXPECT_DOUBLE_EQ(mat.g66, 66.0);
    EXPECT_DOUBLE_EQ(mat.rho, 7.7);
    EXPECT_DOUBLE_EQ(mat.axx, 1.1);
    EXPECT_DOUBLE_EQ(mat.ayy, 1.2);
    EXPECT_DOUBLE_EQ(mat.azz, 1.3);
    EXPECT_DOUBLE_EQ(mat.axy, 1.4);
    EXPECT_DOUBLE_EQ(mat.ayz, 1.5);
    EXPECT_DOUBLE_EQ(mat.azx, 1.6);
    EXPECT_DOUBLE_EQ(mat.ref_temp, 25.0);
    EXPECT_DOUBLE_EQ(mat.ge, 0.04);
}

TEST(BdfParser, ParsesMat8WithContinuations) {
    const std::string bdf = R"(
BEGIN BULK
MAT8,80,140.0,12.0,0.28,5.0,2.5,2.0,1.6,+M8
+M8,1.1e-5,2.2e-5,80.0,500.0,450.0,300.0,280.0,120.0,+M9
+M9,0.015,-0.25
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.mat8_materials.size(), 1u);
    const Mat8& mat = m.mat8_materials.at(MaterialId{80});
    EXPECT_DOUBLE_EQ(mat.e1, 140.0);
    EXPECT_DOUBLE_EQ(mat.e2, 12.0);
    EXPECT_DOUBLE_EQ(mat.nu12, 0.28);
    EXPECT_DOUBLE_EQ(mat.g12, 5.0);
    EXPECT_DOUBLE_EQ(mat.g1z, 2.5);
    EXPECT_DOUBLE_EQ(mat.g2z, 2.0);
    EXPECT_DOUBLE_EQ(mat.rho, 1.6);
    EXPECT_DOUBLE_EQ(mat.a1, 1.1e-5);
    EXPECT_DOUBLE_EQ(mat.a2, 2.2e-5);
    EXPECT_DOUBLE_EQ(mat.ref_temp, 80.0);
    EXPECT_DOUBLE_EQ(mat.xt, 500.0);
    EXPECT_DOUBLE_EQ(mat.xc, 450.0);
    EXPECT_DOUBLE_EQ(mat.yt, 300.0);
    EXPECT_DOUBLE_EQ(mat.yc, 280.0);
    EXPECT_DOUBLE_EQ(mat.s, 120.0);
    EXPECT_DOUBLE_EQ(mat.ge, 0.015);
    EXPECT_DOUBLE_EQ(mat.f12, -0.25);
}

TEST(BdfParser, ForceCard) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
FORCE,1,1,0,1000.0,0.0,0.0,1.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 1u);
    const ForceLoad& f = std::get<ForceLoad>(m.loads[0]);
    EXPECT_EQ(f.sid.value, 1);
    EXPECT_EQ(f.node.value, 1);
    EXPECT_DOUBLE_EQ(f.scale, 1000.0);
    EXPECT_DOUBLE_EQ(f.direction.z, 1.0);
}

TEST(BdfParser, PloadCard) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
PLOAD,7,-12.5,1,2,3,4
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 1u);
    const PloadLoad& pl = std::get<PloadLoad>(m.loads[0]);
    EXPECT_EQ(pl.sid.value, 7);
    EXPECT_DOUBLE_EQ(pl.pressure, -12.5);
    ASSERT_EQ(pl.nodes.size(), 4u);
    EXPECT_EQ(pl.nodes[0].value, 1);
    EXPECT_EQ(pl.nodes[3].value, 4);
}

TEST(BdfParser, Pload1CardStub) {
    const std::string bdf = R"(
BEGIN BULK
CQUAD4,1,1,1,2,3,4
PLOAD1,9,1,FY,FR,0.0,25.0,1.0,50.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 1u);
    const Pload1Load& pl = std::get<Pload1Load>(m.loads[0]);
    EXPECT_EQ(pl.sid.value, 9);
    EXPECT_EQ(pl.element.value, 1);
    EXPECT_EQ(pl.load_type, "FY");
    EXPECT_EQ(pl.scale_type, "FR");
    ASSERT_TRUE(pl.x2.has_value());
    ASSERT_TRUE(pl.p2.has_value());
    EXPECT_DOUBLE_EQ(*pl.x2, 1.0);
    EXPECT_DOUBLE_EQ(*pl.p2, 50.0);
}

TEST(BdfParser, ParsesLineBushAndScalarFamilies) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,0.0,1.0,0.0
GRID,4,,1.0,1.0,0.0
GRID,5,,0.0,0.0,1.0
GRID,6,,1.0,0.0,1.0
GRID,7,,0.0,1.0,1.0
GRID,8,,1.0,1.0,1.0
MAT1,1,2.0E7,,0.3
PBAR,10,1,2.5,0.1,0.2,0.3,0.4
PBUSH,20,K,1.0,2.0,3.0,4.0,5.0,6.0
PELAS,30,1000.0
PMASS,40,2.5
CBAR,100,10,1,2,0.0,1.0,0.0
CBUSH,200,20,3,4,0.0,1.0,0.0
CELAS1,300,30,5,1,6,1
CMASS1,400,40,7,2,8,2
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.properties.size(), 4u);
    ASSERT_EQ(m.elements.size(), 4u);

    const auto &pbar = std::get<PBar>(m.properties.at(PropertyId{10}));
    EXPECT_DOUBLE_EQ(pbar.A, 2.5);
    EXPECT_DOUBLE_EQ(pbar.J, 0.3);

    const auto &pbush = std::get<PBush>(m.properties.at(PropertyId{20}));
    EXPECT_DOUBLE_EQ(pbush.k[0], 1.0);
    EXPECT_DOUBLE_EQ(pbush.k[5], 6.0);

    const auto &cbush = m.elements[1];
    EXPECT_EQ(cbush.type, ElementType::CBUSH);
    ASSERT_TRUE(cbush.orientation.has_value());
    EXPECT_DOUBLE_EQ(cbush.orientation->y, 1.0);

    const auto &celas1 = m.elements[2];
    EXPECT_EQ(celas1.type, ElementType::CELAS1);
    EXPECT_EQ(celas1.components[0], 1);
    EXPECT_EQ(celas1.components[1], 1);

    const auto &cmass1 = m.elements[3];
    EXPECT_EQ(cmass1.type, ElementType::CMASS1);
    EXPECT_EQ(cmass1.components[0], 2);
    EXPECT_EQ(cmass1.components[1], 2);
}

TEST(BdfParser, ParsesFullPbarAndCbarEndData) {
    // PBAR continuations carry recovery points C..F and K1/K2/I12; CBAR
    // continuation carries pin flags and end offsets (fixed-field format as
    // in the MYSTRAN benchmark decks).
    const std::string bdf =
        "BEGIN BULK\n"
        "GRID    1               0.      0.      0.      \n"
        "GRID    2               10.     0.      0.      \n"
        "MAT1    1       1.+7            .3\n"
        "PBAR    10      1       2.      5.      4.      3.              +PB1\n"
        "+PB1    .2      -.3     .2      .3      -.2     .3      -.2     -.3     +PB2\n"
        "+PB2    .85     .75     2.\n"
        "CBAR    12      10      1       2       0.      1.      0.      BGG     +CB1\n"
        "+CB1    23456   4       0.      2.0     0.0     0.0     -1.5    0.25\n"
        "ENDDATA\n";
    const Model m = BdfParser::parse_string(bdf);

    const auto &pbar = std::get<PBar>(m.properties.at(PropertyId{10}));
    EXPECT_DOUBLE_EQ(pbar.recovery_points[0][0], 0.2);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[0][1], -0.3);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[3][0], -0.2);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[3][1], -0.3);
    EXPECT_DOUBLE_EQ(pbar.K1, 0.85);
    EXPECT_DOUBLE_EQ(pbar.K2, 0.75);
    EXPECT_DOUBLE_EQ(pbar.I12, 2.0);

    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData &bar = m.elements[0];
    EXPECT_TRUE(bar.orientation_in_basic);
    EXPECT_EQ(bar.pin_flags[0], 0b111110);  // components 2-6
    EXPECT_EQ(bar.pin_flags[1], 0b001000);  // component 4
    EXPECT_DOUBLE_EQ(bar.offsets[0].y, 2.0);
    EXPECT_DOUBLE_EQ(bar.offsets[1].y, -1.5);
    EXPECT_DOUBLE_EQ(bar.offsets[1].z, 0.25);
}

TEST(BdfParser, RejectsInvalidBarEndDataAndSections) {
    const std::string head =
        "BEGIN BULK\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nMAT1,1,1.+7,,.3\n";
    // Pin flag digit outside 1-6, repeated component, element-frame offsets,
    // and a section violating I1*I2 > I12^2 are all input errors.
    const std::vector<std::string> bad{
        "PBAR,1,1,1.,1.,1.,1.\nCBAR,1,1,1,2,0.,1.,0.,,7\n",
        "PBAR,1,1,1.,1.,1.,1.\nCBAR,1,1,1,2,0.,1.,0.,,,455\n",
        "PBAR,1,1,1.,1.,1.,1.\nCBAR,1,1,1,2,0.,1.,0.,GOO\n",
        "PBAR    1       1       1.      1.      1.      1.              +P1\n"
        "+P1                                                                     +P2\n"
        "+P2                     1.5\n"
        "CBAR,1,1,1,2,0.,1.,0.\n",
    };
    for (const auto &body : bad) {
        EXPECT_THROW({
            const Model ignored = BdfParser::parse_string(head + body + "ENDDATA\n");
            (void)ignored;
        }, ParseError) << body;
    }
}

TEST(BdfParser, FreeFieldCommaContinuationsKeepFieldPositions) {
    // A free-field line may stop before its 8th data field, and a line that
    // starts with ',' continues the previous card with a blank label.  Each
    // continuation's fields must land at their positional slots: here the
    // PBAR parent ends after J, the first continuation carries only C1/C2,
    // and the second carries K1, K2, I12.
    const std::string bdf =
        "BEGIN BULK\n"
        "MAT1,1,1.+7,,.3\n"
        "PBAR,1,1,2.,3.,4.,5.\n"
        ",.25,-.5\n"
        ",.8,.7,1.5\n"
        "CORD2R,5,0,0.,0.,0.,0.,0.,1.\n"
        ",1.,1.,0.\n"
        "ENDDATA\n";
    const Model m = BdfParser::parse_string(bdf);
    const auto& pbar = std::get<PBar>(m.properties.at(PropertyId{1}));
    EXPECT_DOUBLE_EQ(pbar.J, 5.0);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[0][0], 0.25);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[0][1], -0.5);
    EXPECT_DOUBLE_EQ(pbar.recovery_points[1][0], 0.0);
    EXPECT_DOUBLE_EQ(pbar.K1, 0.8);
    EXPECT_DOUBLE_EQ(pbar.K2, 0.7);
    EXPECT_DOUBLE_EQ(pbar.I12, 1.5);
    ASSERT_EQ(m.coord_systems.count(CoordId{5}), 1u);
}

TEST(BdfParser, GrdsetFillsOnlyBlankGridFields) {
    // GRDSET may follow the GRIDs.  It supplies CP, CD and PS only where the
    // GRID field is blank; an explicit value (including CD = 0) wins.  The
    // PS field "34 56" has an embedded blank, which MYSTRAN decks use.
    const std::string bdf = R"(
BEGIN BULK
CORD2R,3,0,0.,0.,0.,0.,0.,1.,1.,0.,0.
CORD2R,4,0,0.,0.,0.,0.,0.,1.,0.,1.,0.
GRID,1,,1.,0.,0.
GRID,2,0,1.,0.,0.,0,2
GRID,3,,1.,0.,0.,4
GRDSET,,3,,,,4,34 56
ENDDATA
)";
    const Model m = BdfParser::parse_string(bdf);
    const GridPoint& g1 = m.nodes.at(NodeId{1});
    const GridPoint& g2 = m.nodes.at(NodeId{2});
    const GridPoint& g3 = m.nodes.at(NodeId{3});
    EXPECT_EQ(g1.cd.value, 4);
    EXPECT_EQ(g1.ps.mask, 0b111100);
    EXPECT_EQ(g2.cd.value, 0);
    EXPECT_EQ(g2.ps.mask, 0b000010);
    EXPECT_EQ(g3.cd.value, 4);
    EXPECT_EQ(g3.ps.mask, 0b111100);
    // GRDSET CP = 3 is identical to basic here, so positions are unchanged;
    // the CP default must still be applied before coordinates resolve.
    EXPECT_DOUBLE_EQ(g1.position.x, 1.0);
}

TEST(BdfParser, GrdsetCpDefaultTransformsGridPosition) {
    // CP 4 maps local x to basic y.  A GRID with blank CP placed at local
    // (1,0,0) must land at basic (0,1,0) through the GRDSET default.
    const std::string bdf = R"(
BEGIN BULK
CORD2R,4,0,0.,0.,0.,0.,0.,1.,0.,1.,0.
GRDSET,,4
GRID,1,,1.,0.,0.
GRID,2,0,1.,0.,0.
ENDDATA
)";
    const Model m = BdfParser::parse_string(bdf);
    EXPECT_NEAR(m.nodes.at(NodeId{1}).position.x, 0.0, 1e-14);
    EXPECT_NEAR(m.nodes.at(NodeId{1}).position.y, 1.0, 1e-14);
    EXPECT_NEAR(m.nodes.at(NodeId{2}).position.x, 1.0, 1e-14);
}

TEST(BdfParser, BarorFillsBlankCbarFieldsAndPidDefaultsToEid) {
    const std::string with_baror = R"(
BEGIN BULK
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
BAROR,,9,,,0.,0.,1.,BGG
CBAR,1,,1,2
CBAR,2,5,1,2,0.,1.,0.,GGG
ENDDATA
)";
    const Model m = BdfParser::parse_string(with_baror);
    ASSERT_EQ(m.elements.size(), 2u);
    const ElementData& b1 = m.elements[0];
    EXPECT_EQ(b1.pid.value, 9);
    ASSERT_TRUE(b1.orientation.has_value());
    EXPECT_DOUBLE_EQ(b1.orientation->z, 1.0);
    EXPECT_TRUE(b1.orientation_in_basic);
    const ElementData& b2 = m.elements[1];
    EXPECT_EQ(b2.pid.value, 5);
    EXPECT_DOUBLE_EQ(b2.orientation->y, 1.0);
    EXPECT_FALSE(b2.orientation_in_basic);

    const Model no_baror = BdfParser::parse_string(
        "BEGIN BULK\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\n"
        "CBAR,17,,1,2,0.,1.,0.\nENDDATA\n");
    EXPECT_EQ(no_baror.elements[0].pid.value, 17);
}

TEST(BdfParser, RejectsInvalidPermanentConstraintInput) {
    for (const std::string body : {
             std::string("GRID,1,,0.,0.,0.,,127\n"),
             std::string("GRID,1,,0.,0.,0.,,1123\n"),
             std::string("GRID,1,,0.,0.,0.,,1 1\n"),
             std::string("GRDSET,,,,,,,1\nGRDSET,,,,,,,2\n"),
             std::string("BAROR,,1,,,0.,1.,0.\nBAROR,,1,,,0.,1.,0.\n"),
         }) {
        EXPECT_THROW({
            const Model ignored =
                BdfParser::parse_string("BEGIN BULK\n" + body + "ENDDATA\n");
            (void)ignored;
        }, ParseError) << body;
    }
}

TEST(BdfParser, ParsesConm2AndRejectsInvalidInertia) {
    const std::string bdf =
        "BEGIN BULK\n"
        "GRID    7               0.      0.      0.\n"
        "CONM2   12      7       -1      5.      .2      .3      .4              +C1\n"
        "+C1     1.      .1      2.      .2      .3      3.\n"
        "ENDDATA\n";
    const Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CONM2);
    ASSERT_EQ(e.nodes.size(), 1u);
    EXPECT_EQ(e.nodes[0].value, 7);
    ASSERT_TRUE(e.conm2.has_value());
    EXPECT_EQ(e.conm2->cid, -1);
    EXPECT_DOUBLE_EQ(e.conm2->mass, 5.0);
    EXPECT_DOUBLE_EQ(e.conm2->offset.z, 0.4);
    EXPECT_DOUBLE_EQ(e.conm2->inertia[1], 0.1); // I21
    EXPECT_DOUBLE_EQ(e.conm2->inertia[5], 3.0); // I33

    // CID below -1 is invalid.
    EXPECT_THROW({
        const Model ignored = BdfParser::parse_string(
            "BEGIN BULK\nGRID,7,,0.,0.,0.\nCONM2,1,7,-2,1.\nENDDATA\n");
        (void)ignored;
    }, ParseError);

    // A product of inertia larger than the moments makes the inertia matrix
    // indefinite (physically impossible).  It is accepted with a warning so
    // decks that only exercise the transformation still run, and the values
    // are kept as given.
    const auto log_path = std::filesystem::temp_directory_path() /
                          "vibestran_conm2_indefinite_inertia.log";
    init_logger(log_path);
    const Model indefinite = BdfParser::parse_string(
        "BEGIN BULK\nGRID,7,,0.,0.,0.\n"
        "CONM2,1,7,0,1.,0.,0.,0.,,1.,5.,1.,0.,0.,1.\nENDDATA\n");
    spdlog::default_logger()->flush();
    ASSERT_TRUE(indefinite.elements[0].conm2.has_value());
    EXPECT_DOUBLE_EQ(indefinite.elements[0].conm2->inertia[1], 5.0);
    EXPECT_NE(read_text_file(log_path).find("not positive semi-definite"),
              std::string::npos);
}

TEST(BdfParser, ParsesPbarlAndAccel1ByRange) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,2.0,0.0,0.0
GRID,4,,3.0,0.0,0.0
GRID,5,,4.0,0.0,0.0
MAT1,1,2.0E7,,0.3
PBARL,11,1,MSCBMLO,TUBE,2.0,0.25,0.1
ACCEL1,9,0,3.0,1.0,0.0,0.0,1,THRU,5,BY,2
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    const auto &pbarl = std::get<PBarL>(m.properties.at(PropertyId{11}));
    EXPECT_EQ(pbarl.section_type, "TUBE");
    EXPECT_NEAR(pbarl.A, std::numbers::pi * (4.0 - 0.0625), 1e-12);
    EXPECT_DOUBLE_EQ(pbarl.nsm, 0.1);

    ASSERT_EQ(m.loads.size(), 1u);
    const auto &accel1 = std::get<Accel1Load>(m.loads[0]);
    ASSERT_EQ(accel1.nodes.size(), 3u);
    EXPECT_EQ(accel1.nodes[0].value, 1);
    EXPECT_EQ(accel1.nodes[1].value, 3);
    EXPECT_EQ(accel1.nodes[2].value, 5);
}

TEST(BdfParser, ParsesCbeamG0AndGroundedScalarCards) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,9,,0.0,1.0,0.0
GRID,10,,0.0,0.0,0.0
MAT1,1,2.0E7,,0.3
PBEAM,12,1,1.5,0.2,0.3,0.0,0.4,0.1
CBEAM,101,12,1,2,9
CELAS2,301,55.0,10,2
CMASS2,401,3.5,10,2
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 3u);
    const auto &cbeam = m.elements[0];
    EXPECT_EQ(cbeam.type, ElementType::CBEAM);
    ASSERT_TRUE(cbeam.g0.has_value());
    EXPECT_EQ(cbeam.g0->value, 9);

    const auto &celas2 = m.elements[1];
    EXPECT_EQ(celas2.type, ElementType::CELAS2);
    EXPECT_DOUBLE_EQ(celas2.value, 55.0);
    EXPECT_EQ(celas2.nodes.size(), 1u);
    EXPECT_EQ(celas2.components[0], 2);

    const auto &cmass2 = m.elements[2];
    EXPECT_EQ(cmass2.type, ElementType::CMASS2);
    EXPECT_DOUBLE_EQ(cmass2.value, 3.5);
    EXPECT_EQ(cmass2.nodes.size(), 1u);
}

TEST(BdfParser, Pload2CardExpandsThruRange) {
    const std::string bdf = R"(
BEGIN BULK
PLOAD2,3,-4.0,10,THRU,12,20
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 4u);
    const Pload2Load& p0 = std::get<Pload2Load>(m.loads[0]);
    const Pload2Load& p1 = std::get<Pload2Load>(m.loads[1]);
    const Pload2Load& p2 = std::get<Pload2Load>(m.loads[2]);
    const Pload2Load& p3 = std::get<Pload2Load>(m.loads[3]);
    EXPECT_EQ(p0.element.value, 10);
    EXPECT_EQ(p1.element.value, 11);
    EXPECT_EQ(p2.element.value, 12);
    EXPECT_EQ(p3.element.value, 20);
    EXPECT_DOUBLE_EQ(p0.pressure, -4.0);
}

TEST(BdfParser, Pload4CardParsesVectorAndFaceIds) {
    const std::string bdf =
        "BEGIN BULK\n"
        "PLOAD4,5,17,8.0,9.0,10.0,11.0,101,104\n"
        "+,42,1.0,2.0,3.0\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 1u);
    const Pload4Load& pl = std::get<Pload4Load>(m.loads[0]);
    EXPECT_EQ(pl.sid.value, 5);
    EXPECT_EQ(pl.element.value, 17);
    EXPECT_DOUBLE_EQ(pl.pressures[0], 8.0);
    EXPECT_DOUBLE_EQ(pl.pressures[3], 11.0);
    ASSERT_TRUE(pl.use_vector);
    EXPECT_EQ(pl.cid.value, 42);
    EXPECT_DOUBLE_EQ(pl.direction.x, 1.0);
    EXPECT_DOUBLE_EQ(pl.direction.y, 2.0);
    EXPECT_DOUBLE_EQ(pl.direction.z, 3.0);
    ASSERT_TRUE(pl.face_node1.has_value());
    ASSERT_TRUE(pl.face_node34.has_value());
    EXPECT_EQ(pl.face_node1->value, 101);
    EXPECT_EQ(pl.face_node34->value, 104);
}

TEST(BdfParser, SPC1WithThruRange) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,2.0,0.0,0.0
SPC1,1,123,1,THRU,3
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    // Should create 3 SPC entries (one per node)
    EXPECT_EQ(m.spcs.size(), 3u);
    for (const auto& spc : m.spcs) {
        EXPECT_EQ(spc.sid.value, 1);
        EXPECT_TRUE(spc.dofs.has(1) && spc.dofs.has(2) && spc.dofs.has(3));
    }
}

TEST(BdfParser, TempCard) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
TEMP,1,1,100.0,2,200.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    EXPECT_EQ(m.loads.size(), 2u);
    const TempLoad& t0 = std::get<TempLoad>(m.loads[0]);
    const TempLoad& t1 = std::get<TempLoad>(m.loads[1]);
    EXPECT_DOUBLE_EQ(t0.temperature, 100.0);
    EXPECT_DOUBLE_EQ(t1.temperature, 200.0);
}

TEST(BdfParser, ModelValidationCatchesMissingNode) {
    Model m;
    ElementData e;
    e.id   = ElementId{1};
    e.pid  = PropertyId{1};
    e.type = ElementType::CQUAD4;
    e.nodes = {NodeId{1},NodeId{2},NodeId{3},NodeId{4}}; // nodes not in model
    m.elements.push_back(e);
    EXPECT_THROW(m.validate(), SolverError);
}

// ── Large-field format (16-char columns, * prefix) ───────────────────────────

TEST(BdfParser, LargeFieldGridCard) {
    // Large-field GRID: 8-char keyword + 4×16-char data fields per line.
    // All five GRID fields (ID, CP, X, Y, Z=0) fit on one line when Z is omitted.
    //                   0       8                       24                      40                      56                      72
    const std::string bdf =
        "BEGIN BULK\n"
        "*GRID                  1               0             1.5             2.5\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const GridPoint& n = m.nodes.at(NodeId{1});
    EXPECT_DOUBLE_EQ(n.position.x, 1.5);
    EXPECT_DOUBLE_EQ(n.position.y, 2.5);
    EXPECT_DOUBLE_EQ(n.position.z, 0.0);
}

TEST(BdfParser, LargeFieldMat1Card) {
    // MAT1 with E, G, nu in large-field (16-char) columns.
    //                   0       8                       24                      40                      56
    const std::string bdf =
        "BEGIN BULK\n"
        "*MAT1                  1         2.9E+07       1.11538E7             0.3\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.materials.size(), 1u);
    const Mat1& mat = m.materials.at(MaterialId{1});
    EXPECT_NEAR(mat.E,  2.9e7, 1.0);
    EXPECT_NEAR(mat.G,  1.11538e7, 1.0);
    EXPECT_NEAR(mat.nu, 0.3, 1e-10);
}

TEST(BdfParser, LargeFieldGridWithContinuation) {
    // Two-line large-field GRID: the first line holds ID, CP, X1, X2 and the
    // continuation holds X3, CD, PS, SEID in its four 16-column fields.
    const std::string bdf =
        "BEGIN BULK\n"
        "*GRID                  5               0             3.0             4.0+       \n"
        "*                    5.0               0             246                        \n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const GridPoint& n = m.nodes.at(NodeId{5});
    EXPECT_DOUBLE_EQ(n.position.x, 3.0);
    EXPECT_DOUBLE_EQ(n.position.y, 4.0);
    EXPECT_DOUBLE_EQ(n.position.z, 5.0);
    EXPECT_EQ(n.ps.mask, 0b101010); // components 2, 4, 6
}

// ── Small-field continuation cards ───────────────────────────────────────────

TEST(BdfParser, SmallFieldCtria3) {
    // CTRIA3 has 3 nodes and fits entirely on one small-field line.
    const std::string bdf =
        "BEGIN BULK\n"
        "CTRIA3         1       1       1       2       3\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CTRIA3);
    EXPECT_EQ(e.id.value, 1);
    EXPECT_EQ(e.pid.value, 1);
    ASSERT_EQ(e.nodes.size(), 3u);
    EXPECT_EQ(e.nodes[0].value, 1);
    EXPECT_EQ(e.nodes[1].value, 2);
    EXPECT_EQ(e.nodes[2].value, 3);
}

TEST(BdfParser, SmallFieldCtetra) {
    // CTETRA has 4 nodes and fits on one small-field line.
    const std::string bdf =
        "BEGIN BULK\n"
        "CTETRA         1       2       1       2       3       4\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CTETRA4);
    EXPECT_EQ(e.pid.value, 2);
    ASSERT_EQ(e.nodes.size(), 4u);
    EXPECT_EQ(e.nodes[3].value, 4);
}

TEST(BdfParser, SmallFieldChexaWithContinuation) {
    // CHEXA8: G1–G6 on the first small-field line, G7–G8 on a '+' continuation.
    const std::string bdf =
        "BEGIN BULK\n"
        "CHEXA          1       1       1       2       3       4       5       6\n"
        "+              7       8\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CHEXA8);
    EXPECT_EQ(e.id.value, 1);
    EXPECT_EQ(e.pid.value, 1);
    ASSERT_EQ(e.nodes.size(), 8u);
    EXPECT_EQ(e.nodes[0].value, 1);
    EXPECT_EQ(e.nodes[5].value, 6);
    EXPECT_EQ(e.nodes[6].value, 7);
    EXPECT_EQ(e.nodes[7].value, 8);
}

// ── Additional card types ─────────────────────────────────────────────────────

TEST(BdfParser, MomentCard) {
    // MOMENT, SID, G, CID, M, N1, N2, N3
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
MOMENT,2,1,0,500.0,0.0,1.0,0.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.loads.size(), 1u);
    const MomentLoad& mom = std::get<MomentLoad>(m.loads[0]);
    EXPECT_EQ(mom.sid.value, 2);
    EXPECT_EQ(mom.node.value, 1);
    EXPECT_DOUBLE_EQ(mom.scale, 500.0);
    EXPECT_DOUBLE_EQ(mom.direction.x, 0.0);
    EXPECT_DOUBLE_EQ(mom.direction.y, 1.0);
    EXPECT_DOUBLE_EQ(mom.direction.z, 0.0);
}

TEST(BdfParser, SpcCard) {
    // SPC allows per-DOF displacement values; two entries per line.
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
SPC,1,1,123,0.0,2,3,0.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.spcs.size(), 2u);
    EXPECT_EQ(m.spcs[0].sid.value, 1);
    EXPECT_EQ(m.spcs[0].node.value, 1);
    EXPECT_TRUE(m.spcs[0].dofs.has(1) && m.spcs[0].dofs.has(2) && m.spcs[0].dofs.has(3));
    EXPECT_DOUBLE_EQ(m.spcs[0].value, 0.0);
    EXPECT_EQ(m.spcs[1].node.value, 2);
    EXPECT_TRUE(m.spcs[1].dofs.has(3));
}

TEST(BdfParser, TempdCard) {
    // TEMPD sets a default temperature for a load set. When no explicit
    // t_ref is present on the subcase, it should be applied from tempd_map.
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  LOAD = 5
  SPC  = 1
BEGIN BULK
TEMPD,5,150.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_FALSE(m.analysis.subcases.empty());
    EXPECT_NEAR(m.analysis.subcases[0].t_ref, 150.0, 1e-10);
}

TEST(BdfParser, ReportsUniqueUnsupportedCaseControlAndBulkCards) {
    const auto log_path =
        std::filesystem::temp_directory_path() / "vibestran_bdf_parser_unsupported_cards.log";
    init_logger(log_path);

    const std::string bdf = R"(
SOL 101
CEND
TITLE = FIRST TITLE
TITLE = SECOND TITLE
ECHO = NONE
SUBCASE 1
  LOAD = 1
  SPC  = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
PBEAML,10,1
PBEAML,11,1
CGAP,100,1,2
ENDDATA
)";

    Model m = BdfParser::parse_string(bdf);
    EXPECT_EQ(m.nodes.size(), 1u);

    spdlog::default_logger()->flush();
    const std::string log_text = read_text_file(log_path);

    EXPECT_NE(log_text.find("Unsupported BDF cards were ignored"), std::string::npos);
    EXPECT_NE(log_text.find("Case control: ECHO, TITLE"), std::string::npos);
    EXPECT_NE(log_text.find("Bulk data: CGAP, PBEAML"), std::string::npos);
}

TEST(BdfParser, SmallFieldSpcFullLine) {
    // SPC in small-field format; tests that DOF and displacement value
    // are read correctly from fixed-column positions.
    const std::string bdf =
        "BEGIN BULK\n"
        "GRID           3       0     0.0     0.0     0.0\n"
        "SPC            1       3     246     0.0\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.spcs.size(), 1u);
    const Spc& spc = m.spcs[0];
    EXPECT_EQ(spc.sid.value, 1);
    EXPECT_EQ(spc.node.value, 3);
    EXPECT_TRUE(spc.dofs.has(2) && spc.dofs.has(4) && spc.dofs.has(6));
    EXPECT_FALSE(spc.dofs.has(1));
    EXPECT_DOUBLE_EQ(spc.value, 0.0);
}

// ── Model accessor methods (only used in tests) ───────────────────────────────

static Model make_simple_model() {
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  LOAD = 1
  SPC  = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
MAT1,1,2.0E7,,0.3
PSHELL,1,1,0.1
CQUAD4,1,1,1,2,3,4
SPC1,1,123456,1
FORCE,1,2,0,500.0,1.0,0.0,0.0
ENDDATA
)";
    return BdfParser::parse_string(bdf);
}

TEST(Model, NodeAccessorReturnsCorrectPosition) {
    Model m = make_simple_model();
    const GridPoint& gp = m.node(NodeId{3});
    EXPECT_NEAR(gp.position.x, 1.0, 1e-10);
    EXPECT_NEAR(gp.position.y, 1.0, 1e-10);
}

TEST(Model, NodeAccessorThrowsForMissingNode) {
    Model m = make_simple_model();
    EXPECT_THROW(m.node(NodeId{999}), SolverError);
}

TEST(Model, MaterialAccessorReturnsCorrectE) {
    Model m = make_simple_model();
    const Mat1& mat = m.material(MaterialId{1});
    EXPECT_NEAR(mat.E, 2.0e7, 1.0);
    EXPECT_NEAR(mat.nu, 0.3, 1e-10);
}

TEST(Model, MaterialAccessorThrowsForMissingMaterial) {
    Model m = make_simple_model();
    EXPECT_THROW(m.material(MaterialId{999}), SolverError);
}

TEST(Model, ValidateAcceptsDefinedNonMat1StructuralMaterial) {
    const std::string bdf = R"(
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
MAT8,1,140.0,12.0,0.28,5.0,2.5,2.0,1.6,+M8
+M8,1.1e-5,2.2e-5,80.0,500.0,450.0,300.0,280.0,120.0,+M9
+M9,0.015,-0.25
PSHELL,1,1,0.1
CQUAD4,1,1,1,2,3,4
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    EXPECT_NO_THROW(m.validate());

    try {
        (void)m.material(MaterialId{1});
        FAIL() << "Expected MAT8 lookup through Model::material to throw";
    } catch (const SolverError& err) {
        const std::string msg = err.what();
        EXPECT_NE(msg.find("MAT8"), std::string::npos);
    }
}

TEST(Model, PropertyAccessorReturnsPShell) {
    Model m = make_simple_model();
    const Property& prop = m.property(PropertyId{1});
    const PShell& ps = std::get<PShell>(prop);
    EXPECT_NEAR(ps.t, 0.1, 1e-10);
}

TEST(Model, PropertyAccessorThrowsForMissingProperty) {
    Model m = make_simple_model();
    EXPECT_THROW(m.property(PropertyId{999}), SolverError);
}

TEST(Model, LoadsForSetReturnsMatchingLoads) {
    Model m = make_simple_model();
    auto loads = m.loads_for_set(LoadSetId{1});
    ASSERT_EQ(loads.size(), 1u);
    const ForceLoad& f = std::get<ForceLoad>(*loads[0].first);
    EXPECT_EQ(f.node.value, 2);
}

TEST(Model, LoadsForSetReturnsEmptyForUnknownSet) {
    Model m = make_simple_model();
    auto loads = m.loads_for_set(LoadSetId{999});
    EXPECT_TRUE(loads.empty());
}

// LOAD bulk data card: combines multiple load sets with scale factors.
// SUBCASE LOAD = 1 → LOAD 1, S=1.0, (S1=2.0, L1=11), (S2=3.0, L2=12)
// Effective force on node = 1.0 * (2.0 * F_11 + 3.0 * F_12)
TEST(BdfParser, LoadCardCombinesTwoForceSets) {
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  LOAD = 1
  SPC = 10
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
MAT1,1,2.0E7,,0.3
PSHELL,1,1,0.1
CQUAD4,1,1,1,1,2,2
SPC1,10,123456,1,2
LOAD,1,1.0,2.0,11,3.0,12
FORCE,11,2,,1.0,0.0,0.0,1.0
FORCE,12,2,,1.0,0.0,0.0,1.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);

    // LOAD combination should be stored
    ASSERT_EQ(m.load_combinations.size(), 1u);
    const auto& combo = m.load_combinations.at(LoadSetId{1});
    EXPECT_EQ(combo.overall_scale, 1.0);
    ASSERT_EQ(combo.entries.size(), 2u);
    EXPECT_EQ(combo.entries[0].first, 2.0);
    EXPECT_EQ(combo.entries[0].second, LoadSetId{11});
    EXPECT_EQ(combo.entries[1].first, 3.0);
    EXPECT_EQ(combo.entries[1].second, LoadSetId{12});

    // loads_for_set should resolve through the LOAD card
    auto loads = m.loads_for_set(LoadSetId{1});
    ASSERT_EQ(loads.size(), 2u);

    // First entry: scale = 1.0 * 2.0 = 2.0, references FORCE SID=11
    EXPECT_DOUBLE_EQ(loads[0].second, 2.0);
    ASSERT_TRUE(std::holds_alternative<ForceLoad>(*loads[0].first));
    EXPECT_EQ(std::get<ForceLoad>(*loads[0].first).sid, LoadSetId{11});

    // Second entry: scale = 1.0 * 3.0 = 3.0, references FORCE SID=12
    EXPECT_DOUBLE_EQ(loads[1].second, 3.0);
    ASSERT_TRUE(std::holds_alternative<ForceLoad>(*loads[1].first));
    EXPECT_EQ(std::get<ForceLoad>(*loads[1].first).sid, LoadSetId{12});
}

TEST(BdfParser, LoadCardDirectLookupStillWorksWithoutLoadCard) {
    // Without a LOAD card, loads_for_set should still return loads directly
    // with scale factor 1.0
    const std::string bdf = R"(
BEGIN BULK
FORCE,5,2,,1.0,1.0,0.0,0.0
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    auto loads = m.loads_for_set(LoadSetId{5});
    ASSERT_EQ(loads.size(), 1u);
    EXPECT_DOUBLE_EQ(loads[0].second, 1.0);
    ASSERT_TRUE(std::holds_alternative<ForceLoad>(*loads[0].first));
}

TEST(Model, SpcsForSetReturnsMatchingSpcs) {
    Model m = make_simple_model();
    auto spcs = m.spcs_for_set(SpcSetId{1});
    ASSERT_EQ(spcs.size(), 1u);
    EXPECT_EQ(spcs[0]->node.value, 1);
}

TEST(Model, SpcsForSetReturnsEmptyForUnknownSet) {
    Model m = make_simple_model();
    auto spcs = m.spcs_for_set(SpcSetId{999});
    EXPECT_TRUE(spcs.empty());
}

// ── Formulation selection parsing ─────────────────────────────────────────────

TEST(BdfParser, PsolidIsopEas) {
    // PSOLID field f[6] == "EAS" → SolidFormulation::EAS
    const std::string bdf = R"(
BEGIN BULK
PSOLID,1,1,0,,,EAS
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.properties.size(), 1u);
    const PSolid& ps = std::get<PSolid>(m.properties.at(PropertyId{1}));
    EXPECT_EQ(ps.isop, SolidFormulation::EAS);
}

TEST(BdfParser, PsolidIsopSri) {
    // PSOLID field f[6] == "SRI" → SolidFormulation::SRI
    const std::string bdf = R"(
BEGIN BULK
PSOLID,1,1,0,,,SRI
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.properties.size(), 1u);
    const PSolid& ps = std::get<PSolid>(m.properties.at(PropertyId{1}));
    EXPECT_EQ(ps.isop, SolidFormulation::SRI);
}

TEST(BdfParser, PsolidDefaultIsopEas) {
    // PSOLID without ISOP field → default SolidFormulation::EAS
    const std::string bdf = R"(
BEGIN BULK
PSOLID,1,1
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.properties.size(), 1u);
    const PSolid& ps = std::get<PSolid>(m.properties.at(PropertyId{1}));
    EXPECT_EQ(ps.isop, SolidFormulation::EAS);
}

TEST(BdfParser, PsolidIsopAndIntegrationOptions) {
    // ISOP: blank, REDUCED and 0 select the enhanced-strain element, FULL
    // and 1 the standard displacement element.  IN: THREE (or 3) selects 3x3x3, TWO,
    // BUBBLE, 0 and blank 2x2x2.  Other values are input errors.
    const auto parse = [](const std::string &psolid) {
        const Model m = BdfParser::parse_string("BEGIN BULK\n" + psolid + "\nENDDATA\n");
        return std::get<PSolid>(m.properties.at(PropertyId{1}));
    };
    EXPECT_EQ(parse("PSOLID,1,1,0,,,REDUCED").isop, SolidFormulation::EAS);
    EXPECT_EQ(parse("PSOLID,1,1,0,,,FULL").isop, SolidFormulation::Full);
    EXPECT_EQ(parse("PSOLID,1,1,0,2,,1").isop, SolidFormulation::Full);  // MSC integer form
    EXPECT_EQ(parse("PSOLID,1,1,0,2,,0").isop, SolidFormulation::EAS);
    EXPECT_EQ(parse("PSOLID,1,1,0,THREE").integration_order, 3);
    EXPECT_EQ(parse("PSOLID,1,1,0,3,,FULL").integration_order, 3);
    for (const char *in : {"TWO", "BUBBLE", "0", "2"})
        EXPECT_EQ(parse(std::string("PSOLID,1,1,0,") + in).integration_order, 2) << in;
    EXPECT_EQ(parse("PSOLID,1,1").integration_order, 2);
    EXPECT_THROW((void)parse("PSOLID,1,1,0,SMEAR"), ParseError);
    EXPECT_THROW((void)parse("PSOLID,1,1,0,,,BOGUS"), ParseError);
}

TEST(BdfParser, Ctetra10Nodes) {
    // CTETRA with 10 node IDs → ElementType::CTETRA10
    const std::string bdf =
        "BEGIN BULK\n"
        "CTETRA         1       1       1       2       3       4       5       6\n"
        "+              7       8       9      10\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CTETRA10);
    ASSERT_EQ(e.nodes.size(), 10u);
    EXPECT_EQ(e.nodes[0].value, 1);
    EXPECT_EQ(e.nodes[9].value, 10);
}

TEST(BdfParser, Ctetra4NodesStillCtetra4) {
    // CTETRA with 4 nodes → ElementType::CTETRA4 (existing behavior unchanged)
    const std::string bdf =
        "BEGIN BULK\n"
        "CTETRA         1       1       1       2       3       4\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    EXPECT_EQ(m.elements[0].type, ElementType::CTETRA4);
    ASSERT_EQ(m.elements[0].nodes.size(), 4u);
}

TEST(BdfParser, CpentaWithMidsideGridsIsCpenta15AndKeepsBlankSlots) {
    // 15 slots in small field over two continuations; G8 and G12 blank.
    // The element is a CPENTA15 with NodeId{0} in the omitted slots, so
    // every later slot keeps its position (G13 stays the G4-G5 midside).
    const std::string bdf =
        "BEGIN BULK\n"
        "CPENTA         7       1       1       2       3       4       5       6\n"
        "+             11              13      14      15              17      18\n"
        "+             19\n"
        "CPENTA         8       1       1       2       3       4       5       6\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 2u);
    const ElementData& e = m.elements[0];
    EXPECT_EQ(e.type, ElementType::CPENTA15);
    ASSERT_EQ(e.nodes.size(), 15u);
    const std::array<int, 15> expected{1, 2, 3, 4, 5, 6, 11, 0, 13, 14, 15, 0, 17, 18, 19};
    for (std::size_t i = 0; i < 15; ++i)
        EXPECT_EQ(e.nodes[i].value, expected[i]) << "G" << i + 1;
    EXPECT_EQ(m.elements[1].type, ElementType::CPENTA6);
    EXPECT_EQ(m.elements[1].nodes.size(), 6u);
}

TEST(BdfParser, CpentaWithoutACornerOrWithExtraGridsIsRejected) {
    EXPECT_THROW((void)BdfParser::parse_string(
                     "BEGIN BULK\nCPENTA,1,1,1,2,,4,5,6\n,7\nENDDATA\n"),
                 ParseError);
    EXPECT_THROW((void)BdfParser::parse_string(
                     "BEGIN BULK\nCPENTA,1,1,1,2,3,4,5,6\n,7,8,9,10,11,12,13,14\n,15,16\nENDDATA\n"),
                 ParseError);
}

TEST(BdfParser, Pload4OnATriangularCpentaFaceLeavesG34Blank) {
    // Nastran selects a CPENTA triangle by G1 alone.  G3/G4 without G1 is
    // still an error.
    Model m = BdfParser::parse_string("BEGIN BULK\nPLOAD4,5,17,8.0,,,,101\nENDDATA\n");
    ASSERT_EQ(m.loads.size(), 1u);
    const Pload4Load& pl = std::get<Pload4Load>(m.loads[0]);
    ASSERT_TRUE(pl.face_node1.has_value());
    EXPECT_EQ(pl.face_node1->value, 101);
    EXPECT_FALSE(pl.face_node34.has_value());
    EXPECT_THROW((void)BdfParser::parse_string("BEGIN BULK\nPLOAD4,5,17,8.0,,,,,104\nENDDATA\n"),
                 ParseError);
}

TEST(BdfParser, ShellFormulationParamsAreKeptButDoNotChangeTheShell) {
    // PARAM,SHELLFORM (vibestran's former switch) and MYSTRAN's QUAD4TYP are
    // accepted and recorded, but every CQUAD4 is MITC4+/D: two decks that
    // differ only in these PARAMs give the same element stiffness.
    const std::string base = R"(
BEGIN BULK
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.2,1.,0.1
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
MAT1,1,2.0E7,,0.3
PSHELL,1,1,0.1,1,,1
)";
    const Model plain = BdfParser::parse_string(base + "ENDDATA\n");
    const Model tagged = BdfParser::parse_string(
        base + "PARAM,SHELLFORM,MINDLIN\nPARAM,QUAD4TYP,MITC4\nENDDATA\n");
    EXPECT_EQ(tagged.params.at("SHELLFORM"), "MINDLIN");
    EXPECT_EQ(tagged.params.at("QUAD4TYP"), "MITC4");
    const auto k1 = make_element(plain.elements[0], plain)->stiffness_matrix();
    const auto k2 = make_element(tagged.elements[0], tagged)->stiffness_matrix();
    EXPECT_EQ((k1 - k2).cwiseAbs().maxCoeff(), 0.0);
}

TEST(BdfParser, PshellContinuationAndShellOrientationFields) {
    const std::string bdf = R"(
BEGIN BULK
MAT1,1,2.0E7,,0.3
MAT1,2,4.0E7,,0.3
MAT1,3,6.0E7,,0.3
MAT1,4,8.0E7,,0.3
PSHELL,10,1,0.2,2,1.5,3,0.9,2.25
+, -0.12, 0.08, 4
CQUAD4,5,10,1,2,3,4,30.,0.015
CTRIA3,6,10,1,2,3,42,0.02
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);

    const PShell& ps = std::get<PShell>(m.properties.at(PropertyId{10}));
    EXPECT_EQ(ps.mid1, MaterialId{1});
    EXPECT_EQ(ps.mid2, MaterialId{2});
    EXPECT_EQ(ps.mid3, MaterialId{3});
    EXPECT_EQ(ps.mid4, MaterialId{4});
    EXPECT_DOUBLE_EQ(ps.t, 0.2);
    EXPECT_DOUBLE_EQ(ps.twelveI_t3, 1.5);
    EXPECT_DOUBLE_EQ(ps.tst, 0.9);
    EXPECT_DOUBLE_EQ(ps.nsm, 2.25);
    EXPECT_DOUBLE_EQ(ps.z1, -0.12);
    EXPECT_DOUBLE_EQ(ps.z2, 0.08);

    ASSERT_EQ(m.elements.size(), 2u);
    const ElementData& quad = m.elements[0];
    EXPECT_EQ(quad.type, ElementType::CQUAD4);
    ASSERT_TRUE(quad.theta.has_value());
    EXPECT_NEAR(*quad.theta, 30.0, 1e-12);
    ASSERT_FALSE(quad.mcid.has_value());
    EXPECT_DOUBLE_EQ(quad.zoffs, 0.015);

    const ElementData& tria = m.elements[1];
    EXPECT_EQ(tria.type, ElementType::CTRIA3);
    ASSERT_FALSE(tria.theta.has_value());
    ASSERT_TRUE(tria.mcid.has_value());
    EXPECT_EQ(*tria.mcid, CoordId{42});
    EXPECT_DOUBLE_EQ(tria.zoffs, 0.02);
}

// ── Fixed-width (small-field) format tests ──────────────────────────────────
// These test the more common BDF style seen in production, where cards use
// fixed 8-character columns and continuation lines have blank first fields.

TEST(BdfParser, BlankLabelContinuation_CHEXA) {
    // CHEXA with 8 nodes: first 6 on parent line, last 2 on blank-label continuation
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  SPC = 1
BEGIN BULK
GRID           1              0.      0.      0.
GRID           2              1.      0.      0.
GRID           3              1.      1.      0.
GRID           4              0.      1.      0.
GRID           5              0.      0.      1.
GRID           6              1.      0.      1.
GRID           7              1.      1.      1.
GRID           8              0.      1.      1.
MAT1           1 2.0E+07              .3
PSOLID         1       1
CHEXA          1       1       1       2       3       4       5       6
               7       8
SPC1           1  123456       1       2       3       4       5       6
               7       8
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    EXPECT_EQ(m.elements[0].type, ElementType::CHEXA8);
    ASSERT_EQ(m.elements[0].nodes.size(), 8u);
    EXPECT_EQ(m.elements[0].nodes[6].value, 7);
    EXPECT_EQ(m.elements[0].nodes[7].value, 8);
    // SPC1 with blank-label continuation should have all 8 nodes
    EXPECT_EQ(m.spcs.size(), 8u);
}

TEST(BdfParser, BlankLabelContinuation_SPC1_Long) {
    // SPC1 with multiple blank-label continuation lines (production-style)
    const std::string bdf = R"(
BEGIN BULK
GRID           1              0.      0.      0.
GRID           2              1.      0.      0.
GRID           3              2.      0.      0.
GRID           4              3.      0.      0.
GRID           5              4.      0.      0.
GRID           6              5.      0.      0.
GRID           7              6.      0.      0.
GRID           8              7.      0.      0.
GRID           9              8.      0.      0.
GRID          10              9.      0.      0.
GRID          11             10.      0.      0.
GRID          12             11.      0.      0.
GRID          13             12.      0.      0.
GRID          14             13.      0.      0.
GRID          15             14.      0.      0.
GRID          16             15.      0.      0.
GRID          17             16.      0.      0.
SPC1           1     123       1       2       3       4       5       6
               7       8       9      10      11      12      13      14
              15      16      17
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    EXPECT_EQ(m.spcs.size(), 17u);
}

TEST(BdfParser, FixedWidth_CPENTA6) {
    // CPENTA with 6 nodes in fixed-width format (no continuation needed)
    const std::string bdf = R"(
BEGIN BULK
GRID           1              0.      0.      0.
GRID           2              1.      0.      0.
GRID           3              .5  .86603      0.
GRID           4              0.      0.      1.
GRID           5              1.      0.      1.
GRID           6              .5  .86603      1.
MAT1           1 2.0E+07              .3
PSOLID         1       1
CPENTA         1       1       1       2       3       4       5       6
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.elements.size(), 1u);
    EXPECT_EQ(m.elements[0].type, ElementType::CPENTA6);
    ASSERT_EQ(m.elements[0].nodes.size(), 6u);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(m.elements[0].nodes[i].value, i + 1);
}

TEST(BdfParser, FixedWidth_CORD2C_WithBlankContinuation) {
    // CORD2C spanning two lines with blank-label continuation (production-style)
    const std::string bdf = R"(
BEGIN BULK
CORD2C         2              0.      0.      0.      1.      0.      0.
              0.      1.      0.
GRID           1       2     .01      0.      0.       2
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.coord_systems.count(CoordId{2}), 1u);
    EXPECT_EQ(m.coord_systems.at(CoordId{2}).type, CoordType::Cylindrical);
    // Node 1: CP was 2 (cylindrical) but resolve_coordinates() transforms to
    // basic and clears CP to 0. CD should remain 2.
    ASSERT_EQ(m.nodes.count(NodeId{1}), 1u);
    EXPECT_EQ(m.nodes.at(NodeId{1}).cp.value, 0); // resolved to basic
    EXPECT_EQ(m.nodes.at(NodeId{1}).cd.value, 2);
    // CORD2C 2 has z-axis along basic X (A=origin, B=(1,0,0)).
    // For cylindrical (r=0.01, θ=0°, z=0), the r-direction at θ=0 is in the
    // local x-direction (defined by C=(0,1,0) projected onto the plane perp to
    // local z). So basic position = (z=0, r*cos0=0.01, 0) → (0, 0.01, 0).
    EXPECT_NEAR(m.nodes.at(NodeId{1}).position.x, 0.0, 1e-10);
    EXPECT_NEAR(m.nodes.at(NodeId{1}).position.y, 0.01, 1e-10);
    EXPECT_NEAR(m.nodes.at(NodeId{1}).position.z, 0.0, 1e-10);
}

TEST(BdfParser, TemperatureLoadCaseControl) {
    // TEMPERATURE(LOAD) = N should be parsed into SubCase.temp_load_set
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  SPC = 1
  TEMPERATURE(LOAD) = 3
BEGIN BULK
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.analysis.subcases.size(), 1u);
    EXPECT_EQ(m.analysis.subcases[0].temp_load_set, 3);
}

TEST(BdfParser, TempLoadCaseControl) {
    // TEMP(LOAD) = N (short form) should also work
    const std::string bdf = R"(
SOL 101
CEND
SUBCASE 1
  SPC = 1
  TEMP(LOAD) = 5
BEGIN BULK
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.analysis.subcases.size(), 1u);
    EXPECT_EQ(m.analysis.subcases[0].temp_load_set, 5);
}

TEST(BdfParser, TemperatureWithoutQualifierIsBoth) {
    // TEMPERATURE = N and TEMP = N mean TEMPERATURE(BOTH) = N, which selects
    // the thermal load set; TEMPERATURE(MATERIAL) does not, and a global
    // request is inherited by the subcases.
    const Model m = BdfParser::parse_string(R"(
SOL 101
CEND
TEMPERATURE = 4
SUBCASE 1
SUBCASE 2
  TEMP = 211
SUBCASE 3
  TEMPERATURE(BOTH) = 7
SUBCASE 4
  TEMPERATURE(MATERIAL) = 9
BEGIN BULK
ENDDATA
)");
    ASSERT_EQ(m.analysis.subcases.size(), 4u);
    EXPECT_EQ(m.analysis.subcases[0].temp_load_set, 4);
    EXPECT_EQ(m.analysis.subcases[1].temp_load_set, 211);
    EXPECT_EQ(m.analysis.subcases[2].temp_load_set, 7);
    EXPECT_EQ(m.analysis.subcases[3].temp_load_set, 4);
}

TEST(BdfParser, FixedWidth_GRID_NastranReals) {
    // Nastran-style real numbers in fixed-width GRID: no leading zero, trailing dot,
    // adjacent values without spaces (packed fields). Exact doublet.bdf column layout.
    //                1234567812345678123456781234567812345678123456781234567812345678
    const std::string bdf =
        "BEGIN BULK\n"
        "GRID           1       012.39486      0.1.968863\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const auto& n = m.nodes.at(NodeId{1});
    EXPECT_EQ(n.cp.value, 0);
    EXPECT_NEAR(n.position.x, 12.39486, 1e-4);
    EXPECT_NEAR(n.position.y, 0.0, 1e-12);
    EXPECT_NEAR(n.position.z, 1.968863, 1e-5);
}

TEST(BdfParser, FixedWidth_MAT1_WithAlpha) {
    // MAT1 with thermal expansion and TREF in fixed-width format
    const std::string bdf = R"(
BEGIN BULK
MAT1           1  81700.            .243    2.93.0000065     20.
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.materials.size(), 1u);
    const Mat1& mat = m.materials.at(MaterialId{1});
    EXPECT_NEAR(mat.E, 81700.0, 1e-6);
    EXPECT_NEAR(mat.nu, 0.243, 1e-6);
    EXPECT_NEAR(mat.rho, 2.93, 1e-6);
    EXPECT_NEAR(mat.A, 0.0000065, 1e-10);
    EXPECT_NEAR(mat.ref_temp, 20.0, 1e-6);
}

// ── Large-field KEYWORD* format (standard MSC Nastran) ──────────────────────

TEST(BdfParser, LargeFieldGridStar_WithContinuation) {
    // Standard MSC Nastran large-field format: keyword ends with '*' (e.g. GRID*)
    // and continuation starts with '*'.  The Mecway-generated test file uses this
    // convention.  Fields are 16 chars wide, so a two-line GRID* card fully
    // captures ID, CP, X1, X2, X3, CD.
    // Large-field layout (80-column): keyword(8) + 4×field(16) + cont(8)
    // cols 0-7:   GRID*
    // cols 8-23:  node ID (right-justified)
    // cols 24-39: CP
    // cols 40-55: X1
    // cols 56-71: X2  ← continuation marker occupies col 72
    // line 2: *-marker(8) + X3(16) + CD(16)
    const std::string bdf =
        "BEGIN BULK\n"
        "GRID*                  7               0        3.000000        4.000000*\n"
        "*               5.000000               0\n"
        "ENDDATA\n";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.nodes.size(), 1u);
    const GridPoint& n = m.nodes.at(NodeId{7});
    EXPECT_DOUBLE_EQ(n.position.x, 3.0);
    EXPECT_DOUBLE_EQ(n.position.y, 4.0);
    EXPECT_DOUBLE_EQ(n.position.z, 5.0);
}

TEST(BdfParser, GlobalCaseControlNoSubcase) {
    // Some solvers (e.g. Mecway) emit case control entries at the global level
    // without an explicit SUBCASE block.  These entries must be applied to the
    // default subcase so METHOD/SPC/DISPLACEMENT take effect.
    const std::string bdf = R"(
SOL 103
CEND
METHOD = 5
SPC = 2
DISPLACEMENT = ALL
BEGIN BULK
MAT1,1,2.0E7,,0.3,1.0
PSHELL,1,1,0.1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
SPC1,2,123456,1,2,3,4
EIGRL,5,,,4
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.analysis.subcases.size(), 1u);
    const SubCase& sc = m.analysis.subcases[0];
    // METHOD = 5 and SPC = 2 from global case control must be applied
    EXPECT_EQ(sc.eigrl_id, 5);
    EXPECT_EQ(sc.spc_set.value, 2);
    EXPECT_TRUE(sc.disp_print);
}

TEST(BdfParser, CaseControlAbbreviationsMapToCanonicalCommands) {
    // Nastran accepts case-control commands shortened to four or more
    // characters.  Each abbreviation must drive exactly the same request as
    // its long form, including per-subcase scoping, modifiers, and NONE.
    const std::string bdf = R"(
SOL 101
CEND
DISP = ALL
SPCF(PLOT) = ALL
METH = 7
SUBCASE 1
  LOAD = 1
  SPC = 1
  STRE(PLOT,CORNER) = ALL
  STRA = ALL
SUBCASE 2
  LOAD = 1
  SPC = 1
  DISPL = NONE
  ELSTRESS = ALL
  MPCFORCE = ALL
BEGIN BULK
GRID,1,,0.,0.,0.
ENDDATA
)";
    const Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.analysis.subcases.size(), 2u);

    const SubCase& sc1 = m.analysis.subcases[0];
    EXPECT_TRUE(sc1.disp_print);           // DISP inherited from global
    EXPECT_FALSE(sc1.spc_force_print);     // SPCF(PLOT): plot channel only
    EXPECT_TRUE(sc1.spc_force_plot);
    EXPECT_EQ(sc1.eigrl_id, 7);            // METH
    EXPECT_FALSE(sc1.stress_print);        // STRE(PLOT,CORNER)
    EXPECT_TRUE(sc1.stress_plot);
    EXPECT_TRUE(sc1.stress_corner_plot);
    EXPECT_TRUE(sc1.strain_print);         // STRA is STRAIN, not STRESS
    EXPECT_EQ(sc1.spc_set.value, 1);
    EXPECT_EQ(sc1.mpc_set.value, 0);

    const SubCase& sc2 = m.analysis.subcases[1];
    EXPECT_FALSE(sc2.disp_print);          // DISPL = NONE overrides global
    EXPECT_FALSE(sc2.disp_plot);
    EXPECT_TRUE(sc2.stress_print);         // ELSTRESS alias
    EXPECT_FALSE(sc2.strain_print);
    // MPCFORCE is an output request, not an MPC set selection.
    EXPECT_EQ(sc2.mpc_set.value, 0);
    EXPECT_TRUE(sc2.mpc_force_print);
}

TEST(BdfParser, ElementForceRequests) {
    const Model m = BdfParser::parse_string(R"(
SOL 101
CEND
SUBCASE 1
  ELFORCE(BOTH) = ALL
SUBCASE 2
  FORCE(PRINT,CORNER) = ALL
SUBCASE 3
  FORC = ALL
  FORCE = NONE
BEGIN BULK
GRID,1,,0.,0.,0.
ENDDATA
)");
    ASSERT_EQ(m.analysis.subcases.size(), 3u);
    EXPECT_TRUE(m.analysis.subcases[0].force_print);
    // The location option is fixed by the first subcase, whose ELFORCE(BOTH)
    // gives none, so the run is CENTER; subcase 2's CORNER is ignored.
    EXPECT_FALSE(m.analysis.subcases[0].force_corner);
    EXPECT_TRUE(m.analysis.subcases[1].force_print);
    EXPECT_FALSE(m.analysis.subcases[1].force_corner);
    EXPECT_FALSE(m.analysis.subcases[2].force_print);
    EXPECT_FALSE(m.analysis.subcases[2].force_corner);
}

TEST(BdfParser, MpcforceAndGpforceRequests) {
    const Model m = BdfParser::parse_string(R"(
SOL 101
CEND
SUBCASE 1
  MPCFORCES(PLOT) = ALL
  GPFO = ALL
SUBCASE 2
  MPCF = ALL
  GPFORCE = NONE
BEGIN BULK
GRID,1,,0.,0.,0.
ENDDATA
)");
    ASSERT_EQ(m.analysis.subcases.size(), 2u);
    EXPECT_FALSE(m.analysis.subcases[0].mpc_force_print);
    EXPECT_TRUE(m.analysis.subcases[0].mpc_force_plot);
    EXPECT_TRUE(m.analysis.subcases[0].gpforce_print);
    EXPECT_EQ(m.analysis.subcases[0].mpc_set.value, 0);
    EXPECT_TRUE(m.analysis.subcases[1].mpc_force_print);
    EXPECT_FALSE(m.analysis.subcases[1].gpforce_print);
}

TEST(BdfParser, LegacySol3SelectsModalAnalysis) {
    const Model model = BdfParser::parse_string(
        "SOL 3\nCEND\nBEGIN BULK\nENDDATA\n");
    EXPECT_EQ(model.analysis.sol, SolutionType::Modal);
}

TEST(BdfParser, UnsupportedSolutionDoesNotFallBackToStatic) {
    EXPECT_THROW({
        const Model ignored = BdfParser::parse_string(
            "SOL 105\nCEND\nBEGIN BULK\nENDDATA\n");
        (void)ignored;
    }, ParseError);
}

TEST(BdfParser, TEMPD_StoredInModel) {
    // TEMPD cards should populate model.tempd map
    const std::string bdf = R"(
BEGIN BULK
TEMPD          1     20.
TEMPD          2     60.
ENDDATA
)";
    Model m = BdfParser::parse_string(bdf);
    ASSERT_EQ(m.tempd.size(), 2u);
    EXPECT_NEAR(m.tempd.at(1), 20.0, 1e-12);
    EXPECT_NEAR(m.tempd.at(2), 60.0, 1e-12);
}

TEST(BdfParser, SnormKeepsGridCoordinateSystemAndNormal) {
    const Model m = BdfParser::parse_string(R"(
BEGIN BULK
CORD2R,3,0,0.,0.,0.,0.,0.,1.,1.,0.,0.
GRID,7,,1.,0.,0.
SNORM,7,3,0.5,-1.,2.
ENDDATA
)");
    ASSERT_EQ(m.snorms.size(), 1u);
    const Snorm &sn = m.snorms.at(NodeId{7});
    EXPECT_EQ(sn.grid.value, 7);
    EXPECT_EQ(sn.cid.value, 3);
    EXPECT_DOUBLE_EQ(sn.n.x, 0.5);
    EXPECT_DOUBLE_EQ(sn.n.y, -1.0);
    EXPECT_DOUBLE_EQ(sn.n.z, 2.0);
    EXPECT_THROW((void)BdfParser::parse_string(
                     "BEGIN BULK\nGRID,7,,1.,0.,0.\nSNORM,7,4,0.,0.,1.\nENDDATA\n"),
                 ParseError);
}

// ── Strict numeric fields ────────────────────────────────────────────────────

namespace {
// The ParseError message for a deck, or "" if it parsed.
std::string parse_error_of(const std::string &bdf) {
    try {
        (void)BdfParser::parse_string(bdf);
    } catch (const ParseError &e) {
        return e.what();
    }
    return {};
}
} // namespace

TEST(BdfParser, BlankInsideFieldIsNullNotTerminator) {
    // Fortran NASTRAN ignores blanks inside a field, so "12 456" is DOFs
    // 1,2,4,5,6. Truncating at the blank would silently drop rotations.
    const Model m = BdfParser::parse_string(R"(
BEGIN BULK
GRID,1,,0.,0.,0.
SPC1,1,12 456,1
ENDDATA
)");
    ASSERT_EQ(m.spcs.size(), 1u);
    EXPECT_EQ(m.spcs[0].dofs.mask, DofSet::from_nastran_string("12456").mask);
}

TEST(BdfParser, ParamRealUsesImplicitExponent) {
    // 1.+7 is 1e7, not 1.0 (the prefix std::stod would have read).
    const Model m = BdfParser::parse_string(R"(
BEGIN BULK
PARAM,MAXRATIO,1.+3
PARAM,WTMASS,2.5-3
ENDDATA
)");
    const auto policy = build_factor_ratio_check_policy(m, "test", "KLL");
    EXPECT_DOUBLE_EQ(policy.maxratio, 1.0e3);
    EXPECT_DOUBLE_EQ(*m.param_real("WTMASS"), 2.5e-3);
}

TEST(BdfParser, MalformedNumericParamIsReportedWithLine) {
    const std::string msg = parse_error_of(R"(BEGIN BULK
GRID,1,,0.,0.,0.
PARAM,WTMASS,abc
ENDDATA
)");
    EXPECT_NE(msg.find("Line 3"), std::string::npos) << msg;
    EXPECT_NE(msg.find("PARAM,WTMASS"), std::string::npos) << msg;

    EXPECT_NE(parse_error_of("BEGIN BULK\nPARAM,BAILOUT,1.5\nENDDATA\n")
                  .find("PARAM,BAILOUT"),
              std::string::npos);
}

TEST(BdfParser, NonNumericParamsKeepTheirText) {
    // Only known numeric PARAMs are validated; others stay free text.
    const Model m = BdfParser::parse_string(
        "BEGIN BULK\nPARAM,CHECKMODE,LENIENT\nPARAM,POST,-1\nENDDATA\n");
    EXPECT_EQ(m.params.at("CHECKMODE"), "LENIENT");
    EXPECT_EQ(*m.param_integer("POST"), -1);
}

TEST(BdfParser, PartialNumericBulkFieldsAreErrors) {
    // A non-integer ID or a trailing-garbage coordinate used to parse as its
    // numeric prefix (1 and 1.5) and produce a different model.
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nGRID,1.5,,0.,0.,0.\nENDDATA\n").empty());
    EXPECT_FALSE(
        parse_error_of("BEGIN BULK\nGRID,1,,1.5abc,0.,0.\nENDDATA\n").empty());
    EXPECT_FALSE(parse_error_of(R"(BEGIN BULK
EIGRL,1,abc,,5
ENDDATA
)").empty());
}

TEST(BdfParser, IntegerInARealFieldIsAnErrorThatShowsTheFix) {
    // Nastran requires the decimal point in a real; "0" is an integer. The
    // message names the line and the corrected field.
    const std::string grid = parse_error_of("BEGIN BULK\nGRID,1,,0.,0,0.\nENDDATA\n");
    EXPECT_NE(grid.find("Line 2"), std::string::npos) << grid;
    EXPECT_NE(grid.find("'0' is not a real number"), std::string::npos) << grid;
    EXPECT_NE(grid.find("as in '0.'"), std::string::npos) << grid;

    // The point goes in the mantissa, before an exponent of either form.
    const std::string e = parse_error_of("BEGIN BULK\nMAT1,1,2E11,,.3\nENDDATA\n");
    EXPECT_NE(e.find("as in '2.E11'"), std::string::npos) << e;
    const std::string implicit = parse_error_of("BEGIN BULK\nMAT1,1,2+11,,.3\nENDDATA\n");
    EXPECT_NE(implicit.find("as in '2.+11'"), std::string::npos) << implicit;

    // Optional real fields are held to the same rule, and so are the
    // fixed-field and large-field formats.
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nMAT1,1,2.E11,,.3,7850\nENDDATA\n").empty());
    EXPECT_NE(parse_error_of("BEGIN BULK\nGRID           1               0      0.      0.\nENDDATA\n")
                  .find("'0' is not a real number"),
              std::string::npos);
    EXPECT_NE(parse_error_of("BEGIN BULK\n"
                                "GRID*                  1                               0              0.\n"
                                "*                     0.\n"
                                "ENDDATA\n")
                  .find("'0' is not a real number"),
              std::string::npos);

    // The same values with their points parse to the numbers intended.
    const Model m = BdfParser::parse_string(
        "BEGIN BULK\nGRID,1,,0.,2.+1,-3.-1\nMAT1,1,2.E11,,.3,7850.\nENDDATA\n");
    EXPECT_DOUBLE_EQ(m.nodes.at(NodeId(1)).position.y, 20.0);
    EXPECT_DOUBLE_EQ(m.nodes.at(NodeId(1)).position.z, -0.3);
    EXPECT_DOUBLE_EQ(m.materials.at(MaterialId(1)).rho, 7850.0);
}

TEST(BdfParser, NumericParamsHoldTheirNastranType) {
    // WTMASS and EPZERO are reals and need their point; COUPMASS is an
    // integer in Nastran, so 1 is valid and 1. is not.
    const std::string wtmass = parse_error_of("BEGIN BULK\nPARAM,WTMASS,1\nENDDATA\n");
    EXPECT_NE(wtmass.find("PARAM,WTMASS"), std::string::npos) << wtmass;
    EXPECT_NE(wtmass.find("decimal point"), std::string::npos) << wtmass;
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nPARAM,EPZERO,0\nENDDATA\n").empty());
    const std::string coupmass = parse_error_of("BEGIN BULK\nPARAM,COUPMASS,1.\nENDDATA\n");
    EXPECT_NE(coupmass.find("is not an integer"), std::string::npos) << coupmass;

    const Model lumped =
        BdfParser::parse_string("BEGIN BULK\nPARAM,COUPMASS,-1\nPARAM,WTMASS,1.\nENDDATA\n");
    EXPECT_TRUE(lumped.use_lumped_mass());
    EXPECT_DOUBLE_EQ(*lumped.param_real("WTMASS"), 1.0);
    EXPECT_FALSE(
        BdfParser::parse_string("BEGIN BULK\nPARAM,COUPMASS,1\nENDDATA\n").use_lumped_mass());
}

TEST(BdfParser, Rbe3WeightGroupsAreSeparatedByRealWeights) {
    // A weight is a real, which is what ends the previous group's grid list.
    const Model m = BdfParser::parse_string(R"(BEGIN BULK
RBE3,1,,10,123456,1.,123,1,2,+
+,2.5E0,12,3,4,.5,3,5
ENDDATA
)");
    ASSERT_EQ(m.rbe3s.size(), 1u);
    const auto &groups = m.rbe3s[0].weight_groups;
    ASSERT_EQ(groups.size(), 3u);
    EXPECT_DOUBLE_EQ(groups[0].weight, 1.0);
    EXPECT_EQ(groups[0].component.mask, DofSet::from_int(123).mask);
    EXPECT_EQ(groups[0].nodes, (std::vector<NodeId>{NodeId(1), NodeId(2)}));
    EXPECT_DOUBLE_EQ(groups[1].weight, 2.5);
    EXPECT_EQ(groups[1].component.mask, DofSet::from_int(12).mask);
    EXPECT_EQ(groups[1].nodes, (std::vector<NodeId>{NodeId(3), NodeId(4)}));
    EXPECT_DOUBLE_EQ(groups[2].weight, 0.5);
    EXPECT_EQ(groups[2].nodes, (std::vector<NodeId>{NodeId(5)}));

    // The UM keyword ends the weight groups: its grid/component pairs are
    // read as the dependent set, not as a weight group with weight 7.
    const Model um = BdfParser::parse_string(
        "BEGIN BULK\nRBE3,1,,10,123456,1.,123,1,2,+\n+,UM,7,123\nENDDATA\n");
    ASSERT_EQ(um.rbe3s.size(), 1u);
    EXPECT_EQ(um.rbe3s[0].weight_groups.size(), 1u);
    ASSERT_EQ(um.rbe3s[0].um.size(), 1u);
    EXPECT_EQ(um.rbe3s[0].um[0].node, NodeId(7));
}

TEST(BdfParser, Rbe3ReadsUmPairsAndAlphaWithTref) {
    // The Nastran layout: UM pairs run onto a continuation whose first data
    // field is blank, then ALPHA and TREF. Bare and quoted keywords alike.
    const Model m = BdfParser::parse_string(R"(BEGIN BULK
RBE3,1,,10,123456,1.,123,1,2,+
+,2.,123,3,+
+,UM,10,456,1,12,2,3,+
+,,3,3,,,,,+
+,"ALPHA",1.2-5,20.
ENDDATA
)");
    ASSERT_EQ(m.rbe3s.size(), 1u);
    const Rbe3 &rbe = m.rbe3s[0];
    ASSERT_EQ(rbe.weight_groups.size(), 2u);
    EXPECT_EQ(rbe.weight_groups[1].nodes, (std::vector<NodeId>{NodeId(3)}));
    ASSERT_EQ(rbe.um.size(), 4u);
    const std::vector<std::pair<int, int>> expected{{10, 456}, {1, 12}, {2, 3}, {3, 3}};
    for (size_t k = 0; k < expected.size(); ++k) {
        EXPECT_EQ(rbe.um[k].node, NodeId(expected[k].first)) << k;
        EXPECT_EQ(rbe.um[k].components.mask, DofSet::from_int(expected[k].second).mask) << k;
    }
    EXPECT_DOUBLE_EQ(rbe.alpha, 1.2e-5);
    EXPECT_DOUBLE_EQ(rbe.tref, 20.0);

    // ALPHA alone, without TREF, leaves TREF at 0.
    const Model alpha_only = BdfParser::parse_string(
        "BEGIN BULK\nRBE3,1,,10,123,1.,123,1,2,+\n+,ALPHA,1.-5\nENDDATA\n");
    EXPECT_TRUE(alpha_only.rbe3s[0].um.empty());
    EXPECT_DOUBLE_EQ(alpha_only.rbe3s[0].alpha, 1.e-5);
    EXPECT_DOUBLE_EQ(alpha_only.rbe3s[0].tref, 0.0);
}

TEST(BdfParser, Rbe3UmAndAlphaSectionsRejectMalformedData) {
    const auto error_with = [](const std::string &tail) {
        return parse_error_of("BEGIN BULK\nRBE3,1,,10,123,1.,123,1,2,+\n+," + tail +
                              "\nENDDATA\n");
    };
    EXPECT_NE(error_with("UM,1").find("UM grid 1 has no component"), std::string::npos);
    EXPECT_NE(error_with("UM,1,7").find("not a set of components"), std::string::npos);
    EXPECT_NE(error_with("UM,1,0").find("not a set of components"), std::string::npos);
    EXPECT_NE(error_with("UM").find("UM lists no grids"), std::string::npos);
    EXPECT_NE(error_with("ALPHA,1.-5,0.,UM,1,1").find("before ALPHA"), std::string::npos);
    EXPECT_NE(error_with("ALPHA").find("ALPHA has no value"), std::string::npos);
    EXPECT_NE(error_with("ALPHA,-1.-5").find("negative"), std::string::npos);
    EXPECT_NE(error_with("ALPHA,1.-5,0.,7.").find("unexpected '7.'"), std::string::npos);
    // ALPHA and TREF are reals like any other.
    EXPECT_NE(error_with("ALPHA,1.-5,20").find("decimal point"), std::string::npos);
}

TEST(Model, Rbe3UmMustNameTheCompleteDependentSet) {
    // REFC 123 has three components, so UM must list three, each a REFC
    // component of the reference grid or a Ci component of an independent
    // grid, none twice.
    const std::string head = "BEGIN BULK\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\n"
                             "GRID,10,,.5,0.,0.\nRBE3,1,,10,123,1.,12,1,2,+\n+,UM,";
    const auto validation_error = [&](const std::string &um) -> std::string {
        try {
            BdfParser::parse_string(head + um + "\nENDDATA\n").validate();
        } catch (const SolverError &e) {
            return e.what();
        }
        return {};
    };
    EXPECT_EQ(validation_error("10,3,1,12"), "");
    EXPECT_NE(validation_error("10,3,1,1").find("lists 2 dependent components but REFC has 3"),
              std::string::npos);
    EXPECT_NE(validation_error("10,3,1,13").find("grid 1 component 3 is neither"),
              std::string::npos);
    EXPECT_NE(validation_error("10,34,1,1").find("grid 10 component 4 is neither"),
              std::string::npos);
    EXPECT_NE(validation_error("10,3,1,1,1,1").find("lists grid 1 component 1 twice"),
              std::string::npos);
    EXPECT_NE(validation_error("10,3,99,12").find("99"), std::string::npos);
}



TEST(BdfParser, Rbe3RejectsAWeightWithoutAPointAndMalformedGroups) {
    // The first weight written as an integer used to be accepted as 1.0.
    const std::string integer =
        parse_error_of("BEGIN BULK\nRBE3,1,,10,123456,1,123,1,2\nENDDATA\n");
    EXPECT_NE(integer.find("decimal point"), std::string::npos) << integer;
    // Text where a weight or a grid belongs, a weight with no component set
    // and a group with no grids were skipped or dropped; they are errors.
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nRBE3,1,,10,123456,X,123,1\nENDDATA\n").empty());
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nRBE3,1,,10,123456,1.,123,1,1E3\nENDDATA\n").empty());
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nRBE3,1,,10,123456,1.\nENDDATA\n").empty());
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nRBE3,1,,10,123456,1.,123\nENDDATA\n").empty());
}

TEST(BdfParser, Rbe2AlphaIsARealThatEndsTheGridList) {
    const Model m =
        BdfParser::parse_string("BEGIN BULK\nRBE2,5,10,123456,11,12,13,1.-5\nENDDATA\n");
    ASSERT_EQ(m.rbe2s.size(), 1u);
    EXPECT_EQ(m.rbe2s[0].gm, (std::vector<NodeId>{NodeId(11), NodeId(12), NodeId(13)}));
    EXPECT_DOUBLE_EQ(m.rbe2s[0].alpha, 1e-5);
    EXPECT_DOUBLE_EQ(m.rbe2s[0].tref, 0.0);
    // Text in the grid list is an error, not a silent end of the list.
    EXPECT_FALSE(parse_error_of("BEGIN BULK\nRBE2,5,10,123456,11,X\nENDDATA\n").empty());
}

TEST(BdfParser, Rbe2ReadsAlphaAndTrefAfterAContinuedGridList) {
    const Model m = BdfParser::parse_string(R"(BEGIN BULK
RBE2,5,10,123,11,12,13,14,15,+
+,16,17,1.2-5,20.
RBE2,6,10,123456,21
ENDDATA
)");
    ASSERT_EQ(m.rbe2s.size(), 2u);
    EXPECT_EQ(m.rbe2s[0].gm.size(), 7u);
    EXPECT_DOUBLE_EQ(m.rbe2s[0].alpha, 1.2e-5);
    EXPECT_DOUBLE_EQ(m.rbe2s[0].tref, 20.0);
    EXPECT_DOUBLE_EQ(m.rbe2s[1].alpha, 0.0);

    // Nothing may follow TREF; ALPHA is not negative; TREF is a real with
    // its point, and grids cannot follow ALPHA. An RBE2 needs a grid.
    EXPECT_NE(parse_error_of("BEGIN BULK\nRBE2,5,10,123,11,1.-5,0.,3.\nENDDATA\n")
                  .find("after ALPHA and TREF"),
              std::string::npos);
    EXPECT_NE(parse_error_of("BEGIN BULK\nRBE2,5,10,123,11,-1.-5\nENDDATA\n").find("negative"),
              std::string::npos);
    EXPECT_NE(parse_error_of("BEGIN BULK\nRBE2,5,10,123,11,1.-5,20\nENDDATA\n")
                  .find("decimal point"),
              std::string::npos);
    EXPECT_NE(parse_error_of("BEGIN BULK\nRBE2,5,10,123,11,1.-5,12\nENDDATA\n")
                  .find("decimal point"),
              std::string::npos);
    EXPECT_NE(parse_error_of("BEGIN BULK\nRBE2,5,10,123\nENDDATA\n").find("no dependent grids"),
              std::string::npos);
}

TEST(BdfParser, CaseControlIdMustBeInteger) {
    const std::string msg = parse_error_of(R"(SOL 101
CEND
SUBCASE 1
  LOAD = X
BEGIN BULK
ENDDATA
)");
    EXPECT_NE(msg.find("LOAD"), std::string::npos) << msg;
    EXPECT_NE(msg.find("'X'"), std::string::npos) << msg;
}

TEST(Model, ParamAccessorsRejectMalformedProgrammaticValues) {
    // A Model built outside the parser can still hold bad text; the accessors
    // refuse it instead of treating it as absent.
    Model m;
    m.params["WTMASS"] = "0.5x";
    m.params["BAILOUT"] = "  ";
    EXPECT_THROW((void)m.param_real("WTMASS"), SolverError);
    EXPECT_FALSE(m.param_integer("BAILOUT"));
    EXPECT_FALSE(m.param_integer("COUPMASS"));
    m.params["COUPMASS"] = "-1";
    EXPECT_TRUE(m.use_lumped_mass());
    // A real without its decimal point is refused like any malformed real.
    m.params["WTMASS"] = "2";
    EXPECT_THROW((void)m.param_real("WTMASS"), SolverError);
}
