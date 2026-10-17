// src/io/bdf_parser.cpp
// Nastran BDF parser supporting small-field (8-char), large-field (16-char),
// and free-field (comma-separated) formats. Handles continuation cards,
// case control section, and bulk data section.

#include "io/bdf_parser.hpp"
#include "core/coord_sys.hpp"
#include "core/logger.hpp"
#include "core/numbers.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_set>

namespace vibestran {

namespace {

[[nodiscard]] std::string extract_case_control_keyword(std::string_view line) {
  const size_t end = line.find_first_of(" =(,\t");
  std::string keyword(line.substr(0, end));
  while (!keyword.empty() &&
         std::isspace(static_cast<unsigned char>(keyword.back()))) {
    keyword.pop_back();
  }
  return keyword;
}

/// Expand an abbreviated case-control command to its canonical spelling.
///
/// Nastran accepts most case-control commands shortened to their first four
/// or more characters (DISP, STRE, SPCF, METH, ...).  Only commands whose
/// four-character prefix is unambiguous among Nastran case-control commands
/// are listed; e.g. SUBCASE is omitted because SUBC also abbreviates SUBCOM.
/// Aliases (ELSTRESS) are mapped to the command they are equivalent to.
/// `line` must already be upper-case and left-trimmed; the rest of the line
/// (modifiers, '=', value) is preserved verbatim.
[[nodiscard]] std::string
canonicalize_case_control_command(const std::string &line) {
  const size_t end = line.find_first_of(" =(,\t");
  const std::string word = line.substr(0, end);
  if (word.size() < 4)
    return line;

  struct Command {
    std::string_view canonical;
    std::string_view alias;
  };
  static constexpr std::array<Command, 16> kCommands{{
      {"DISPLACEMENT", "DISPLACEMENT"},
      {"EIGENVECTOR", "EIGENVECTOR"},
      {"VECTOR", "VECTOR"},
      {"STRESS", "STRESS"},
      {"STRESS", "ELSTRESS"},
      {"STRAIN", "STRAIN"},
      {"GPSTRESS", "GPSTRESS"},
      {"SPCFORCES", "SPCFORCES"},
      {"MPCFORCES", "MPCFORCES"},
      {"GPFORCE", "GPFORCE"},
      {"FORCE", "FORCE"},
      {"FORCE", "ELFORCE"},
      {"METHOD", "METHOD"},
      {"ANALYSIS", "ANALYSIS"},
      {"THERMAL", "THERMAL"},
      {"LABEL", "LABEL"},
  }};
  const auto match = std::find_if(
      kCommands.begin(), kCommands.end(), [&word](const Command &cmd) {
        return word.size() <= cmd.alias.size() && cmd.alias.starts_with(word);
      });
  if (match == kCommands.end())
    return line;
  const std::string rest =
      (end == std::string::npos) ? std::string{} : line.substr(end);
  return std::string(match->canonical) + rest;
}

[[nodiscard]] std::string join_keywords(const std::set<std::string> &keywords) {
  std::string joined;
  bool first = true;
  for (const auto &keyword : keywords) {
    if (!first)
      joined += ", ";
    joined += keyword;
    first = false;
  }
  return joined;
}

/// Nastran load and temperature cards (static loads, selected by LOAD or
/// TEMP(LOAD) through their SID in field 2) that vibestran does not apply.
/// DEFORM is not among them: its sets are selected by the DEFORM command, so
/// a matching SID does not mean the subcase selected it.
const std::set<std::string, std::less<>> kUnsupportedLoadCards{
    "FORCE1", "FORCE2", "GMLOAD", "LOADCYN", "MOMENT1", "MOMENT2",
    "PLOADB3", "PLOADE1", "PLOADX1", "PRESAX", "RFORCE1", "SPCD",
    "TEMPAX", "TEMPB3", "TEMPF", "TEMPP2", "TEMPP3", "TEMPRB"};

void log_unsupported_cards(const std::set<std::string> &case_control_keywords,
                           const std::set<std::string> &bulk_keywords) {
  if (case_control_keywords.empty() && bulk_keywords.empty())
    return;

  std::string message =
      "Unsupported BDF cards were ignored (unique keywords only):";
  if (!case_control_keywords.empty()) {
    message +=
        std::format("\n  Case control: {}", join_keywords(case_control_keywords));
  }
  if (!bulk_keywords.empty()) {
    message += std::format("\n  Bulk data: {}", join_keywords(bulk_keywords));
  }

  log_warn(message);
}

} // namespace

// ── ParseContext
// ──────────────────────────────────────────────────────────────

struct BdfParser::ParseContext {
  Model model;
  int line_num{0};

  // Collected TEMPD (default temperature) per set
  std::unordered_map<int, double> tempd_map;

  // Unsupported cards are deduplicated by normalized keyword and reported once
  // at the end of parsing through the logger.
  std::set<std::string> unsupported_case_control_keywords;
  std::set<std::string> unsupported_bulk_keywords;

  // GRDSET supplies CP, CD, and PS for GRIDs that leave those fields blank.
  // Defaults are applied after parsing because GRDSET may follow the GRIDs.
  struct GridBlankFields {
    bool cp{false};
    bool cd{false};
    bool ps{false};
  };
  std::unordered_map<NodeId, GridBlankFields> grid_blank_fields;
  struct GrdsetDefaults {
    CoordId cp{0};
    CoordId cd{0};
    DofSet ps;
    int line{0};
  };
  std::optional<GrdsetDefaults> grdset;

  // BAROR supplies PID, orientation (vector or G0), and OFFT for CBARs that
  // leave those fields blank; applied after parsing for the same reason.
  struct BarBlankFields {
    size_t element_index{0};
    bool pid{false};
    bool orientation{false};
    bool offt{false};
  };
  std::vector<BarBlankFields> bar_blank_fields;

  // SPOINT IDs; added to the model after parsing, since their references (and
  // the GRIDs that may clash with them) can come in any order.
  std::unordered_set<NodeId> scalar_points;

  // MPCADD names sets whose MPC cards may follow it; resolved after parsing.
  struct MpcAddCard {
    int sid{0};
    std::vector<int> sources;
    int line{0};
  };
  std::vector<MpcAddCard> mpc_adds;
  struct BarorDefaults {
    std::optional<PropertyId> pid;
    std::optional<Vec3> orientation;
    std::optional<NodeId> g0;
    std::optional<bool> orientation_in_basic;
    int line{0};
  };
  std::optional<BarorDefaults> baror;
};

// ── Public entry points
// ───────────────────────────────────────────────────────

Model BdfParser::parse_file(const std::filesystem::path &path) {
  std::ifstream f(path);
  if (!f)
    throw ParseError(std::format("Cannot open BDF file: {}", path.string()));
  return parse_stream(f);
}

Model BdfParser::parse_string(const std::string &content) {
  std::istringstream ss(content);
  return parse_stream(ss);
}

Model BdfParser::parse_stream(std::istream &in) {
  ParseContext ctx;

  // Read all lines, split into case control and bulk data sections
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) {
    // Normalize line endings
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    lines.push_back(line);
  }

  // Find SOL, BEGIN BULK, ENDDATA markers
  int begin_bulk_line = -1;
  int enddata_line = static_cast<int>(lines.size());

  for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
    std::string upper = lines[i];
    std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
    // Strip leading whitespace for keyword detection
    size_t first = upper.find_first_not_of(" \t");
    std::string_view keyword = (first == std::string::npos)
                                   ? ""
                                   : std::string_view(upper).substr(first);

    if (keyword.starts_with("BEGIN BULK") ||
        keyword.starts_with("BEGIN  BULK")) {
      begin_bulk_line = i + 1;
    } else if (keyword.starts_with("ENDDATA")) {
      enddata_line = i;
      break;
    } else if (begin_bulk_line == -1 && keyword.starts_with("SOL ")) {
      // Parse SOL in case control
      std::string num_str = std::string(keyword.substr(4));
      // trim
      size_t ns = num_str.find_first_not_of(" \t");
      if (ns != std::string::npos)
        num_str = num_str.substr(ns);
      // The solution is the first token; a name or other non-number is an
      // unsupported solution type below.
      num_str = num_str.substr(0, num_str.find_first_of(" \t,$"));
      const int sol_num = parse_integer(num_str).value_or(0);
      if (sol_num == 1 || sol_num == 101)
        ctx.model.analysis.sol = SolutionType::LinearStatic;
      else if (sol_num == 3 || sol_num == 103)
        ctx.model.analysis.sol = SolutionType::Modal;
      else if (sol_num == 153)
        ctx.model.analysis.sol = SolutionType::HeatTransferSteady;
      else
        throw ParseError(std::format(
            "Unsupported solution type in executive control: {}", num_str));
    }
  }

  if (begin_bulk_line == -1)
    begin_bulk_line = 0; // Assume entire file is bulk data

  // ── Parse case control (lines before BEGIN BULK) ─────────────────────────
  {
    // Simple tokenizer for case control
    SubCase global_sc;
    SubCase cur_sc;
    bool in_sc = false;

    auto current_subcase = [&]() -> SubCase& {
      return in_sc ? cur_sc : global_sc;
    };

    auto has_case_control_entries = [](const SubCase& sc) {
      return !sc.label.empty() ||
             sc.load_set.value != 0 ||
             sc.spc_set.value != 0 ||
             sc.mpc_set.value != 0 ||
             sc.temp_load_set != 0 ||
             sc.t_ref != 0.0 ||
             sc.disp_print || sc.disp_plot ||
             sc.has_any_stress_output() ||
             sc.spc_force_print || sc.spc_force_plot ||
             sc.mpc_force_print || sc.mpc_force_plot ||
             sc.gpforce_print || sc.gpforce_plot ||
             sc.force_print || sc.force_plot ||
             sc.eigrl_id != 0 ||
             sc.eigvec_print || sc.eigvec_plot;
    };

    auto parse_print_plot_modifiers =
        [](const std::string& keyword,
           bool default_print) -> std::pair<bool, bool> {
      bool do_print = false;
      bool do_plot = false;
      const size_t lp = keyword.find('(');
      const size_t rp = keyword.find(')');
      if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
        const std::string mods = keyword.substr(lp + 1, rp - lp - 1);
        if (mods.find("PRINT") != std::string::npos)
          do_print = true;
        if (mods.find("PLOT") != std::string::npos)
          do_plot = true;
        if (!do_print && !do_plot && default_print)
          do_print = true;
      } else if (default_print) {
        do_print = true;
      }
      return {do_print, do_plot};
    };

    // Quadrilateral stress/strain/force location (CENTER, CORNER, BILIN,
    // CUBIC, SGAGE): only one is used per run (MSC QRG; MYSTRAN agrees).  Each
    // request type keeps the last option given before the second SUBCASE
    // (global entries plus the first subcase); later subcases cannot change
    // it.  The run-wide choice is then taken from STRESS if the first subcase
    // requests stresses, else STRAIN, else FORCE, else CENTER.  A request set
    // to NONE does not count as a request.
    std::optional<bool> stress_location_is_corner;
    std::optional<bool> strain_location_is_corner;
    std::optional<bool> force_location_is_corner;
    auto note_location = [&](const std::string& keyword,
                             std::optional<bool>& location_is_corner) {
      if (in_sc && !ctx.model.analysis.subcases.empty())
        return; // second or later subcase
      const size_t lp = keyword.find('(');
      const size_t rp = keyword.find(')');
      if (lp == std::string::npos || rp == std::string::npos || rp < lp)
        return;
      const std::string mods = keyword.substr(lp + 1, rp - lp - 1);
      std::istringstream ms(mods);
      std::string tok;
      while (std::getline(ms, tok, ',')) {
        tok.erase(std::remove_if(tok.begin(), tok.end(),
                                 [](unsigned char c) { return std::isspace(c); }),
                  tok.end());
        if (tok == "CORNER" || tok == "BILIN")
          location_is_corner = true;
        else if (tok == "CENTER" || tok == "CUBIC" || tok == "SGAGE")
          location_is_corner = false;
      }
    };

    for (int i = 0; i < begin_bulk_line; ++i) {
      std::string upper = lines[i];
      std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
      // Strip comment
      size_t dlr = upper.find('$');
      if (dlr != std::string::npos)
        upper.resize(dlr);
      // Trim
      while (!upper.empty() && std::isspace((unsigned char)upper.back()))
        upper.pop_back();
      size_t first = upper.find_first_not_of(" \t");
      if (first == std::string::npos)
        continue;
      std::string kw = canonicalize_case_control_command(upper.substr(first));
      bool handled = true;
      // A set or subcase ID; a malformed one is an error, not a default.
      auto case_id = [&](const std::string &text) {
        if (const auto id = parse_integer(text))
          return *id;
        throw ParseError(std::format("Line {}: '{}' needs an integer ID, got '{}'",
                                     i + 1, kw, detail::trim_blanks(text)));
      };

      if (kw.starts_with("SUBCASE")) {
        if (in_sc)
          ctx.model.analysis.subcases.push_back(cur_sc);
        cur_sc = global_sc;
        cur_sc.id = 1;
        cur_sc.label.clear();
        in_sc = true;
        // Parse ID
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          cur_sc.id = case_id(kw.substr(eq + 1));
        } else {
          // "SUBCASE 1" form
          size_t sp = kw.find(' ');
          if (sp != std::string::npos)
            cur_sc.id = case_id(kw.substr(sp + 1));
        }
      } else if (kw.starts_with("LOAD")) {
        SubCase& sc = current_subcase();
        size_t eq = kw.find('=');
        if (eq != std::string::npos)
          sc.load_set = LoadSetId(case_id(kw.substr(eq + 1)));
      } else if (kw.starts_with("MPC") && kw.find('=') != std::string::npos
                 && !kw.starts_with("MPCADD") && !kw.starts_with("MPCF")) {
        SubCase& sc = current_subcase();
        size_t eq = kw.find('=');
        sc.mpc_set = MpcSetId(case_id(kw.substr(eq + 1)));
      } else if (kw.starts_with("SPC") && !kw.starts_with("SPCADD") &&
                 !kw.starts_with("SPCFORCE")) {
        SubCase& sc = current_subcase();
        size_t eq = kw.find('=');
        if (eq != std::string::npos)
          sc.spc_set = SpcSetId(case_id(kw.substr(eq + 1)));
      } else if (kw.starts_with("LABEL")) {
        SubCase& sc = current_subcase();
        size_t eq = kw.find('=');
        if (eq != std::string::npos)
          sc.label = kw.substr(eq + 1);
      } else if (kw.starts_with("TEMP(LOAD)") || kw.starts_with("TEMPERATURE(LOAD)")) {
        SubCase& sc = current_subcase();
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("THERMAL")) {
            sc.temp_from_heat = true;
          } else {
            sc.temp_load_set = case_id(val);
          }
        }
      } else if (kw.starts_with("TEMP(INIT)") || kw.starts_with("TEMPERATURE(INIT)")) {
        // Not used yet but consume gracefully
      } else if (const std::string_view qualifier =
                     kw.starts_with("TEMPERATURE") ? std::string_view(kw).substr(11)
                     : kw.starts_with("TEMP")      ? std::string_view(kw).substr(4)
                                                   : std::string_view{};
                 kw.starts_with("TEMP") &&
                 (qualifier.starts_with("=") || qualifier.starts_with(" ") ||
                  qualifier.starts_with("(BOTH)") ||
                  qualifier.starts_with("(MATERIAL)") ||
                  qualifier.starts_with("(MATE)"))) {
        // TEMPERATURE[(BOTH|MATERIAL)] = SID.  BOTH, the default, selects
        // the thermal load and the temperatures for material properties;
        // MATERIAL only the latter, which has no effect without
        // temperature-dependent materials.  A non-numeric value (an output
        // request in some codes) is not a temperature set and is ignored.
        SubCase& sc = current_subcase();
        const size_t eq = kw.find('=');
        if (eq != std::string::npos && !qualifier.starts_with("(MAT")) {
          std::string val = kw.substr(eq + 1);
          const size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (!val.empty() && std::isdigit(static_cast<unsigned char>(val[0])))
            sc.temp_load_set = case_id(val);
        }
      } else if (kw.starts_with("DISPLACEMENT")) {
        SubCase& sc = current_subcase();
        // Syntax: DISPLACEMENT[(PRINT[,PLOT])] = ALL|NONE|<set_id>
        // PRINT → F06/CSV output; PLOT → OP2 output.
        // No modifier is equivalent to PRINT (MSC Nastran default).
        // NONE clears both flags.
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.disp_print = false;
            sc.disp_plot  = false;
          } else {
            // Parse modifier list between '(' and ')'
            size_t lp = kw.find('(');
            size_t rp = kw.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
              std::string mods = kw.substr(lp + 1, rp - lp - 1);
              if (mods.find("PRINT") != std::string::npos) sc.disp_print = true;
              if (mods.find("PLOT")  != std::string::npos) sc.disp_plot  = true;
            } else {
              // No modifier list → PRINT (text) output only
              sc.disp_print = true;
            }
          }
        }
      } else if (kw.starts_with("METHOD")) {
        SubCase& sc = current_subcase();
        // METHOD = <sid>  — references an EIGRL card SID
        size_t eq = kw.find('=');
        if (eq != std::string::npos)
          sc.eigrl_id = case_id(kw.substr(eq + 1));
      } else if (kw.starts_with("EIGENVECTOR") || kw.starts_with("VECTOR")) {
        SubCase& sc = current_subcase();
        // EIGENVECTOR[(PRINT[,PLOT])] = ALL
        // VECTOR is an alias for EIGENVECTOR
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (!val.starts_with("NONE")) {
            size_t lp = kw.find('(');
            size_t rp = kw.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
              std::string mods = kw.substr(lp + 1, rp - lp - 1);
              if (mods.find("PRINT") != std::string::npos) sc.eigvec_print = true;
              if (mods.find("PLOT")  != std::string::npos) sc.eigvec_plot  = true;
            } else {
              sc.eigvec_print = true;
            }
          }
        }
      } else if (kw.starts_with("STRAIN")) {
        SubCase& sc = current_subcase();
        note_location(kw, strain_location_is_corner);
        // Syntax: STRAIN[(PRINT[,PLOT][,CORNER])] = ALL|NONE|<set_id>
        // No PRINT/PLOT modifier defaults to PRINT.
        // CORNER requests vertex strains in addition to the centroidal STRAIN
        // output.  STRAIN is an independent output channel from STRESS (MYSTRAN
        // semantics); PLOT is folded into the print channel because strain has
        // no OP2 output path.
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.strain_print = false;
            sc.strain_corner_print = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            const bool want = do_print || do_plot;
            sc.strain_print = sc.strain_print || want;

            const size_t lp = kw.find('(');
            const size_t rp = kw.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
              const std::string mods = kw.substr(lp + 1, rp - lp - 1);
              const bool want_corner = (mods.find("CORNER") != std::string::npos) ||
                                       (mods.find("BILIN") != std::string::npos);
              if (want_corner) {
                sc.strain_corner_print = sc.strain_corner_print || want;
              }
              // Shell strain form: FIBER (strains at Z1/Z2) or STRCUR
              // (membrane strain and curvature, the default), and SHEAR or
              // MAXS (maximum shear strain) instead of VONMISES.
              std::istringstream ms(mods);
              std::string tok;
              while (std::getline(ms, tok, ',')) {
                tok.erase(std::remove_if(tok.begin(), tok.end(),
                                         [](unsigned char c) { return std::isspace(c); }),
                          tok.end());
                if (tok == "FIBER")
                  sc.strain_fiber = true;
                else if (tok == "STRCUR")
                  sc.strain_fiber = false;
                else if (tok == "SHEAR" || tok == "MAXS")
                  sc.strain_max_shear = true;
                else if (tok == "VONMISES" || tok == "VONM")
                  sc.strain_max_shear = false;
              }
            }
          }
        }
      } else if (kw.starts_with("STRESS")) {
        SubCase& sc = current_subcase();
        note_location(kw, stress_location_is_corner);
        // Syntax: STRESS[(PRINT[,PLOT][,CORNER])] = ALL|NONE|<set_id>
        // No PRINT/PLOT modifier defaults to PRINT.
        // CORNER requests vertex stresses in addition to the centroidal STRESS
        // output for the selected channel(s).
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.stress_print = false;
            sc.stress_plot  = false;
            sc.stress_corner_print = false;
            sc.stress_corner_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            sc.stress_print = sc.stress_print || do_print;
            sc.stress_plot  = sc.stress_plot || do_plot;

            const size_t lp = kw.find('(');
            const size_t rp = kw.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
              const std::string mods = kw.substr(lp + 1, rp - lp - 1);
              const bool want_corner = (mods.find("CORNER") != std::string::npos) ||
                                       (mods.find("BILIN") != std::string::npos);
              if (want_corner) {
                sc.stress_corner_print = sc.stress_corner_print || do_print;
                sc.stress_corner_plot = sc.stress_corner_plot || do_plot;
              }
            }
          }
        }
      } else if (kw.starts_with("FORCE") || kw.starts_with("ELFORCE")) {
        SubCase& sc = current_subcase();
        note_location(kw, force_location_is_corner);
        // Syntax: FORCE[(PRINT,PLOT,CORNER|BILIN|CENTER,BOTH|ENGR|NODE)] =
        // ALL|NONE|<set_id>; ELFORCE is an alias.  Engineering element
        // forces are written; CORNER adds shell corner rows.
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.force_print = false;
            sc.force_plot = false;
            sc.force_corner = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            sc.force_print = sc.force_print || do_print;
            sc.force_plot = sc.force_plot || do_plot;
            const size_t lp = kw.find('(');
            const size_t rp = kw.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
              const std::string mods = kw.substr(lp + 1, rp - lp - 1);
              if (mods.find("CORNER") != std::string::npos ||
                  mods.find("BILIN") != std::string::npos)
                sc.force_corner = true;
            }
          }
        }
      } else if (kw.starts_with("GPSTRESS")) {
        SubCase& sc = current_subcase();
        // Syntax: GPSTRESS[(PRINT[,PLOT])] = ALL|NONE|<set_id>
        // Requests stress output at the element grid points, including midside
        // nodes when they exist.
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos)
            val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.gpstress_print = false;
            sc.gpstress_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            sc.gpstress_print = sc.gpstress_print || do_print;
            sc.gpstress_plot = sc.gpstress_plot || do_plot;
          }
        }
      } else if (kw.starts_with("MPCFORCE") || kw.starts_with("GPFORCE")) {
        SubCase& sc = current_subcase();
        // Syntax: MPCFORCE[(PRINT[,PLOT])] = ALL|NONE|<set_id>  (MPCFORCES is
        // an alias) and GPFORCE[(PRINT[,PLOT])] = ALL|NONE|<set_id>.
        const bool gp = kw.starts_with("GPFORCE");
        bool& want_print = gp ? sc.gpforce_print : sc.mpc_force_print;
        bool& want_plot = gp ? sc.gpforce_plot : sc.mpc_force_plot;
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            want_print = false;
            want_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            want_print = want_print || do_print;
            want_plot = want_plot || do_plot;
          }
        }
      } else if (kw.starts_with("SPCFORCE") || kw.starts_with("SPCFORCES")) {
        SubCase& sc = current_subcase();
        // Syntax: SPCFORCE[(PRINT[,PLOT])] = ALL|NONE|<set_id>
        // SPCFORCES is an accepted alias for SPCFORCE. Requesting the forces
        // at the SPC'd DOFs of the active SPC set.
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.spc_force_print = false;
            sc.spc_force_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            sc.spc_force_print = sc.spc_force_print || do_print;
            sc.spc_force_plot = sc.spc_force_plot || do_plot;
          }
        }
      } else if (kw.starts_with("ANALYSIS")) {
        SubCase& sc = current_subcase();
        // ANALYSIS = HEAT | STATICS | STATIC
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("HEAT"))
            sc.analysis_type = SubCaseAnalysis::Heat;
          else if (val.starts_with("STATIC"))
            sc.analysis_type = SubCaseAnalysis::Statics;
        }
      } else if (kw.starts_with("THERMAL") || kw.starts_with("TEMPERATURE(PRINT")) {
        SubCase& sc = current_subcase();
        // THERMAL[(PRINT[,PLOT])] = ALL  — temperature output request
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.disp_print = false;
            sc.disp_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            // Repurpose disp_print/disp_plot for nodal temperature output in
            // heat-transfer subcases — output writer dispatches on SOL.
            sc.disp_print = sc.disp_print || do_print;
            sc.disp_plot = sc.disp_plot || do_plot;
          }
        }
      } else if (kw.starts_with("FLUX")) {
        SubCase& sc = current_subcase();
        // FLUX[(PRINT[,PLOT])] = ALL  — element heat-flux output
        size_t eq = kw.find('=');
        if (eq != std::string::npos) {
          std::string val = kw.substr(eq + 1);
          size_t ns = val.find_first_not_of(" \t");
          if (ns != std::string::npos) val = val.substr(ns);
          if (val.starts_with("NONE")) {
            sc.stress_print = false;
            sc.stress_plot = false;
          } else {
            const auto [do_print, do_plot] =
                parse_print_plot_modifiers(kw, /*default_print=*/true);
            sc.stress_print = sc.stress_print || do_print;
            sc.stress_plot = sc.stress_plot || do_plot;
          }
        }
      } else if (kw == "CEND" || kw == "SOL" || kw.starts_with("SOL ") ||
                 kw.starts_with("BEGIN BULK") ||
                 kw.starts_with("BEGIN  BULK")) {
        // Deck control markers are not case-control requests.
      } else {
        handled = false;
      }

      if (!handled) {
        std::string unsupported = extract_case_control_keyword(kw);
        if (!unsupported.empty())
          ctx.unsupported_case_control_keywords.insert(std::move(unsupported));
      }
    }
    if (in_sc)
      ctx.model.analysis.subcases.push_back(cur_sc);
    if (ctx.model.analysis.subcases.empty()) {
      // No SUBCASE block: global case control entries were collected in global_sc.
      // Promote them as subcase 1 so METHOD, SPC, LOAD, etc. take effect.
      if (global_sc.id == 1 && global_sc.label.empty())
        global_sc.label = "DEFAULT";
      if (!has_case_control_entries(global_sc)) {
        // Truly empty — fall back to old default
        ctx.model.analysis.subcases.push_back(
            SubCase{1, "DEFAULT", LoadSetId{1}, SpcSetId{1}});
      } else {
        ctx.model.analysis.subcases.push_back(global_sc);
      }
    }

    // Apply the run-wide location option (see note_location): corner output
    // for every active STRESS/STRAIN/FORCE request when the governing option
    // is CORNER/BILIN, centre only otherwise.
    bool corners = false;
    if (!ctx.model.analysis.subcases.empty()) {
      const SubCase& first_sc = ctx.model.analysis.subcases.front();
      if (first_sc.stress_print || first_sc.stress_plot)
        corners = stress_location_is_corner.value_or(false);
      else if (first_sc.strain_print)
        corners = strain_location_is_corner.value_or(false);
      else if (first_sc.force_print || first_sc.force_plot)
        corners = force_location_is_corner.value_or(false);
    }
    for (auto& sc : ctx.model.analysis.subcases) {
      sc.stress_corner_print = corners && sc.stress_print;
      sc.stress_corner_plot = corners && sc.stress_plot;
      sc.strain_corner_print = corners && sc.strain_print;
      sc.force_corner = corners && (sc.force_print || sc.force_plot);
    }
  }

  // ── Parse bulk data ───────────────────────────────────────────────────────
  // Collect logical cards (handling continuations)
  struct LogicalCard {
    std::vector<std::string> fields; // up to 10 fields per line, multi-line
    int first_line{0};
  };

  std::vector<LogicalCard> cards;

  auto is_comment = [](const std::string &l) {
    size_t f = l.find_first_not_of(" \t");
    return f == std::string::npos || l[f] == '$';
  };

  auto is_continuation = [](const std::string &l) -> bool {
    if (l.empty())
      return false;
    char c0 = l[0];
    // '+' labels a continuation; a leading ',' is a free-field continuation
    // whose label field is blank.
    if (c0 == '+' || c0 == ',')
      return true;
    if (c0 == '*') {
      // A bare '*' (cols 0-7 contain only '*' and spaces) is a large-field
      // continuation marker. '*GRID', '*MAT1', etc. are new large-field cards.
      for (size_t i = 1; i < std::min(l.size(), size_t(8)); ++i)
        if (!std::isspace((unsigned char)l[i]))
          return false;
      return true;
    }
    // Blank-label continuation: first 8 columns are all whitespace but the
    // line has non-whitespace content beyond that (standard Nastran small-field
    // continuation without an explicit '+' marker).
    if (std::isspace((unsigned char)c0)) {
      // Check that cols 0-7 are all whitespace
      size_t kw_end = std::min(l.size(), size_t(8));
      bool kw_blank = true;
      for (size_t i = 0; i < kw_end; ++i) {
        if (!std::isspace((unsigned char)l[i])) {
          kw_blank = false;
          break;
        }
      }
      if (kw_blank) {
        // Must have non-whitespace content after the keyword field
        for (size_t i = kw_end; i < l.size(); ++i)
          if (!std::isspace((unsigned char)l[i]))
            return true;
      }
    }
    return false;
  };

  for (int i = begin_bulk_line; i < enddata_line; ++i) {
    const std::string &l = lines[i];
    if (is_comment(l))
      continue;
    if (l.empty())
      continue;

    // Detect free-field (has commas)
    bool is_free = l.find(',') != std::string::npos;
    // Detect large-field: starts with '*' (e.g. *GRID) OR keyword field ends
    // with '*' (e.g. GRID* — standard MSC Nastran large-field notation).
    bool is_large = !l.empty() && l[0] == '*';
    if (!is_large && !is_free) {
      size_t kend = std::min(l.size(), size_t(8));
      size_t last = l.find_last_not_of(" \t", kend - 1);
      if (last != std::string::npos && l[last] == '*')
        is_large = true;
    }

    if (is_continuation(l))
      continue; // handled below

    LogicalCard card;
    card.first_line = i + 1;

    if (is_free)
      card.fields = split_free_field(l);
    else if (is_large)
      card.fields = split_large_field(l, "");
    else
      card.fields = split_small_field(l);

    // For free-format lines, the trailing field may be a continuation marker
    // (e.g., "+", "+BC") — strip it so card processors don't see it as data.
    if (is_free && !card.fields.empty()) {
      const std::string &last = card.fields.back();
      if (!last.empty() && last[0] == '+')
        card.fields.pop_back();
    }

    // Accumulate continuations
    int j = i + 1;
    while (j < enddata_line) {
      const std::string &next = lines[j];
      if (is_comment(next)) {
        ++j;
        continue;
      }
      if (!is_continuation(next))
        break;

      std::vector<std::string> cont_fields;
      if (next.find(',') != std::string::npos)
        cont_fields = split_free_field(next);
      else if (!next.empty() && next[0] == '*')
        cont_fields = split_large_field(next, "");
      else
        cont_fields = split_small_field(next);

      // For free-format continuations, strip trailing continuation marker
      if (next.find(',') != std::string::npos && !cont_fields.empty()) {
        const std::string &clast = cont_fields.back();
        if (!clast.empty() && clast[0] == '+')
          cont_fields.pop_back();
      }

      // Free-field segments may stop short of their 8 data fields; pad the
      // card to the end of the previous segment so continuation fields land
      // in their positional slots (parent: 9 entries incl. keyword, each
      // continuation: 8 more).
      if (is_free) {
        const size_t segment_end =
            9 + 8 * ((card.fields.size() > 9) ? (card.fields.size() - 2) / 8
                                              : 0);
        if (card.fields.size() < segment_end)
          card.fields.resize(segment_end);
      }

      // Skip the continuation marker (field 0) and append fields 1-8
      for (size_t k = 1; k < cont_fields.size() && k <= 8; ++k)
        card.fields.push_back(cont_fields[k]);

      ++j;
    }
    i = j - 1; // advance outer loop

    // Pad to at least 10 fields for safe access
    while (card.fields.size() < 10)
      card.fields.push_back("");
    cards.push_back(std::move(card));
  }

  // ── Dispatch cards ────────────────────────────────────────────────────────
  for (const auto &card : cards) {
    if (card.fields.empty())
      continue;
    std::string kw = card.fields[0];
    // Uppercase, strip leading/trailing '*' (large-field prefix/suffix), whitespace
    std::transform(kw.begin(), kw.end(), kw.begin(), ::toupper);
    if (!kw.empty() && kw[0] == '*')
      kw.erase(0, 1);
    while (!kw.empty() && (kw.back() == '*' || std::isspace((unsigned char)kw.back())))
      kw.pop_back();

    ctx.line_num = card.first_line;
    try {
      bool handled = true;
      if (kw == "GRID")
        process_grid(ctx, card.fields);
      else if (kw == "GRDSET")
        process_grdset(ctx, card.fields);
      else if (kw == "BAROR")
        process_baror(ctx, card.fields);
      else if (kw == "SNORM")
        process_snorm(ctx, card.fields);
      else if (kw == "MAT1")
        process_mat1(ctx, card.fields);
      else if (kw == "MAT2")
        process_mat2(ctx, card.fields);
      else if (kw == "MAT3")
        process_mat3(ctx, card.fields);
      else if (kw == "MAT4")
        process_mat4(ctx, card.fields);
      else if (kw == "MAT5")
        process_mat5(ctx, card.fields);
      else if (kw == "MAT6")
        process_mat6(ctx, card.fields);
      else if (kw == "MAT8")
        process_mat8(ctx, card.fields);
      else if (kw == "PSHELL")
        process_pshell(ctx, card.fields);
      else if (kw == "PCOMP")
        process_pcomp(ctx, card.fields);
      else if (kw == "PSOLID")
        process_psolid(ctx, card.fields);
      else if (kw == "PBAR")
        process_pbar(ctx, card.fields);
      else if (kw == "PBARL")
        process_pbarl(ctx, card.fields);
      else if (kw == "PBEAM")
        process_pbeam(ctx, card.fields);
      else if (kw == "PBUSH")
        process_pbush(ctx, card.fields);
      else if (kw == "PELAS")
        process_pelas(ctx, card.fields);
      else if (kw == "PMASS")
        process_pmass(ctx, card.fields);
      else if (kw == "PROD")
        process_prod(ctx, card.fields);
      else if (kw == "SPOINT")
        process_spoint(ctx, card.fields);
      else if (kw == "CQUAD4")
        process_cquad4(ctx, card.fields);
      else if (kw == "CTRIA3")
        process_ctria3(ctx, card.fields);
      else if (kw == "CHEXA")
        process_chexa(ctx, card.fields);
      else if (kw == "CTETRA")
        process_ctetra(ctx, card.fields);
      else if (kw == "CPENTA")
        process_cpenta(ctx, card.fields);
      else if (kw == "CBAR")
        process_cbar(ctx, card.fields);
      else if (kw == "CBEAM")
        process_cbeam(ctx, card.fields);
      else if (kw == "CROD")
        process_crod(ctx, card.fields);
      else if (kw == "CONROD")
        process_conrod(ctx, card.fields);
      else if (kw == "CBUSH")
        process_cbush(ctx, card.fields);
      else if (kw == "CELAS1")
        process_celas1(ctx, card.fields);
      else if (kw == "CELAS2")
        process_celas2(ctx, card.fields);
      else if (kw == "CELAS3")
        process_celas3(ctx, card.fields);
      else if (kw == "CELAS4")
        process_celas4(ctx, card.fields);
      else if (kw == "CMASS1")
        process_cmass1(ctx, card.fields);
      else if (kw == "CONM2")
        process_conm2(ctx, card.fields);
      else if (kw == "CMASS2")
        process_cmass2(ctx, card.fields);
      else if (kw == "CMASS3")
        process_cmass3(ctx, card.fields);
      else if (kw == "CMASS4")
        process_cmass4(ctx, card.fields);
      else if (kw == "LOAD")
        process_load(ctx, card.fields);
      else if (kw == "FORCE")
        process_force(ctx, card.fields);
      else if (kw == "MOMENT")
        process_moment(ctx, card.fields);
      else if (kw == "SLOAD")
        process_sload(ctx, card.fields);
      else if (kw == "TEMP")
        process_temp(ctx, card.fields);
      else if (kw == "TEMPD")
        process_tempd(ctx, card.fields);
      else if (kw == "TEMPP1")
        process_tempp1(ctx, card.fields);
      else if (kw == "GRAV")
        process_grav(ctx, card.fields);
      else if (kw == "RFORCE")
        process_rforce(ctx, card.fields);
      else if (kw == "ACCEL")
        process_accel(ctx, card.fields);
      else if (kw == "ACCEL1")
        process_accel1(ctx, card.fields);
      else if (kw == "PLOAD")
        process_pload(ctx, card.fields);
      else if (kw == "PLOAD1")
        process_pload1(ctx, card.fields);
      else if (kw == "PLOAD2")
        process_pload2(ctx, card.fields);
      else if (kw == "PLOAD4")
        process_pload4(ctx, card.fields);
      else if (kw == "SPC")
        process_spc(ctx, card.fields);
      else if (kw == "SPC1")
        process_spc1(ctx, card.fields);
      else if (kw == "MPC")
        process_mpc(ctx, card.fields);
      else if (kw == "MPCADD")
        process_mpcadd(ctx, card.fields);
      else if (kw == "CORD2R")
        process_cord2x(ctx, card.fields, CoordType::Rectangular);
      else if (kw == "CORD2C")
        process_cord2x(ctx, card.fields, CoordType::Cylindrical);
      else if (kw == "CORD2S")
        process_cord2x(ctx, card.fields, CoordType::Spherical);
      else if (kw == "CORD1R")
        process_cord1x(ctx, card.fields, CoordType::Rectangular);
      else if (kw == "CORD1C")
        process_cord1x(ctx, card.fields, CoordType::Cylindrical);
      else if (kw == "RBE2")
        process_rbe2(ctx, card.fields);
      else if (kw == "RBE3")
        process_rbe3(ctx, card.fields);
      else if (kw == "PARAM")
        process_param(ctx, card.fields);
      else if (kw == "EIGRL")
        process_eigrl(ctx, card.fields);
      else if (kw == "CHBDY")
        process_chbdy(ctx, card.fields);
      else if (kw == "PHBDY")
        process_phbdy(ctx, card.fields);
      else if (kw == "QHBDY")
        process_qhbdy(ctx, card.fields);
      else if (kw == "QBDY1")
        process_qbdy1(ctx, card.fields);
      else if (kw == "QBDY2")
        process_qbdy2(ctx, card.fields);
      else if (kw == "QVOL")
        process_qvol(ctx, card.fields);
      else if (kw == "QVECT")
        process_qvect(ctx, card.fields);
      else
        handled = false;

      if (!handled && !kw.empty()) {
        ctx.unsupported_bulk_keywords.insert(kw);
        // A load or temperature card that cannot be applied: a subcase that
        // selects its set is told it runs without it (linear_static.cpp).
        if (kUnsupportedLoadCards.contains(kw) && card.fields.size() > 1)
          if (const auto sid = parse_integer(card.fields[1]))
            ctx.model.unsupported_loads.push_back({kw, LoadSetId(*sid)});
      }
    } catch (const ParseError &) {
      throw;
    } catch (const std::exception &e) {
      throw ParseError(std::format("Line {}: error processing {}: {}",
                                   ctx.line_num, kw, e.what()));
    }
  }

  // Assign TEMPD default temperature to subcases.
  // Per Nastran: TEMPD is selected by TEMP(LOAD) case control SID, not by
  // the LOAD set SID. If TEMP(LOAD) is unspecified, fall back to the LOAD
  // set SID directly (common single-set usage). TEMPD never participates in
  // LOAD card combination — it is always a direct SID match.
  for (auto &sc : ctx.model.analysis.subcases) {
    if (sc.t_ref != 0.0)
      continue;
    const int lookup_sid = (sc.temp_load_set != 0)
                               ? sc.temp_load_set
                               : sc.load_set.value;
    if (ctx.tempd_map.count(lookup_sid))
      sc.t_ref = ctx.tempd_map.at(lookup_sid);
  }


  // Shell formulation selectors from other codes are accepted and ignored:
  // CQUAD4 is always MITC4+/D and CTRIA3 MITC3+.  K6ROT (Nastran's drilling
  // spring) is likewise ignored: drill rotations are stabilised by the
  // elements themselves.
  for (const char *name : {"SHELLFORM", "QUAD4TYP", "K6ROT"})
    if (ctx.model.params.contains(name))
      log_info(std::format("PARAM,{} is ignored: CQUAD4 uses MITC4+/D and CTRIA3 "
                           "MITC3+ with their own drill stabilisation",
                           name));

  resolve_mpcadds(ctx);
  resolve_scalar_points(ctx);

  // SNORM grids and coordinate systems must exist.
  for (const auto &[gid, sn] : ctx.model.snorms) {
    if (!ctx.model.nodes.contains(gid))
      throw ParseError(std::format("SNORM references undefined grid {}", gid.value));
    if (sn.cid.value != 0 && !ctx.model.coord_systems.contains(sn.cid))
      throw ParseError(std::format("SNORM for grid {} references undefined coordinate "
                                   "system {}",
                                   gid.value, sn.cid.value));
  }

  // Post-parse: GRDSET defaults for blank GRID CP/CD/PS fields (before
  // coordinates are resolved, since CP determines the GRID position).
  if (ctx.grdset.has_value()) {
    for (auto &[nid, gp] : ctx.model.nodes) {
      const auto it = ctx.grid_blank_fields.find(nid);
      if (it == ctx.grid_blank_fields.end())
        continue;
      if (it->second.cp)
        gp.cp = ctx.grdset->cp;
      if (it->second.cd)
        gp.cd = ctx.grdset->cd;
      if (it->second.ps)
        gp.ps = ctx.grdset->ps;
    }
  }

  // Post-parse: BAROR defaults for blank CBAR fields.  A CBAR with a blank
  // PID and no BAROR PID uses its element ID as the property ID (Nastran).
  for (const auto &blank : ctx.bar_blank_fields) {
    ElementData &e = ctx.model.elements[blank.element_index];
    if (blank.pid) {
      e.pid = (ctx.baror.has_value() && ctx.baror->pid.has_value())
                  ? *ctx.baror->pid
                  : PropertyId(e.id.value);
    }
    if (!ctx.baror.has_value())
      continue;
    if (blank.orientation) {
      e.orientation = ctx.baror->orientation;
      e.g0 = ctx.baror->g0;
    }
    if (blank.offt && ctx.baror->orientation_in_basic.has_value())
      e.orientation_in_basic = *ctx.baror->orientation_in_basic;
  }

  // Post-parse: resolve coordinate systems and transform node positions to basic
  ctx.model.resolve_coordinates();

  log_unsupported_cards(ctx.unsupported_case_control_keywords,
                        ctx.unsupported_bulk_keywords);

  return ctx.model;
}

// ── Field splitting
// ───────────────────────────────────────────────────────────

std::vector<std::string> BdfParser::split_small_field(const std::string &line) {
  // Each column is 8 chars: [0-7]=keyword, [8-15]=f1, [16-23]=f2, ...,
  // [72-79]=cont
  std::vector<std::string> fields;
  auto get_field = [&](int start, int width) -> std::string {
    if (start >= static_cast<int>(line.size()))
      return "";
    int end = std::min(start + width, static_cast<int>(line.size()));
    std::string f = line.substr(start, end - start);
    // Trim
    size_t s = f.find_first_not_of(" \t");
    size_t e = f.find_last_not_of(" \t");
    return (s == std::string::npos) ? "" : f.substr(s, e - s + 1);
  };

  fields.push_back(get_field(0, 8)); // keyword
  for (int i = 0; i < 8; ++i)
    fields.push_back(get_field(8 + i * 8, 8)); // fields 1-8
  // Cols 72-79 hold the continuation label; not a data field.
  return fields;
}

std::vector<std::string> BdfParser::split_large_field(const std::string &line,
                                                      const std::string &) {
  // Large-field: keyword(8), f1(16), f2(16), f3(16), f4(16), cont(8)
  std::vector<std::string> fields;
  auto get_field = [&](int start, int width) -> std::string {
    if (start >= static_cast<int>(line.size()))
      return "";
    int end = std::min(start + width, static_cast<int>(line.size()));
    std::string f = line.substr(start, end - start);
    size_t s = f.find_first_not_of(" \t");
    size_t e = f.find_last_not_of(" \t");
    return (s == std::string::npos) ? "" : f.substr(s, e - s + 1);
  };
  fields.push_back(get_field(0, 8));
  for (int i = 0; i < 4; ++i)
    fields.push_back(get_field(8 + i * 16, 16));
  // Cols 72-79 hold the continuation label; not a data field.
  return fields;
}

std::vector<std::string> BdfParser::split_free_field(const std::string &line) {
  // Free-field: comma-separated, strip $ comments.
  // The 10th field (index 9, after keyword + 8 data fields) is a continuation
  // label, not a data field — strip it so it does not appear in the data.
  std::string clean;
  size_t dlr = line.find('$');
  clean = (dlr == std::string::npos) ? line : line.substr(0, dlr);

  std::vector<std::string> fields;
  std::stringstream ss(clean);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t s = tok.find_first_not_of(" \t");
    size_t e = tok.find_last_not_of(" \t");
    fields.push_back((s == std::string::npos) ? "" : tok.substr(s, e - s + 1));
  }

  // Strip continuation marker: if there are 10+ fields and the 10th (index 9)
  // starts with '+' or '*', it is a continuation label, not data.
  if (fields.size() >= 10) {
    const std::string &f9 = fields[9];
    if (!f9.empty() && (f9[0] == '+' || f9[0] == '*'))
      fields.erase(fields.begin() + 9);
  }

  return fields;
}

// ── Numeric field parsing
// ─────────────────────────────────────────────────────

namespace {
// Bulk data fields are read as Fortran NASTRAN reads them, with blanks inside
// a field ignored: a component field "12 456" is 12456, not 12.
std::string without_blanks(std::string s) {
  std::erase_if(s, [](char c) { return c == ' ' || c == '\t'; });
  return s;
}

// The error for a real field holding `s`. A number without a decimal point,
// such as 12 or 1E3, gets the corrected form: Nastran requires the point.
std::string not_a_real_message(const std::string &s, const int line) {
  const std::string text = without_blanks(s);
  if (!parse_real_or_integer(text))
    return std::format("Line {}: cannot parse real: '{}'", line, s);
  const auto mantissa_end = text.find_first_of("EeDd+-", 1);
  std::string fixed = text;
  fixed.insert(mantissa_end == std::string::npos ? fixed.size() : mantissa_end,
               1, '.');
  return std::format("Line {}: '{}' is not a real number: Nastran reals need "
                     "a decimal point, as in '{}'",
                     line, s, fixed);
}
} // namespace

double BdfParser::parse_double(const std::string &s, int line) {
  if (s.empty())
    return 0.0;
  // Nastran allows "1.5E+3", "1.5+3" (implicit E) and "1.5D+3" (Fortran D).
  if (const auto value = parse_real(without_blanks(s)))
    return *value;
  throw ParseError(not_a_real_message(s, line));
}

int BdfParser::parse_int(const std::string &s, int line) {
  if (s.empty())
    return 0;
  if (const auto value = parse_integer(without_blanks(s)))
    return *value;
  throw ParseError(std::format("Line {}: cannot parse int: '{}'", line, s));
}

namespace {

double parse_double_field(const std::string &s, const int line) {
  if (const auto value = parse_real(without_blanks(s)))
    return *value;
  throw ParseError(not_a_real_message(s, line));
}

int parse_int_field(const std::string &s, const int line) {
  if (const auto value = parse_integer(without_blanks(s)))
    return *value;
  throw ParseError(std::format("Line {}: cannot parse int: '{}'", line, s));
}

bool field_is_integer_like(const std::string &s) {
  if (s.empty())
    return false;
  size_t i = 0;
  if (s[i] == '+' || s[i] == '-')
    ++i;
  if (i >= s.size())
    return false;
  for (; i < s.size(); ++i)
    if (!std::isdigit(static_cast<unsigned char>(s[i])))
      return false;
  return true;
}

std::string uppercase_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), ::toupper);
  return s;
}

bool has_any_nonblank(const std::vector<std::string> &fields, size_t first,
                      size_t last_exclusive) {
  for (size_t i = first; i < last_exclusive && i < fields.size(); ++i) {
    if (!fields[i].empty())
      return true;
  }
  return false;
}

double optional_double_field(const std::vector<std::string> &fields,
                             const size_t index, const int line) {
  return (index < fields.size() && !fields[index].empty())
             ? parse_double_field(fields[index], line)
             : 0.0;
}

int optional_int_field(const std::vector<std::string> &fields,
                       const size_t index, const int line) {
  return (index < fields.size() && !fields[index].empty())
             ? parse_int_field(fields[index], line)
             : 0;
}

std::vector<int> expand_id_list(const std::vector<std::string> &fields,
                                size_t start, int line) {
  std::vector<int> ids;
  bool expecting_range_end = false;
  bool expecting_by_value = false;
  int range_start = 0;
  int range_end = 0;
  int range_step = 1;

  auto flush_range = [&]() {
    if (!expecting_range_end && !expecting_by_value && range_end >= range_start) {
      for (int id = range_start + range_step; id <= range_end; id += range_step)
        ids.push_back(id);
    }
    range_start = 0;
    range_end = 0;
    range_step = 1;
  };

  for (size_t i = start; i < fields.size(); ++i) {
    if (fields[i].empty())
      continue;

    std::string upper = uppercase_copy(fields[i]);
    if (upper == "THRU") {
      if (ids.empty()) {
        throw ParseError(std::format(
            "Line {}: THRU cannot be the first entry in an element ID list",
            line));
      }
      expecting_range_end = true;
      range_start = ids.back();
      continue;
    }
    if (upper == "BY") {
      if (range_end == 0 || expecting_range_end) {
        throw ParseError(std::format(
            "Line {}: BY must follow a completed THRU range", line));
      }
      expecting_by_value = true;
      continue;
    }

    if (!field_is_integer_like(fields[i])) {
      throw ParseError(std::format(
          "Line {}: expected integer element ID or THRU/BY, got '{}'", line,
          fields[i]));
    }

    const int value = parse_int_field(fields[i], line);
    if (expecting_range_end) {
      if (value < range_start) {
        throw ParseError(std::format(
            "Line {}: THRU range end {} is less than start {}", line, value,
            range_start));
      }
      range_end = value;
      expecting_range_end = false;
    } else if (expecting_by_value) {
      if (value <= 0) {
        throw ParseError(std::format(
            "Line {}: BY increment must be positive, got {}", line, value));
      }
      range_step = value;
      expecting_by_value = false;
      flush_range();
    } else if (range_end != 0) {
      flush_range();
      if (value > 0)
        ids.push_back(value);
    } else if (value > 0) {
      ids.push_back(value);
    }
  }

  if (expecting_range_end) {
    throw ParseError(
        std::format("Line {}: THRU must be followed by an ending element ID",
                    line));
  }
  if (expecting_by_value) {
    throw ParseError(
        std::format("Line {}: BY must be followed by a positive increment",
                    line));
  }
  if (range_end != 0)
    flush_range();

  return ids;
}

void reject_nonblank_fields(const std::vector<std::string> &fields,
                            const size_t first, const int line,
                            const std::string_view card,
                            const std::string_view detail) {
  for (size_t i = first; i < fields.size(); ++i) {
    if (!fields[i].empty()) {
      throw ParseError(std::format(
          "Line {}: {} {} (first unsupported field {} = '{}')", line, card,
          detail, i, fields[i]));
    }
  }
}

void parse_orientation_or_g0(const std::vector<std::string> &f,
                             ElementData &e, const size_t first_orientation,
                             const int line_num,
                             const std::optional<CoordId> cid) {
  if (f.size() <= first_orientation || f[first_orientation].empty())
    return;
  if (field_is_integer_like(f[first_orientation])) {
    if ((f.size() > first_orientation + 1 && !f[first_orientation + 1].empty()) ||
        (f.size() > first_orientation + 2 && !f[first_orientation + 2].empty())) {
      throw ParseError(std::format(
          "Line {}: orientation field {} cannot mix G0 with X2/X3 components",
          line_num, first_orientation));
    }
    e.g0 = NodeId(parse_int_field(f[first_orientation], line_num));
    return;
  }

  const double x1 = parse_double_field(f[first_orientation], line_num);
  const double x2 =
      (f.size() > first_orientation + 1) ? parse_double_field(f[first_orientation + 1], line_num)
                                         : 0.0;
  const double x3 =
      (f.size() > first_orientation + 2) ? parse_double_field(f[first_orientation + 2], line_num)
                                         : 0.0;
  e.orientation = Vec3{x1, x2, x3};
  if (cid.has_value())
    e.cid = *cid;
}

/// Parse a Nastran component field ("", "0", or distinct digits 1-6, e.g.
/// "123456") into a DofSet.  Embedded blanks ("12 4 6") are ignored, as
/// MYSTRAN does; any other character is an error.
DofSet parse_component_set(const std::string &field, const int line_num,
                           const std::string_view card,
                           const std::string_view name) {
  DofSet set;
  std::string digits;
  std::copy_if(field.begin(), field.end(), std::back_inserter(digits),
               [](const char c) { return c != ' ' && c != '\t'; });
  if (digits.empty() || digits == "0")
    return set;
  for (const char c : digits) {
    if (c < '1' || c > '6') {
      throw ParseError(std::format(
          "Line {}: {} {} = '{}' must contain only component digits 1-6",
          line_num, card, name, field));
    }
    const auto bit = static_cast<std::uint8_t>(1u << (c - '1'));
    if ((set.mask & bit) != 0) {
      throw ParseError(std::format(
          "Line {}: {} {} = '{}' repeats component {}", line_num, card, name,
          field, c));
    }
    set.mask = static_cast<std::uint8_t>(set.mask | bit);
  }
  return set;
}

/// Parse a Nastran pin-flag field ("", "0", or up to six distinct digits
/// 1-6) into a bitmask where bit k releases component k+1.
std::uint8_t parse_pin_flags(const std::string &field, const int line_num,
                             const std::string_view card,
                             const std::string_view end) {
  std::uint8_t mask = 0;
  if (field.empty() || field == "0")
    return mask;
  for (const char c : field) {
    if (c < '1' || c > '6') {
      throw ParseError(std::format(
          "Line {}: {} pin flag {} = '{}' must contain only digits 1-6",
          line_num, card, end, field));
    }
    const auto bit = static_cast<std::uint8_t>(1u << (c - '1'));
    if ((mask & bit) != 0) {
      throw ParseError(std::format(
          "Line {}: {} pin flag {} = '{}' repeats component {}", line_num,
          card, end, field, c));
    }
    mask = static_cast<std::uint8_t>(mask | bit);
  }
  return mask;
}

/// Parse the CBAR/CBEAM OFFT field (8), pin flags PA/PB (9-10), and end
/// offsets WA (11-13) / WB (14-16).
void parse_line_element_ends(const std::vector<std::string> &f, ElementData &e,
                             const int line_num, const std::string_view card) {
  auto str = [&](const size_t i) -> std::string {
    return (f.size() > i) ? uppercase_copy(f[i]) : std::string{};
  };
  auto num = [&](const size_t i) {
    return (f.size() > i && !f[i].empty()) ? parse_double_field(f[i], line_num)
                                           : 0.0;
  };

  const std::string offt = str(8);
  if (!offt.empty()) {
    if (field_is_integer_like(offt)) {
      throw ParseError(std::format(
          "Line {}: {} field 9 = '{}' (BIT) is not supported; only OFFT "
          "strings are accepted",
          line_num, card, offt));
    }
    const bool valid = offt.size() == 3 &&
                       (offt[0] == 'G' || offt[0] == 'B') &&
                       (offt[1] == 'G' || offt[1] == 'O') &&
                       (offt[2] == 'G' || offt[2] == 'O');
    if (!valid) {
      throw ParseError(std::format(
          "Line {}: {} OFFT = '{}' is invalid (expected [G|B][G|O][G|O])",
          line_num, card, offt));
    }
    if (offt[1] == 'O' || offt[2] == 'O') {
      throw ParseError(std::format(
          "Line {}: {} OFFT = '{}': offsets in the element system (O) are "
          "not yet supported",
          line_num, card, offt));
    }
    e.orientation_in_basic = (offt[0] == 'B');
  }

  e.pin_flags[0] = parse_pin_flags(str(9), line_num, card, "PA");
  e.pin_flags[1] = parse_pin_flags(str(10), line_num, card, "PB");
  e.offsets[0] = Vec3{num(11), num(12), num(13)};
  e.offsets[1] = Vec3{num(14), num(15), num(16)};
  reject_nonblank_fields(f, 17, line_num, card,
                         "has data beyond the WB offset fields");
}

/// The four corners of a section as C, D, E, F, at y = +-half_y and z = +-half_z.
[[nodiscard]] std::array<std::array<double, 2>, 4>
corner_recovery_points(const double half_y, const double half_z) {
  return {{{half_y, half_z},
           {-half_y, half_z},
           {-half_y, -half_z},
           {half_y, -half_z}}};
}

/// Section constants and stress recovery points of a PBARL, about the neutral
/// axis. y is the depth direction: I1 bends about z and I2 about y. The open
/// sections take J = sum(b t^3) / 3 over their rectangles, and BOX takes Bredt's
/// J = 4 Am^2 / sum(l / t) on its centreline, so J is the thin-wall value and not
/// the numerical one MSC Nastran computes. K1 and K2 are the shear area factors:
/// 5/6 for BAR and Cowper's at nu = 0 for ROD and TUBE, as the section knows no
/// material. A thin-walled section carries shear in the walls along the load, with
/// flanges taking 5/6 of theirs, as those walls are rectangles in that direction.
void populate_pbarl_section(PBarL &p, const int line_num) {
  const std::string type = uppercase_copy(p.section_type);
  const std::vector<double> &d = p.dimensions;
  for (const double dimension : d) {
    if (dimension <= 0.0) {
      throw ParseError(std::format(
          "Line {}: PBARL {} {} dimensions must be positive, got {}", line_num,
          p.pid.value, type, dimension));
    }
  }
  const auto require = [&](const bool holds, const std::string_view condition) {
    if (!holds) {
      throw ParseError(std::format("Line {}: PBARL {} {} requires {}", line_num,
                                   p.pid.value, type, condition));
    }
  };

  if (type == "ROD") {
    // DIM1 is the radius.
    const double r = d[0];
    p.A = std::numbers::pi * r * r;
    p.I1 = p.I2 = std::numbers::pi * std::pow(r, 4) / 4.0;
    p.J = p.I1 + p.I2;
    p.recovery_points = {{{r, 0.0}, {0.0, r}, {-r, 0.0}, {0.0, -r}}};
    p.K1 = p.K2 = 6.0 / 7.0;
    return;
  }

  if (type == "TUBE") {
    // DIM1 and DIM2 are the outer and inner radii.
    const double r_outer = d[0];
    const double r_inner = d[1];
    require(r_inner < r_outer, "DIM2 < DIM1");
    p.A = std::numbers::pi * (r_outer * r_outer - r_inner * r_inner);
    p.I1 = p.I2 =
        std::numbers::pi * (std::pow(r_outer, 4) - std::pow(r_inner, 4)) / 4.0;
    p.J = p.I1 + p.I2;
    p.recovery_points = {
        {{r_outer, 0.0}, {0.0, r_outer}, {-r_outer, 0.0}, {0.0, -r_outer}}};
    const double m = r_inner / r_outer;
    const double s = std::pow(1.0 + m * m, 2);
    p.K1 = p.K2 = 6.0 * s / (7.0 * s + 20.0 * m * m);
    return;
  }

  if (type == "BAR") {
    const double b = d[0];
    const double h = d[1];
    p.A = b * h;
    p.I1 = b * std::pow(h, 3) / 12.0;
    p.I2 = h * std::pow(b, 3) / 12.0;
    const double a = std::max(b, h);
    const double c = std::min(b, h);
    const double beta = c / a;
    p.J = a * std::pow(c, 3) *
          (1.0 / 3.0 - 0.21 * beta * (1.0 - std::pow(beta, 4) / 12.0));
    p.recovery_points = corner_recovery_points(0.5 * h, 0.5 * b);
    p.K1 = p.K2 = 5.0 / 6.0;
    return;
  }

  if (type == "BOX") {
    // Width, depth, top and bottom wall thickness, side wall thickness.
    const double b = d[0];
    const double h = d[1];
    const double t_flange = d[2];
    const double t_web = d[3];
    require(2.0 * t_web < b, "2 * DIM4 < DIM1");
    require(2.0 * t_flange < h, "2 * DIM3 < DIM2");
    const double b_in = b - 2.0 * t_web;
    const double h_in = h - 2.0 * t_flange;
    p.A = b * h - b_in * h_in;
    p.I1 = (b * std::pow(h, 3) - b_in * std::pow(h_in, 3)) / 12.0;
    p.I2 = (h * std::pow(b, 3) - h_in * std::pow(b_in, 3)) / 12.0;
    const double b_mid = b - t_web;
    const double h_mid = h - t_flange;
    const double enclosed = b_mid * h_mid;
    p.J = 4.0 * enclosed * enclosed /
          (2.0 * b_mid / t_flange + 2.0 * h_mid / t_web);
    p.recovery_points = corner_recovery_points(0.5 * h, 0.5 * b);
    p.K1 = 2.0 * t_web * h_in / p.A;
    p.K2 = 2.0 * t_flange * b_in / p.A;
    return;
  }

  if (type == "CHAN") {
    // Flange width, depth, web thickness, flange thickness. The web is on the -z
    // side of the centroid, at distance z_web from its outer face.
    const double b = d[0];
    const double h = d[1];
    const double t_web = d[2];
    const double t_flange = d[3];
    require(t_web < b, "DIM3 < DIM1");
    require(2.0 * t_flange < h, "2 * DIM4 < DIM2");
    const double h_web = h - 2.0 * t_flange;
    const double a_flange = b * t_flange;
    const double a_web = h_web * t_web;
    p.A = 2.0 * a_flange + a_web;
    const double z_web = (a_flange * b + 0.5 * a_web * t_web) / p.A;
    p.I1 = (b * std::pow(h, 3) - (b - t_web) * std::pow(h_web, 3)) / 12.0;
    p.I2 = 2.0 * (t_flange * std::pow(b, 3) / 12.0 +
                  a_flange * std::pow(0.5 * b - z_web, 2)) +
           h_web * std::pow(t_web, 3) / 12.0 +
           a_web * std::pow(z_web - 0.5 * t_web, 2);
    p.J = (2.0 * b * std::pow(t_flange, 3) + h_web * std::pow(t_web, 3)) / 3.0;
    p.recovery_points = {{{0.5 * h, b - z_web},
                          {-0.5 * h, b - z_web},
                          {-0.5 * h, -z_web},
                          {0.5 * h, -z_web}}};
    p.K1 = a_web / p.A;
    p.K2 = (5.0 / 6.0) * 2.0 * a_flange / p.A;
    return;
  }

  if (type == "T") {
    // Flange width, depth, flange thickness, web thickness. The flange is at +y,
    // and y_end is the distance from the centroid to the free end of the web.
    const double b = d[0];
    const double h = d[1];
    const double t_flange = d[2];
    const double t_web = d[3];
    require(t_flange < h, "DIM3 < DIM2");
    require(t_web < b, "DIM4 < DIM1");
    const double h_web = h - t_flange;
    const double a_flange = b * t_flange;
    const double a_web = h_web * t_web;
    p.A = a_flange + a_web;
    const double y_flange = h_web + 0.5 * t_flange;
    const double y_end = (a_flange * y_flange + 0.5 * a_web * h_web) / p.A;
    p.I1 = b * std::pow(t_flange, 3) / 12.0 +
           a_flange * std::pow(y_flange - y_end, 2) +
           t_web * std::pow(h_web, 3) / 12.0 +
           a_web * std::pow(y_end - 0.5 * h_web, 2);
    p.I2 = (t_flange * std::pow(b, 3) + h_web * std::pow(t_web, 3)) / 12.0;
    p.J = (b * std::pow(t_flange, 3) + h_web * std::pow(t_web, 3)) / 3.0;
    const double y_top = h - y_end;
    p.recovery_points = {{{y_top, 0.0},
                          {y_top, 0.5 * b},
                          {-y_end, 0.0},
                          {y_top, -0.5 * b}}};
    p.K1 = a_web / p.A;
    p.K2 = (5.0 / 6.0) * a_flange / p.A;
    return;
  }

  if (type == "I1") {
    // Total width of the two flange outstands, web thickness, clear web depth,
    // overall depth.
    const double outstands = d[0];
    const double t_web = d[1];
    const double h_web = d[2];
    const double h = d[3];
    require(h_web < h, "DIM3 < DIM4");
    const double b = outstands + t_web;
    const double t_flange = 0.5 * (h - h_web);
    p.A = b * h - outstands * h_web;
    p.I1 = (b * std::pow(h, 3) - outstands * std::pow(h_web, 3)) / 12.0;
    p.I2 = (2.0 * t_flange * std::pow(b, 3) + h_web * std::pow(t_web, 3)) / 12.0;
    p.J = (2.0 * b * std::pow(t_flange, 3) + h_web * std::pow(t_web, 3)) / 3.0;
    p.recovery_points = corner_recovery_points(0.5 * h, 0.5 * b);
    p.K1 = h_web * t_web / p.A;
    p.K2 = (5.0 / 6.0) * 2.0 * b * t_flange / p.A;
    return;
  }

  throw ParseError(std::format(
      "Line {}: PBARL section type '{}' is not yet supported", line_num,
      p.section_type));
}

} // namespace

// ── Card processors
// ───────────────────────────────────────────────────────────

void BdfParser::process_grid(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // GRID, ID, CP, X1, X2, X3, CD, PS, SEID
  GridPoint g;
  g.id = NodeId(parse_int(f[1], ctx.line_num));
  g.cp = CoordId(f[2].empty() ? 0 : parse_int(f[2], ctx.line_num));
  g.position =
      Vec3(parse_double(f[3], ctx.line_num), parse_double(f[4], ctx.line_num),
           parse_double(f[5], ctx.line_num));
  g.cd = CoordId(f[6].empty() ? 0 : parse_int(f[6], ctx.line_num));
  const std::string ps = (f.size() > 7) ? f[7] : std::string{};
  g.ps = parse_component_set(ps, ctx.line_num, "GRID", "PS");
  ctx.grid_blank_fields[g.id] = {.cp = f[2].empty(),
                                 .cd = f[6].empty(),
                                 .ps = ps.empty()};
  ctx.model.nodes[g.id] = g;
}

void BdfParser::process_grdset(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // GRDSET, , CP, , , , CD, PS, SEID
  if (ctx.grdset.has_value()) {
    throw ParseError(std::format(
        "Line {}: only one GRDSET entry is allowed (first at line {})",
        ctx.line_num, ctx.grdset->line));
  }
  auto field = [&](const size_t i) {
    return (f.size() > i) ? f[i] : std::string{};
  };
  ParseContext::GrdsetDefaults d;
  d.line = ctx.line_num;
  d.cp = CoordId(parse_int(field(2), ctx.line_num));
  d.cd = CoordId(parse_int(field(6), ctx.line_num));
  d.ps = parse_component_set(field(7), ctx.line_num, "GRDSET", "PS");
  if (!field(8).empty() && parse_int(field(8), ctx.line_num) != 0) {
    throw ParseError(std::format(
        "Line {}: GRDSET SEID = '{}': superelements are not supported",
        ctx.line_num, field(8)));
  }
  ctx.grdset = d;
}

void BdfParser::process_baror(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // BAROR, , PID, , , X1|G0, X2, X3, OFFT
  if (ctx.baror.has_value()) {
    throw ParseError(std::format(
        "Line {}: only one BAROR entry is allowed (first at line {})",
        ctx.line_num, ctx.baror->line));
  }
  auto field = [&](const size_t i) {
    return (f.size() > i) ? f[i] : std::string{};
  };
  ParseContext::BarorDefaults d;
  d.line = ctx.line_num;
  if (!field(2).empty())
    d.pid = PropertyId(parse_int(field(2), ctx.line_num));
  // Reuse the CBAR orientation parser on an ElementData scratch object so
  // the X1/G0 rules are identical.
  ElementData scratch;
  parse_orientation_or_g0(f, scratch, 5, ctx.line_num, std::nullopt);
  d.orientation = scratch.orientation;
  d.g0 = scratch.g0;
  if (!field(8).empty()) {
    std::vector<std::string> offt_fields(9);
    offt_fields[8] = field(8);
    ElementData offt_scratch;
    parse_line_element_ends(offt_fields, offt_scratch, ctx.line_num, "BAROR");
    d.orientation_in_basic = offt_scratch.orientation_in_basic;
  }
  reject_nonblank_fields(f, 9, ctx.line_num, "BAROR",
                         "has data beyond the OFFT field");
  ctx.baror = d;
}

void BdfParser::process_snorm(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // SNORM, GID, CID, N1, N2, N3
  auto field = [&](const size_t i) {
    return (f.size() > i) ? f[i] : std::string{};
  };
  Snorm sn;
  sn.grid = NodeId(parse_int(field(1), ctx.line_num));
  sn.cid = CoordId(field(2).empty() ? 0 : parse_int(field(2), ctx.line_num));
  sn.n = Vec3{field(3).empty() ? 0.0 : parse_double(field(3), ctx.line_num),
              field(4).empty() ? 0.0 : parse_double(field(4), ctx.line_num),
              field(5).empty() ? 0.0 : parse_double(field(5), ctx.line_num)};
  if (!(sn.n.x * sn.n.x + sn.n.y * sn.n.y + sn.n.z * sn.n.z > 0.0))
    throw ParseError(std::format("Line {}: SNORM for grid {} has a zero normal vector",
                                 ctx.line_num, sn.grid.value));
  reject_nonblank_fields(f, 6, ctx.line_num, "SNORM", "has data beyond N3");
  if (!ctx.model.snorms.emplace(sn.grid, sn).second)
    throw ParseError(std::format("Line {}: duplicate SNORM for grid {}", ctx.line_num,
                                 sn.grid.value));
}

void BdfParser::process_mat1(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT1, MID, E, G, NU, RHO, A, TREF, GE, ST, SC, SS, MCSID
  Mat1 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.E = parse_double(f[2], ctx.line_num);
  m.G = f[3].empty() ? 0.0 : parse_double(f[3], ctx.line_num);
  m.nu = f[4].empty() ? 0.0 : parse_double(f[4], ctx.line_num);
  m.rho = f[5].empty() ? 0.0 : parse_double(f[5], ctx.line_num);
  m.A = f[6].empty() ? 0.0 : parse_double(f[6], ctx.line_num);
  m.ref_temp = f[7].empty() ? 0.0 : parse_double(f[7], ctx.line_num);
  // Continuation: ST, SC, SS (a blank field reads as no allowable).
  if (f.size() > 11) {
    m.st = parse_double(f[9], ctx.line_num);
    m.sc = parse_double(f[10], ctx.line_num);
    m.ss = parse_double(f[11], ctx.line_num);
  }

  // Derive G from E, nu if not given
  if (m.G == 0.0 && m.E > 0 && m.nu > 0)
    m.G = m.E / (2.0 * (1.0 + m.nu));
  ctx.model.materials[m.id] = m;
}

void BdfParser::process_mat2(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT2, MID, G11, G12, G13, G22, G23, G33, RHO,
  //       A1, A2, A12, TREF, GE, ST, SC, SS,
  //       MCSID
  Mat2 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.g11 = optional_double_field(f, 2, ctx.line_num);
  m.g12 = optional_double_field(f, 3, ctx.line_num);
  m.g13 = optional_double_field(f, 4, ctx.line_num);
  m.g22 = optional_double_field(f, 5, ctx.line_num);
  m.g23 = optional_double_field(f, 6, ctx.line_num);
  m.g33 = optional_double_field(f, 7, ctx.line_num);
  m.rho = optional_double_field(f, 8, ctx.line_num);
  m.a1 = optional_double_field(f, 9, ctx.line_num);
  m.a2 = optional_double_field(f, 10, ctx.line_num);
  m.a12 = optional_double_field(f, 11, ctx.line_num);
  m.ref_temp = optional_double_field(f, 12, ctx.line_num);
  m.ge = optional_double_field(f, 13, ctx.line_num);
  m.st = optional_double_field(f, 14, ctx.line_num);
  m.sc = optional_double_field(f, 15, ctx.line_num);
  m.ss = optional_double_field(f, 16, ctx.line_num);
  m.mcsid = CoordId(optional_int_field(f, 17, ctx.line_num));
  ctx.model.mat2_materials[m.id] = m;
}

void BdfParser::process_mat3(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT3, MID, EX, EY, EZ, NUXY, NUYZ, NUZX, RHO,
  //       GXY, GYZ, GZX, AX, AY, AZ, TREF, GE
  Mat3Material m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.ex = optional_double_field(f, 2, ctx.line_num);
  m.ey = optional_double_field(f, 3, ctx.line_num);
  m.ez = optional_double_field(f, 4, ctx.line_num);
  m.nuxy = optional_double_field(f, 5, ctx.line_num);
  m.nuyz = optional_double_field(f, 6, ctx.line_num);
  m.nuzx = optional_double_field(f, 7, ctx.line_num);
  m.rho = optional_double_field(f, 8, ctx.line_num);
  m.gxy = optional_double_field(f, 9, ctx.line_num);
  m.gyz = optional_double_field(f, 10, ctx.line_num);
  m.gzx = optional_double_field(f, 11, ctx.line_num);
  m.ax = optional_double_field(f, 12, ctx.line_num);
  m.ay = optional_double_field(f, 13, ctx.line_num);
  m.az = optional_double_field(f, 14, ctx.line_num);
  m.ref_temp = optional_double_field(f, 15, ctx.line_num);
  m.ge = optional_double_field(f, 16, ctx.line_num);
  ctx.model.mat3_materials[m.id] = m;
}

void BdfParser::process_mat4(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT4, MID, K, CP
  Mat4 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.k = optional_double_field(f, 2, ctx.line_num);
  m.cp = optional_double_field(f, 3, ctx.line_num);
  ctx.model.mat4_materials[m.id] = m;
}

void BdfParser::process_mat5(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT5, MID, KXX, KXY, KXZ, KYY, KYZ, KZZ, CP
  Mat5 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.kxx = optional_double_field(f, 2, ctx.line_num);
  m.kxy = optional_double_field(f, 3, ctx.line_num);
  m.kxz = optional_double_field(f, 4, ctx.line_num);
  m.kyy = optional_double_field(f, 5, ctx.line_num);
  m.kyz = optional_double_field(f, 6, ctx.line_num);
  m.kzz = optional_double_field(f, 7, ctx.line_num);
  m.cp = optional_double_field(f, 8, ctx.line_num);
  ctx.model.mat5_materials[m.id] = m;
}

void BdfParser::process_mat6(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT6, MID, G11, G12, G13, G14, G15, G16, G22,
  //       G23, G24, G25, G26, G33, G34, G35, G36,
  //       G44, G45, G46, G55, G56, G66, RHO, AXX,
  //       AYY, AZZ, AXY, AYZ, AZX, TREF, GE
  Mat6 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.g11 = optional_double_field(f, 2, ctx.line_num);
  m.g12 = optional_double_field(f, 3, ctx.line_num);
  m.g13 = optional_double_field(f, 4, ctx.line_num);
  m.g14 = optional_double_field(f, 5, ctx.line_num);
  m.g15 = optional_double_field(f, 6, ctx.line_num);
  m.g16 = optional_double_field(f, 7, ctx.line_num);
  m.g22 = optional_double_field(f, 8, ctx.line_num);
  m.g23 = optional_double_field(f, 9, ctx.line_num);
  m.g24 = optional_double_field(f, 10, ctx.line_num);
  m.g25 = optional_double_field(f, 11, ctx.line_num);
  m.g26 = optional_double_field(f, 12, ctx.line_num);
  m.g33 = optional_double_field(f, 13, ctx.line_num);
  m.g34 = optional_double_field(f, 14, ctx.line_num);
  m.g35 = optional_double_field(f, 15, ctx.line_num);
  m.g36 = optional_double_field(f, 16, ctx.line_num);
  m.g44 = optional_double_field(f, 17, ctx.line_num);
  m.g45 = optional_double_field(f, 18, ctx.line_num);
  m.g46 = optional_double_field(f, 19, ctx.line_num);
  m.g55 = optional_double_field(f, 20, ctx.line_num);
  m.g56 = optional_double_field(f, 21, ctx.line_num);
  m.g66 = optional_double_field(f, 22, ctx.line_num);
  m.rho = optional_double_field(f, 23, ctx.line_num);
  m.axx = optional_double_field(f, 24, ctx.line_num);
  m.ayy = optional_double_field(f, 25, ctx.line_num);
  m.azz = optional_double_field(f, 26, ctx.line_num);
  m.axy = optional_double_field(f, 27, ctx.line_num);
  m.ayz = optional_double_field(f, 28, ctx.line_num);
  m.azx = optional_double_field(f, 29, ctx.line_num);
  m.ref_temp = optional_double_field(f, 30, ctx.line_num);
  m.ge = optional_double_field(f, 31, ctx.line_num);
  ctx.model.mat6_materials[m.id] = m;
}

void BdfParser::process_mat8(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MAT8, MID, E1, E2, NU12, G12, G1Z, G2Z, RHO,
  //       A1, A2, TREF, XT, XC, YT, YC, S,
  //       GE, F12
  Mat8 m;
  m.id = MaterialId(parse_int(f[1], ctx.line_num));
  m.e1 = optional_double_field(f, 2, ctx.line_num);
  m.e2 = optional_double_field(f, 3, ctx.line_num);
  m.nu12 = optional_double_field(f, 4, ctx.line_num);
  m.g12 = optional_double_field(f, 5, ctx.line_num);
  m.g1z = optional_double_field(f, 6, ctx.line_num);
  m.g2z = optional_double_field(f, 7, ctx.line_num);
  m.rho = optional_double_field(f, 8, ctx.line_num);
  m.a1 = optional_double_field(f, 9, ctx.line_num);
  m.a2 = optional_double_field(f, 10, ctx.line_num);
  m.ref_temp = optional_double_field(f, 11, ctx.line_num);
  m.xt = optional_double_field(f, 12, ctx.line_num);
  m.xc = optional_double_field(f, 13, ctx.line_num);
  m.yt = optional_double_field(f, 14, ctx.line_num);
  m.yc = optional_double_field(f, 15, ctx.line_num);
  m.s = optional_double_field(f, 16, ctx.line_num);
  m.ge = optional_double_field(f, 17, ctx.line_num);
  m.f12 = optional_double_field(f, 18, ctx.line_num);
  ctx.model.mat8_materials[m.id] = m;
}

void BdfParser::process_pshell(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // PSHELL, PID, MID1, T, MID2, 12I/T**3, MID3, TST, NSM, Z1, Z2, MID4
  PShell p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid1 = MaterialId(parse_int(f[2], ctx.line_num));
  p.t = parse_double(f[3], ctx.line_num);
  p.mid2 =
      f[4].empty() ? MaterialId{0} : MaterialId(parse_int(f[4], ctx.line_num));
  p.twelveI_t3 = f[5].empty() ? 1.0 : parse_double(f[5], ctx.line_num);
  p.mid3 =
      f[6].empty() ? MaterialId{0} : MaterialId(parse_int(f[6], ctx.line_num));
  p.tst = f[7].empty() ? 0.833333 : parse_double(f[7], ctx.line_num);
  p.nsm = f[8].empty() ? 0.0 : parse_double(f[8], ctx.line_num);
  p.z1 = (f.size() > 9 && !f[9].empty()) ? parse_double(f[9], ctx.line_num)
                                         : -0.5 * p.t;
  p.z2 = (f.size() > 10 && !f[10].empty()) ? parse_double(f[10], ctx.line_num)
                                           : 0.5 * p.t;
  p.mid4 = (f.size() > 11 && !f[11].empty())
               ? MaterialId(parse_int(f[11], ctx.line_num))
               : MaterialId{0};
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pcomp(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // PCOMP, PID, Z0, NSM, SB, FT, TREF, GE, LAM,
  //        MID1, T1, THETA1, SOUT1, MID2, T2, THETA2, SOUT2, ...
  // A blank MIDi or Ti repeats the previous ply's value.
  const auto field = [&](size_t i) -> std::string {
    return i < f.size() ? f[i] : std::string{};
  };
  PComp p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  if (!field(2).empty())
    p.z0 = parse_double(field(2), ctx.line_num);
  p.nsm = field(3).empty() ? 0.0 : parse_double(field(3), ctx.line_num);
  p.sb = field(4).empty() ? 0.0 : parse_double(field(4), ctx.line_num);
  p.ft = field(5);
  p.tref = field(6).empty() ? 0.0 : parse_double(field(6), ctx.line_num);
  p.ge = field(7).empty() ? 0.0 : parse_double(field(7), ctx.line_num);
  std::string lam = field(8);
  std::transform(lam.begin(), lam.end(), lam.begin(), ::toupper);
  if (lam.empty())
    p.lam = LaminateOption::Default;
  else if (lam == "SYM")
    p.lam = LaminateOption::Sym;
  else if (lam == "MEM")
    p.lam = LaminateOption::Mem;
  else if (lam == "BEND")
    p.lam = LaminateOption::Bend;
  else if (lam == "SMEAR")
    p.lam = LaminateOption::Smear;
  else if (lam == "SMCORE")
    p.lam = LaminateOption::SmCore;
  else
    throw ParseError(std::format("PCOMP {}: unsupported LAM option '{}' (line {})",
                                 p.pid.value, lam, ctx.line_num));

  MaterialId mid{0};
  double t = 0.0;
  for (size_t i = 9; i < f.size(); i += 4) {
    const std::string fm = field(i), ft = field(i + 1), fth = field(i + 2),
                      fs = field(i + 3);
    if (fm.empty() && ft.empty() && fth.empty() && fs.empty())
      continue;
    if (!fm.empty())
      mid = MaterialId(parse_int(fm, ctx.line_num));
    if (!ft.empty())
      t = parse_double(ft, ctx.line_num);
    if (mid.value == 0 || t <= 0.0)
      throw ParseError(std::format(
          "PCOMP {}: ply {} needs a material and a positive thickness (line {})",
          p.pid.value, p.plies.size() + 1, ctx.line_num));
    PCompPly ply;
    ply.mid = mid;
    ply.t = t;
    ply.theta = fth.empty() ? 0.0 : parse_double(fth, ctx.line_num);
    std::string so = fs;
    std::transform(so.begin(), so.end(), so.begin(), ::toupper);
    ply.sout = (so == "YES");
    p.plies.push_back(ply);
  }
  if (p.plies.empty())
    throw ParseError(std::format("PCOMP {}: no plies (line {})", p.pid.value,
                                 ctx.line_num));
  if (p.lam == LaminateOption::Sym) {
    // The listed plies are the bottom half; mirror them about the middle.
    const auto half = p.plies;
    p.plies.insert(p.plies.end(), half.rbegin(), half.rend());
  }
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_psolid(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // PSOLID, PID, MID, CORDM, IN, STRESS, ISOP, FCTN
  PSolid p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId(parse_int(f[2], ctx.line_num));
  p.cordm = f[3].empty() ? 0 : parse_int(f[3], ctx.line_num);
  // f[4] is IN: blank, BUBBLE, 0, 2 or TWO (2x2x2), 3 or THREE (3x3x3).
  if (f.size() > 4 && !f[4].empty()) {
    std::string in = f[4];
    std::transform(in.begin(), in.end(), in.begin(), ::toupper);
    if (in == "THREE" || in == "3")
      p.integration_order = 3;
    else if (in == "TWO" || in == "2" || in == "BUBBLE" || in == "0")
      p.integration_order = 2;
    else
      throw ParseError(std::format("Line {}: PSOLID {} IN = '{}' is not supported (use "
                                   "blank, BUBBLE, TWO or THREE)",
                                   ctx.line_num, p.pid.value, f[4]));
  }
  // f[6] is ISOP: blank, REDUCED or 0 (enhanced strain, default), FULL or 1
  // (standard displacement element), EAS, or SRI (selectively reduced).
  if (f.size() > 6 && !f[6].empty()) {
    std::string isop = f[6];
    std::transform(isop.begin(), isop.end(), isop.begin(), ::toupper);
    if (isop == "SRI")
      p.isop = SolidFormulation::SRI;
    else if (isop == "EAS" || isop == "REDUCED" || isop == "0")
      p.isop = SolidFormulation::EAS;
    else if (isop == "FULL" || isop == "1")
      p.isop = SolidFormulation::Full;
    else
      throw ParseError(std::format("Line {}: PSOLID {} ISOP = '{}' is not supported (use "
                                   "blank, REDUCED, 0, FULL, 1, EAS or SRI)",
                                   ctx.line_num, p.pid.value, f[6]));
  }
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pbar(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  PBar p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId(parse_int(f[2], ctx.line_num));
  p.A = parse_double(f[3], ctx.line_num);
  p.I1 = parse_double(f[4], ctx.line_num);
  p.I2 = parse_double(f[5], ctx.line_num);
  p.J = (f.size() > 6 && !f[6].empty()) ? parse_double(f[6], ctx.line_num) : 0.0;
  p.nsm = (f.size() > 7 && !f[7].empty()) ? parse_double(f[7], ctx.line_num) : 0.0;
  // Continuation 1: stress recovery points C1 C2 D1 D2 E1 E2 F1 F2.
  // Continuation 2: K1 K2 I12.  Blank fields read as 0.0, which for K1/K2
  // means "rigid in transverse shear" (Nastran default).
  auto field = [&](const size_t i) {
    return (f.size() > i) ? parse_double(f[i], ctx.line_num) : 0.0;
  };
  for (size_t pt = 0; pt < 4; ++pt) {
    p.recovery_points[pt][0] = field(9 + 2 * pt);
    p.recovery_points[pt][1] = field(10 + 2 * pt);
  }
  p.K1 = field(17);
  p.K2 = field(18);
  p.I12 = field(19);
  reject_nonblank_fields(f, 20, ctx.line_num, "PBAR",
                         "has data beyond the I12 field");
  if (p.A < 0.0 || p.I1 < 0.0 || p.I2 < 0.0 || p.J < 0.0) {
    throw ParseError(std::format(
        "Line {}: PBAR {} requires A, I1, I2, J >= 0 (A={}, I1={}, I2={}, "
        "J={})",
        ctx.line_num, p.pid.value, p.A, p.I1, p.I2, p.J));
  }
  if (p.K1 < 0.0 || p.K2 < 0.0) {
    throw ParseError(std::format(
        "Line {}: PBAR {} shear factors must be >= 0 (K1={}, K2={})",
        ctx.line_num, p.pid.value, p.K1, p.K2));
  }
  if (p.I12 != 0.0 && !(p.I1 * p.I2 > p.I12 * p.I12)) {
    throw ParseError(std::format(
        "Line {}: PBAR {} requires I1*I2 > I12^2 when I12 is nonzero "
        "(I1={}, I2={}, I12={})",
        ctx.line_num, p.pid.value, p.I1, p.I2, p.I12));
  }
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pbarl(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PBarL p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId(parse_int(f[2], ctx.line_num));
  p.section_type = uppercase_copy(f[4]);

  const int required_dims =
      (p.section_type == "ROD")
          ? 1
          : (p.section_type == "BAR" || p.section_type == "TUBE")
                ? 2
                : (p.section_type == "BOX" || p.section_type == "CHAN" ||
                   p.section_type == "T" || p.section_type == "I1")
                      ? 4
                      : -1;
  if (required_dims < 0) {
    throw ParseError(std::format(
        "Line {}: PBARL section type '{}' is not yet supported",
        ctx.line_num, p.section_type));
  }

  std::vector<double> numeric_values;
  for (size_t i = 5; i < f.size(); ++i) {
    if (f[i].empty())
      continue;
    numeric_values.push_back(parse_double(f[i], ctx.line_num));
  }
  if (static_cast<int>(numeric_values.size()) < required_dims) {
    throw ParseError(std::format(
        "Line {}: PBARL {} requires {} dimensions, got {}", ctx.line_num,
        p.section_type, required_dims, numeric_values.size()));
  }
  // Preprocessors pad the continuation with zeros, which MSC Nastran accepts.
  // Anything else after NSM has no meaning.
  for (size_t i = static_cast<size_t>(required_dims) + 1;
       i < numeric_values.size(); ++i) {
    if (numeric_values[i] != 0.0) {
      throw ParseError(std::format(
          "Line {}: PBARL {} {} takes {} dimensions and NSM, but has the further "
          "value {}",
          ctx.line_num, p.pid.value, p.section_type, required_dims,
          numeric_values[i]));
    }
  }

  p.dimensions.assign(numeric_values.begin(),
                      numeric_values.begin() + required_dims);
  if (static_cast<int>(numeric_values.size()) > required_dims)
    p.nsm = numeric_values[static_cast<size_t>(required_dims)];
  populate_pbarl_section(p, ctx.line_num);
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pbeam(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PBeam p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId(parse_int(f[2], ctx.line_num));
  p.A = parse_double(f[3], ctx.line_num);
  p.I1 = parse_double(f[4], ctx.line_num);
  p.I2 = parse_double(f[5], ctx.line_num);
  p.I12 = (f.size() > 6 && !f[6].empty()) ? parse_double(f[6], ctx.line_num) : 0.0;
  p.J = (f.size() > 7 && !f[7].empty()) ? parse_double(f[7], ctx.line_num) : 0.0;
  p.nsm = (f.size() > 8 && !f[8].empty()) ? parse_double(f[8], ctx.line_num) : 0.0;
  reject_nonblank_fields(
      f, 9, ctx.line_num, "PBEAM",
      "continuation-based station data is not yet supported");
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_prod(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // PROD, PID, MID, A, J, C, NSM
  PRod p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId(parse_int(f[2], ctx.line_num));
  p.A = parse_double(f[3], ctx.line_num);
  p.J = parse_double(f[4], ctx.line_num);
  p.C = parse_double(f[5], ctx.line_num);
  p.nsm = parse_double(f[6], ctx.line_num);
  if (p.A < 0.0 || p.J < 0.0)
    throw ParseError(std::format("Line {}: PROD {} has negative A ({}) or J ({})",
                                 ctx.line_num, p.pid.value, p.A, p.J));
  reject_nonblank_fields(f, 7, ctx.line_num, "PROD",
                         "extra continuation data is not supported");
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pbush(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PBush p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  const std::string section_kind = uppercase_copy(f[2]);
  if (section_kind != "K") {
    throw ParseError(std::format(
        "Line {}: PBUSH '{}' section is not yet supported; only PBUSH,K is "
        "implemented",
        ctx.line_num, f[2]));
  }

  std::vector<double> values;
  for (size_t i = 3; i < f.size(); ++i) {
    if (f[i].empty())
      continue;
    values.push_back(parse_double(f[i], ctx.line_num));
  }
  if (values.size() != 6) {
    throw ParseError(std::format(
        "Line {}: PBUSH,K requires exactly 6 stiffness terms, got {}",
        ctx.line_num, values.size()));
  }
  for (int i = 0; i < 6; ++i)
    p.k[static_cast<size_t>(i)] = values[static_cast<size_t>(i)];
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pelas(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PElas p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.k = parse_double(f[2], ctx.line_num);
  p.ge = (f.size() > 3 && !f[3].empty()) ? parse_double(f[3], ctx.line_num) : 0.0;
  p.s = (f.size() > 4 && !f[4].empty()) ? parse_double(f[4], ctx.line_num) : 0.0;
  reject_nonblank_fields(f, 5, ctx.line_num, "PELAS",
                         "extra continuation data is not supported");
  ctx.model.properties[p.pid] = p;
}

void BdfParser::process_pmass(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PMass p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mass = parse_double(f[2], ctx.line_num);
  reject_nonblank_fields(f, 3, ctx.line_num, "PMASS",
                         "extra continuation data is not supported");
  ctx.model.properties[p.pid] = p;
}

/// CQUAD4/CTRIA3 continuation: blank, blank, TFLAG, T1..Tn (field indices
/// 11.. of the logical card).
void BdfParser::parse_corner_thickness(ElementData &e, const std::vector<std::string> &f,
                            int n_corners, int line) {
  const auto field = [&](size_t i) -> const std::string & {
    static const std::string empty;
    return i < f.size() ? f[i] : empty;
  };
  if (!field(11).empty())
    e.tflag = parse_int(field(11), line);
  bool any = false;
  std::vector<std::optional<double>> t(static_cast<size_t>(n_corners));
  for (int i = 0; i < n_corners; ++i) {
    const std::string &v = field(static_cast<size_t>(12 + i));
    if (!v.empty()) {
      t[static_cast<size_t>(i)] = parse_double(v, line);
      any = true;
    }
  }
  if (any)
    e.corner_thickness = std::move(t);
}

void BdfParser::process_cquad4(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CQUAD4, EID, PID, G1, G2, G3, G4, THETA/MCID, ZOFFS
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  e.type = ElementType::CQUAD4;
  for (int i = 0; i < 4; ++i)
    e.nodes.push_back(NodeId(parse_int(f[3 + i], ctx.line_num)));
  if (f.size() > 7 && !f[7].empty()) {
    if (field_is_integer_like(f[7]))
      e.mcid = CoordId(parse_int(f[7], ctx.line_num));
    else
      e.theta = parse_double(f[7], ctx.line_num);
  }
  if (f.size() > 8 && !f[8].empty())
    e.zoffs = parse_double(f[8], ctx.line_num);
  parse_corner_thickness(e, f, 4, ctx.line_num);
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_ctria3(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CTRIA3, EID, PID, G1, G2, G3, THETA/MCID, ZOFFS
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  e.type = ElementType::CTRIA3;
  for (int i = 0; i < 3; ++i)
    e.nodes.push_back(NodeId(parse_int(f[3 + i], ctx.line_num)));
  if (f.size() > 6 && !f[6].empty()) {
    if (field_is_integer_like(f[6]))
      e.mcid = CoordId(parse_int(f[6], ctx.line_num));
    else
      e.theta = parse_double(f[6], ctx.line_num);
  }
  if (f.size() > 7 && !f[7].empty())
    e.zoffs = parse_double(f[7], ctx.line_num);
  parse_corner_thickness(e, f, 3, ctx.line_num);
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_chexa(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // CHEXA, EID, PID, G1..G8 or G1..G20. Node count determines variant:
  // 8 nodes → CHEXA8, 20 nodes → CHEXA20. Nodes may span continuation lines.
  // Empty slots (e.g. blank continuation-label fields) are skipped.
  // CHEXA, EID, PID, G1..G8 (8-node linear) or G1..G20 (quadratic).  Any
  // subset of the 12 midside nodes (slots G9..G20) may be omitted positionally;
  // shape functions redistribute the absent midnode to its two adjacent
  // corners.  Element is classified as CHEXA20 as soon as any midnode slot is
  // populated.
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));

  std::array<NodeId, 20> slots{
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}};
  bool any_midnode = false;
  for (int i = 0; i < 20; ++i) {
    const int idx = 3 + i;
    if (idx < static_cast<int>(f.size()) && !f[idx].empty()) {
      slots[static_cast<size_t>(i)] =
          NodeId(parse_int(f[idx], ctx.line_num));
      if (i >= 8) any_midnode = true;
    }
  }
  for (int i = 0; i < 8; ++i) {
    if (slots[static_cast<size_t>(i)].value == 0)
      throw ParseError(std::format(
          "Line {}: CHEXA corner grid G{} is required", ctx.line_num, i + 1));
  }
  if (any_midnode) {
    e.type = ElementType::CHEXA20;
    e.nodes.assign(slots.begin(), slots.end());
  } else {
    e.type = ElementType::CHEXA8;
    e.nodes.assign(slots.begin(), slots.begin() + 8);
  }
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_ctetra(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CTETRA, EID, PID, G1..G4 (4-node linear) or G1..G10 (quadratic).  Any
  // subset of the 6 midside nodes (slots G5..G10) may be omitted positionally
  // — a blank slot means "midnode absent."  The element is classified as
  // CTETRA10 (with NodeId{0} placeholders) as soon as any midnode slot is
  // populated.  Shape functions handle the transition by redistributing the
  // absent midnode's contribution to its two adjacent corners.
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));

  // Read up to 10 grid slots positionally (slots 3..12 of f); preserve blanks.
  std::array<NodeId, 10> slots{
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}};
  bool any_midnode = false;
  for (int i = 0; i < 10; ++i) {
    const int idx = 3 + i;
    if (idx < static_cast<int>(f.size()) && !f[idx].empty()) {
      slots[static_cast<size_t>(i)] =
          NodeId(parse_int(f[idx], ctx.line_num));
      if (i >= 4) any_midnode = true;
    }
  }
  // The 4 corner grids are mandatory.
  for (int i = 0; i < 4; ++i) {
    if (slots[static_cast<size_t>(i)].value == 0)
      throw ParseError(std::format(
          "Line {}: CTETRA corner grid G{} is required", ctx.line_num, i + 1));
  }
  if (any_midnode) {
    e.type = ElementType::CTETRA10;
    e.nodes.assign(slots.begin(), slots.end());
  } else {
    e.type = ElementType::CTETRA4;
    e.nodes.assign(slots.begin(), slots.begin() + 4);
  }
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cpenta(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CPENTA, EID, PID, G1..G6 (6-node linear) or G1..G15 (quadratic, spanning
  // continuations).  Any subset of the 9 midside nodes (slots G7..G15) may be
  // omitted positionally: a blank slot means "midnode absent", stored as
  // NodeId{0}.  The element is classified as CPENTA15 as soon as any midnode
  // slot is populated; the absent midnode's shape function is folded into
  // its two corners.
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));

  std::array<NodeId, 15> slots{
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0},
      NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}, NodeId{0}};
  bool any_midnode = false;
  for (int i = 0; i < 15; ++i) {
    const int idx = 3 + i;
    if (idx < static_cast<int>(f.size()) && !f[idx].empty()) {
      slots[static_cast<size_t>(i)] = NodeId(parse_int(f[idx], ctx.line_num));
      if (i >= 6) any_midnode = true;
    }
  }
  for (int i = 15 + 3; i < static_cast<int>(f.size()); ++i)
    if (!f[static_cast<size_t>(i)].empty())
      throw ParseError(std::format(
          "Line {}: CPENTA {} has a grid in field {} beyond G15", ctx.line_num,
          e.id.value, i));
  for (int i = 0; i < 6; ++i) {
    if (slots[static_cast<size_t>(i)].value == 0)
      throw ParseError(std::format(
          "Line {}: CPENTA {} corner grid G{} is required", ctx.line_num,
          e.id.value, i + 1));
  }
  if (any_midnode) {
    e.type = ElementType::CPENTA15;
    e.nodes.assign(slots.begin(), slots.end());
  } else {
    e.type = ElementType::CPENTA6;
    e.nodes.assign(slots.begin(), slots.begin() + 6);
  }
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cbar(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CBAR;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  e.nodes.push_back(NodeId(parse_int(f[3], ctx.line_num)));
  e.nodes.push_back(NodeId(parse_int(f[4], ctx.line_num)));
  parse_orientation_or_g0(f, e, 5, ctx.line_num, std::nullopt);
  parse_line_element_ends(f, e, ctx.line_num, "CBAR");
  auto blank = [&](const size_t i) { return f.size() <= i || f[i].empty(); };
  ctx.bar_blank_fields.push_back(
      {.element_index = ctx.model.elements.size(),
       .pid = blank(2),
       .orientation = blank(5) && blank(6) && blank(7),
       .offt = blank(8)});
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_crod(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // CROD, EID, PID, G1, G2  (fields 5-8 may hold a second element, as in COSMIC)
  for (const size_t first : {size_t{1}, size_t{5}}) {
    if (f[first].empty())
      continue;
    ElementData e;
    e.id = ElementId(parse_int(f[first], ctx.line_num));
    e.type = ElementType::CROD;
    e.pid = f[first + 1].empty() ? PropertyId(e.id.value)
                                 : PropertyId(parse_int(f[first + 1], ctx.line_num));
    e.nodes.push_back(NodeId(parse_int(f[first + 2], ctx.line_num)));
    e.nodes.push_back(NodeId(parse_int(f[first + 3], ctx.line_num)));
    ctx.model.elements.push_back(std::move(e));
  }
  reject_nonblank_fields(f, 9, ctx.line_num, "CROD",
                         "extra continuation data is not supported");
}

void BdfParser::process_conrod(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CONROD, EID, G1, G2, MID, A, J, C, NSM
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  if (e.id.value <= 0)
    throw ParseError(std::format("Line {}: CONROD EID {} must be positive",
                                 ctx.line_num, e.id.value));
  e.type = ElementType::CONROD;
  e.pid = PropertyId(-e.id.value);
  e.nodes.push_back(NodeId(parse_int(f[2], ctx.line_num)));
  e.nodes.push_back(NodeId(parse_int(f[3], ctx.line_num)));

  PRod p;
  p.pid = e.pid;
  p.mid = MaterialId(parse_int(f[4], ctx.line_num));
  p.A = parse_double(f[5], ctx.line_num);
  p.J = parse_double(f[6], ctx.line_num);
  p.C = parse_double(f[7], ctx.line_num);
  p.nsm = parse_double(f[8], ctx.line_num);
  if (p.A < 0.0 || p.J < 0.0)
    throw ParseError(std::format("Line {}: CONROD {} has negative A ({}) or J ({})",
                                 ctx.line_num, e.id.value, p.A, p.J));
  reject_nonblank_fields(f, 9, ctx.line_num, "CONROD",
                         "extra continuation data is not supported");
  if (!ctx.model.properties.emplace(p.pid, p).second)
    throw ParseError(std::format("Line {}: CONROD EID {} is already in use",
                                 ctx.line_num, e.id.value));
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_conm2(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // CONM2, EID, G, CID, M, X1, X2, X3, (blank)
  //        I11, I21, I22, I31, I32, I33
  auto num = [&](const size_t i) {
    return (f.size() > i) ? parse_double(f[i], ctx.line_num) : 0.0;
  };
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CONM2;
  e.nodes.push_back(NodeId(parse_int(f[2], ctx.line_num)));
  ElementData::ConcentratedMass c;
  c.cid = (f.size() > 3) ? parse_int(f[3], ctx.line_num) : 0;
  if (c.cid < -1) {
    throw ParseError(std::format(
        "Line {}: CONM2 {} CID = {} must be -1 or a coordinate system ID",
        ctx.line_num, e.id.value, c.cid));
  }
  c.mass = num(4);
  c.offset = Vec3{num(5), num(6), num(7)};
  for (size_t k = 0; k < 6; ++k)
    c.inertia[k] = num(9 + k);
  reject_nonblank_fields(f, 15, ctx.line_num, "CONM2",
                         "has data beyond the I33 field");
  // The inertia tensor about the CG must be positive semi-definite.
  const auto &I = c.inertia;
  Eigen::Matrix3d J;
  J << I[0], -I[1], -I[3], -I[1], I[2], -I[4], -I[3], -I[4], I[5];
  const double min_eig =
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(J, Eigen::EigenvaluesOnly)
          .eigenvalues()
          .minCoeff();
  if (min_eig < -1e-12 * std::max(1.0, J.cwiseAbs().maxCoeff())) {
    // Physically impossible, but such entries appear in decks that only
    // exercise the transformation (e.g. statics without inertial loads), so
    // warn rather than refuse to run.
    log_warn(std::format(
        "Line {}: CONM2 {} inertia matrix is not positive semi-definite "
        "(smallest eigenvalue {:.6g}; I11={}, I21={}, I22={}, I31={}, I32={}, "
        "I33={}); modal and inertial-load results that use it are not "
        "physical",
        ctx.line_num, e.id.value, min_eig, I[0], I[1], I[2], I[3], I[4], I[5]));
  }
  e.conm2 = c;
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cbeam(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CBEAM;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  e.nodes.push_back(NodeId(parse_int(f[3], ctx.line_num)));
  e.nodes.push_back(NodeId(parse_int(f[4], ctx.line_num)));
  parse_orientation_or_g0(f, e, 5, ctx.line_num, std::nullopt);
  reject_nonblank_fields(
      f, 8, ctx.line_num, "CBEAM",
      "offsets, releases, and continuation-based beam data are not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cbush(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CBUSH;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  e.nodes.push_back(NodeId(parse_int(f[3], ctx.line_num)));
  e.nodes.push_back(NodeId(parse_int(f[4], ctx.line_num)));
  const CoordId cid =
      (f.size() > 8 && !f[8].empty()) ? CoordId(parse_int(f[8], ctx.line_num))
                                      : CoordId{0};
  parse_orientation_or_g0(f, e, 5, ctx.line_num, cid);
  reject_nonblank_fields(
      f, 9, ctx.line_num, "CBUSH",
      "offset and location fields beyond CID are not yet supported");
  ctx.model.elements.push_back(std::move(e));
}

/// G1, C1, G2, C2 of CELAS1/2 and CMASS1/2 (fields 3-6).  A blank or zero point
/// is ground, and a blank component reads as 0, which is how a scalar point is
/// connected (resolve_scalar_points).
void BdfParser::parse_scalar_connection(ElementData &e,
                                        const std::vector<std::string> &f,
                                        const int line) {
  for (const size_t field : {size_t{3}, size_t{5}}) {
    const int point = parse_int(f[field], line);
    if (point == 0) {
      e.first_end_grounded = e.first_end_grounded || field == 3;
      continue;
    }
    e.components[e.nodes.size()] = parse_int(f[field + 1], line);
    e.nodes.push_back(NodeId(point));
  }
  if (e.nodes.empty())
    throw ParseError(std::format(
        "Line {}: scalar element {} connects no point", line, e.id.value));
}

/// S1, S2 of CELAS3/4 and CMASS3/4 (fields 3-4), which connect scalar points
/// only.  These cards are the CELAS1/2 and CMASS1/2 forms with blank components.
void BdfParser::parse_scalar_points(ElementData &e,
                                    const std::vector<std::string> &f,
                                    const int line) {
  for (const size_t field : {size_t{3}, size_t{4}}) {
    const int point = parse_int(f[field], line);
    if (point != 0)
      e.nodes.push_back(NodeId(point));
    else if (field == 3)
      e.first_end_grounded = true;
  }
  if (e.nodes.empty())
    throw ParseError(std::format(
        "Line {}: scalar element {} connects no point", line, e.id.value));
}

void BdfParser::process_celas3(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CELAS3, EID, PID, S1, S2
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CELAS1;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  parse_scalar_points(e, f, ctx.line_num);
  reject_nonblank_fields(f, 5, ctx.line_num, "CELAS3",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_celas4(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CELAS4, EID, K, S1, S2
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CELAS2;
  e.value = parse_double(f[2], ctx.line_num);
  parse_scalar_points(e, f, ctx.line_num);
  reject_nonblank_fields(f, 5, ctx.line_num, "CELAS4",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cmass3(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CMASS3, EID, PID, S1, S2
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CMASS1;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  parse_scalar_points(e, f, ctx.line_num);
  reject_nonblank_fields(f, 5, ctx.line_num, "CMASS3",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cmass4(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // CMASS4, EID, M, S1, S2
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CMASS2;
  e.value = parse_double(f[2], ctx.line_num);
  parse_scalar_points(e, f, ctx.line_num);
  reject_nonblank_fields(f, 5, ctx.line_num, "CMASS4",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_spoint(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // SPOINT, ID1, ID2, ...  or  SPOINT, ID1, THRU, ID2
  for (const int id : expand_id_list(f, 1, ctx.line_num))
    ctx.scalar_points.insert(NodeId(id));
}

/// Adds the scalar points to the model and gives their references the component
/// the rest of the solver uses for them, 1.  As in Nastran, a scalar element
/// connection with a blank or zero component needs no SPOINT card: it defines
/// the point itself.
void BdfParser::resolve_scalar_points(ParseContext &ctx) {
  Model &model = ctx.model;
  const auto is_scalar_connection = [](const ElementData &e) {
    return e.type == ElementType::CELAS1 || e.type == ElementType::CELAS2 ||
           e.type == ElementType::CMASS1 || e.type == ElementType::CMASS2;
  };
  for (const NodeId nid : ctx.scalar_points)
    if (model.nodes.contains(nid))
      throw ParseError(std::format(
          "SPOINT {} has the same ID as a GRID; grid and scalar points share "
          "one ID space",
          nid.value));
  for (const ElementData &e : model.elements) {
    if (!is_scalar_connection(e))
      continue;
    for (size_t i = 0; i < e.nodes.size(); ++i) {
      if (e.components[i] != 0)
        continue;
      if (model.nodes.contains(e.nodes[i]))
        throw ParseError(std::format(
            "Element {} connects GRID {} with a blank or zero component, which "
            "is valid only for a scalar point",
            e.id.value, e.nodes[i].value));
      ctx.scalar_points.insert(e.nodes[i]);
    }
  }
  if (ctx.scalar_points.empty())
    return;

  for (const NodeId nid : ctx.scalar_points) {
    GridPoint point;
    point.id = nid;
    point.scalar = true;
    model.nodes.emplace(nid, point);
  }
  for (ElementData &e : model.elements)
    if (is_scalar_connection(e))
      for (size_t i = 0; i < e.nodes.size(); ++i)
        if (e.components[i] == 0)
          e.components[i] = 1;
  for (Spc &spc : model.spcs)
    if (ctx.scalar_points.contains(spc.node) && spc.dofs.mask == 0)
      spc.dofs.mask = 1;
  for (Mpc &mpc : model.mpcs)
    for (MpcTerm &term : mpc.terms)
      if (ctx.scalar_points.contains(term.node) && term.dof == 0)
        term.dof = 1;
}

void BdfParser::process_celas1(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CELAS1;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  parse_scalar_connection(e, f, ctx.line_num);
  reject_nonblank_fields(f, 7, ctx.line_num, "CELAS1",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_celas2(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CELAS2;
  e.value = parse_double(f[2], ctx.line_num);
  parse_scalar_connection(e, f, ctx.line_num);
  // GE only damps a dynamic response, which no solution here computes, so it is
  // checked and has no effect. S recovers the stress.
  if (f.size() > 7)
    static_cast<void>(parse_double(f[7], ctx.line_num));
  if (f.size() > 8)
    e.stress_coefficient = parse_double(f[8], ctx.line_num);
  reject_nonblank_fields(f, 9, ctx.line_num, "CELAS2",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cmass1(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CMASS1;
  e.pid = PropertyId(parse_int(f[2], ctx.line_num));
  parse_scalar_connection(e, f, ctx.line_num);
  reject_nonblank_fields(f, 7, ctx.line_num, "CMASS1",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_cmass2(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  ElementData e;
  e.id = ElementId(parse_int(f[1], ctx.line_num));
  e.type = ElementType::CMASS2;
  e.value = parse_double(f[2], ctx.line_num);
  parse_scalar_connection(e, f, ctx.line_num);
  reject_nonblank_fields(f, 7, ctx.line_num, "CMASS2",
                         "extra continuation data is not supported");
  ctx.model.elements.push_back(std::move(e));
}

void BdfParser::process_load(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // LOAD, SID, S, S1, L1, S2, L2, S3, L3 [continuation: S4, L4, ...]
  // SID: load set ID referenced by SUBCASE LOAD = SID
  // S:   overall scale factor applied to the sum of all sub-loads
  // Si, Li: scale factor and load set ID for each component load set
  LoadCombination combo;
  combo.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  combo.overall_scale = parse_double(f[2], ctx.line_num);

  // Fields 3,4 are (S1,L1); 5,6 are (S2,L2); etc. — may continue past field 9
  for (size_t i = 3; i + 1 < f.size(); i += 2) {
    if (f[i].empty() && f[i + 1].empty())
      continue;
    const double si = parse_double(f[i], ctx.line_num);
    const int li = parse_int(f[i + 1], ctx.line_num);
    combo.entries.emplace_back(si, LoadSetId(li));
  }

  if (combo.entries.empty())
    throw ParseError(std::format(
        "Line {}: LOAD card {} has no load set entries", ctx.line_num,
        combo.sid.value));

  ctx.model.load_combinations.emplace(combo.sid, std::move(combo));
}

void BdfParser::process_force(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // FORCE, SID, G, CID, F, N1, N2, N3
  ForceLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.node = NodeId(parse_int(f[2], ctx.line_num));
  l.cid = CoordId(f[3].empty() ? 0 : parse_int(f[3], ctx.line_num));
  l.scale = parse_double(f[4], ctx.line_num);
  l.direction =
      Vec3(parse_double(f[5], ctx.line_num), parse_double(f[6], ctx.line_num),
           parse_double(f[7], ctx.line_num));
  ctx.model.loads.emplace_back(l);
}

void BdfParser::process_sload(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // SLOAD, SID, S1, F1, S2, F2, S3, F3
  const LoadSetId sid(parse_int(f[1], ctx.line_num));
  for (const size_t field : {size_t{2}, size_t{4}, size_t{6}}) {
    if (f[field].empty())
      continue;
    SloadLoad l;
    l.sid = sid;
    l.node = NodeId(parse_int(f[field], ctx.line_num));
    l.value = parse_double(f[field + 1], ctx.line_num);
    ctx.model.loads.emplace_back(l);
  }
  reject_nonblank_fields(f, 8, ctx.line_num, "SLOAD",
                         "extra continuation data is not supported");
}

void BdfParser::process_moment(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // MOMENT, SID, G, CID, M, N1, N2, N3
  MomentLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.node = NodeId(parse_int(f[2], ctx.line_num));
  l.cid = CoordId(f[3].empty() ? 0 : parse_int(f[3], ctx.line_num));
  l.scale = parse_double(f[4], ctx.line_num);
  l.direction =
      Vec3(parse_double(f[5], ctx.line_num), parse_double(f[6], ctx.line_num),
           parse_double(f[7], ctx.line_num));
  ctx.model.loads.emplace_back(l);
}

void BdfParser::process_temp(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // TEMP, SID, G1, T1, G2, T2, G3, T3
  int sid = parse_int(f[1], ctx.line_num);
  for (int i = 0; i < 3; ++i) {
    int ni = 2 + 2 * i;
    int ti = 3 + 2 * i;
    if (ni >= static_cast<int>(f.size()) || f[ni].empty())
      break;
    TempLoad l;
    l.sid = LoadSetId(sid);
    l.node = NodeId(parse_int(f[ni], ctx.line_num));
    l.temperature = parse_double(f[ti], ctx.line_num);
    ctx.model.loads.emplace_back(l);
  }
}

void BdfParser::process_tempd(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // TEMPD, SID, T (default temperature for elements)
  int sid = parse_int(f[1], ctx.line_num);
  double T = parse_double(f[2], ctx.line_num);
  ctx.tempd_map[sid] = T;
  ctx.model.tempd[sid] = T;
}

void BdfParser::process_tempp1(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // TEMPP1, SID, EID1, TBAR, TPRIME, T1, T2
  //         EID2, EID3, ... (or EIDi THRU EIDj)
  const LoadSetId sid(parse_int(f[1], ctx.line_num));
  const double tbar = optional_double_field(f, 3, ctx.line_num);
  const double tprime = optional_double_field(f, 4, ctx.line_num);
  const bool fibre_temps = (f.size() > 5 && !f[5].empty()) || (f.size() > 6 && !f[6].empty());
  if (fibre_temps)
    log_warn(std::format(
        "TEMPP1 {} (line {}): the stress-recovery temperatures T1/T2 are not used; "
        "fibre stresses are recovered as linear through the thickness",
        sid.value, ctx.line_num));
  std::vector<int> eids{parse_int(f[2], ctx.line_num)};
  if (f.size() > 9) {
    const std::vector<int> more = expand_id_list(f, 9, ctx.line_num);
    eids.insert(eids.end(), more.begin(), more.end());
  }
  for (const int eid : eids)
    ctx.model.shell_temperatures.push_back({sid, ElementId(eid), tbar, tprime});
}

void BdfParser::process_grav(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  GravLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.cid = CoordId((f.size() > 2 && !f[2].empty()) ? parse_int(f[2], ctx.line_num)
                                                  : 0);
  l.scale = (f.size() > 3 && !f[3].empty()) ? parse_double(f[3], ctx.line_num) : 0.0;
  l.direction = Vec3((f.size() > 4) ? parse_double(f[4], ctx.line_num) : 0.0,
                     (f.size() > 5) ? parse_double(f[5], ctx.line_num) : 0.0,
                     (f.size() > 6) ? parse_double(f[6], ctx.line_num) : 0.0);
  // Field 7 is MB, the superelement Bulk Data section of CID (default 0).
  if (f.size() > 7 && !f[7].empty() && parse_int(f[7], ctx.line_num) != 0)
    throw ParseError(std::format("Line {}: GRAV MB = '{}': superelements are not supported",
                                 ctx.line_num, f[7]));
  reject_nonblank_fields(f, 8, ctx.line_num, "GRAV", "has data beyond the MB field");
  ctx.model.loads.emplace_back(l);
}

void BdfParser::process_rforce(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // RFORCE, SID, G, CID, A, R1, R2, R3, METHOD, RACC, MB, IDRF
  RforceLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.grid = NodeId(optional_int_field(f, 2, ctx.line_num));
  l.cid = CoordId(optional_int_field(f, 3, ctx.line_num));
  l.a = optional_double_field(f, 4, ctx.line_num);
  l.r = Vec3(optional_double_field(f, 5, ctx.line_num),
             optional_double_field(f, 6, ctx.line_num),
             optional_double_field(f, 7, ctx.line_num));
  // METHOD (field 8) chooses how Nastran forms the load from a coupled mass
  // matrix; here it is always M a with the element mass matrices, which is
  // exact for the linear acceleration field (Nastran's METHOD = 2).
  l.racc = optional_double_field(f, 9, ctx.line_num);
  if (optional_int_field(f, 10, ctx.line_num) != 0)
    throw ParseError(std::format("Line {}: RFORCE MB = '{}': superelements are not supported",
                                 ctx.line_num, f[10]));
  ctx.model.loads.emplace_back(l);
}

void BdfParser::process_accel(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  AccelLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.cid = CoordId((f.size() > 2 && !f[2].empty()) ? parse_int(f[2], ctx.line_num)
                                                  : 0);
  l.scale = (f.size() > 3 && !f[3].empty()) ? parse_double(f[3], ctx.line_num) : 0.0;
  l.direction = Vec3((f.size() > 4 && !f[4].empty()) ? parse_double(f[4], ctx.line_num) : 0.0,
                     (f.size() > 5 && !f[5].empty()) ? parse_double(f[5], ctx.line_num) : 0.0,
                     (f.size() > 6 && !f[6].empty()) ? parse_double(f[6], ctx.line_num) : 0.0);
  ctx.model.loads.emplace_back(l);
}

void BdfParser::process_accel1(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  Accel1Load l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.cid = CoordId((f.size() > 2 && !f[2].empty()) ? parse_int(f[2], ctx.line_num)
                                                  : 0);
  l.scale = (f.size() > 3 && !f[3].empty()) ? parse_double(f[3], ctx.line_num) : 0.0;
  l.direction = Vec3((f.size() > 4) ? parse_double(f[4], ctx.line_num) : 0.0,
                     (f.size() > 5) ? parse_double(f[5], ctx.line_num) : 0.0,
                     (f.size() > 6) ? parse_double(f[6], ctx.line_num) : 0.0);
  const std::vector<int> node_ids = expand_id_list(f, 7, ctx.line_num);
  for (int nid : node_ids)
    l.nodes.push_back(NodeId(nid));
  if (l.nodes.empty()) {
    throw ParseError(std::format(
        "Line {}: ACCEL1 requires at least one grid in the selection list",
        ctx.line_num));
  }
  ctx.model.loads.emplace_back(std::move(l));
}

void BdfParser::process_pload(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // PLOAD, SID, P, G1, G2, G3, G4
  PloadLoad l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.pressure = parse_double(f[2], ctx.line_num);

  for (int i = 3; i <= 6 && i < static_cast<int>(f.size()); ++i) {
    if (!f[i].empty())
      l.nodes.push_back(NodeId(parse_int(f[i], ctx.line_num)));
  }

  if (l.nodes.size() != 3 && l.nodes.size() != 4) {
    throw ParseError(std::format(
        "Line {}: PLOAD requires 3 or 4 grid points, got {}", ctx.line_num,
        l.nodes.size()));
  }

  std::vector<NodeId> unique_nodes = l.nodes;
  std::sort(unique_nodes.begin(), unique_nodes.end());
  unique_nodes.erase(std::unique(unique_nodes.begin(), unique_nodes.end()),
                     unique_nodes.end());
  if (unique_nodes.size() != l.nodes.size()) {
    throw ParseError(
        std::format("Line {}: PLOAD grid points must be unique", ctx.line_num));
  }

  ctx.model.loads.emplace_back(std::move(l));
}

void BdfParser::process_pload1(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // PLOAD1, SID, EID, TYPE, SCALE, X1, P1, X2, P2
  Pload1Load l;
  l.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  l.element = ElementId(parse_int(f[2], ctx.line_num));
  l.load_type = uppercase_copy(f[3]);
  l.scale_type = uppercase_copy(f[4]);
  l.x1 = parse_double(f[5], ctx.line_num);
  l.p1 = parse_double(f[6], ctx.line_num);
  if (f.size() > 7 && !f[7].empty())
    l.x2 = parse_double(f[7], ctx.line_num);
  if (f.size() > 8 && !f[8].empty())
    l.p2 = parse_double(f[8], ctx.line_num);
  ctx.model.loads.emplace_back(std::move(l));
}

void BdfParser::process_pload2(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // PLOAD2, SID, P, EID...
  const LoadSetId sid(parse_int(f[1], ctx.line_num));
  const double pressure = parse_double(f[2], ctx.line_num);
  const std::vector<int> element_ids = expand_id_list(f, 3, ctx.line_num);

  if (element_ids.empty()) {
    throw ParseError(std::format(
        "Line {}: PLOAD2 requires at least one element ID", ctx.line_num));
  }

  for (int eid : element_ids) {
    Pload2Load l;
    l.sid = sid;
    l.element = ElementId(eid);
    l.pressure = pressure;
    ctx.model.loads.emplace_back(l);
  }
}

void BdfParser::process_pload4(ParseContext &ctx,
                               const std::vector<std::string> &f) {
  // Supported forms:
  //   PLOAD4, SID, EID, P1, P2, P3, P4
  //   PLOAD4, SID, E1,  P1, P2, P3, P4, THRU, E2
  //   PLOAD4, SID, P1,  EID
  //   PLOAD4, SID, P1,  E1, ..., THRU, E2   (when P1 is clearly real-valued)
  const LoadSetId sid(parse_int(f[1], ctx.line_num));
  const bool alternate_form =
      f.size() > 3 && !f[2].empty() && !field_is_integer_like(f[2]) &&
      field_is_integer_like(f[3]);

  std::array<double, 4> pressures{};
  std::vector<int> element_ids;
  std::optional<NodeId> face_node1;
  std::optional<NodeId> face_node34;

  if (alternate_form) {
    const double p1 = parse_double(f[2], ctx.line_num);
    pressures = {p1, p1, p1, p1};

    if (f.size() > 7 && uppercase_copy(f[7]) == "THRU") {
      element_ids = expand_id_list(f, 3, ctx.line_num);
    } else {
      element_ids.push_back(parse_int(f[3], ctx.line_num));
    }
  } else {
    if (!field_is_integer_like(f[2])) {
      throw ParseError(std::format(
          "Line {}: PLOAD4 element field must be an integer element ID",
          ctx.line_num));
    }

    const double p1 = parse_double(f[3], ctx.line_num);
    pressures[0] = p1;
    pressures[1] = (f.size() > 4 && !f[4].empty()) ? parse_double(f[4], ctx.line_num)
                                                    : p1;
    pressures[2] = (f.size() > 5 && !f[5].empty()) ? parse_double(f[5], ctx.line_num)
                                                    : p1;
    pressures[3] = (f.size() > 6 && !f[6].empty()) ? parse_double(f[6], ctx.line_num)
                                                    : p1;

    if (f.size() > 7 && uppercase_copy(f[7]) == "THRU") {
      const int eid1 = parse_int(f[2], ctx.line_num);
      const int eid2 = parse_int(f[8], ctx.line_num);
      if (eid2 < eid1) {
        throw ParseError(std::format(
            "Line {}: PLOAD4 THRU range end {} is less than start {}",
            ctx.line_num, eid2, eid1));
      }
      for (int eid = eid1; eid <= eid2; ++eid)
        element_ids.push_back(eid);
    } else {
      element_ids.push_back(parse_int(f[2], ctx.line_num));
      // G1 selects a solid face, with G3/G4 the diagonally opposite corner
      // (CHEXA, CPENTA quadrilateral) or the vertex off the face (CTETRA).
      // G3/G4 is blank for a triangular face of a CPENTA.
      const bool has_g1 = f.size() > 7 && !f[7].empty();
      const bool has_g34 = f.size() > 8 && !f[8].empty();
      if (has_g34 && !has_g1)
        throw ParseError(std::format(
            "Line {}: PLOAD4 element {} gives G3/G4 ({}) without G1", ctx.line_num,
            f[2], f[8]));
      if (has_g1)
        face_node1 = NodeId(parse_int(f[7], ctx.line_num));
      if (has_g34)
        face_node34 = NodeId(parse_int(f[8], ctx.line_num));
    }
  }

  if (element_ids.empty()) {
    throw ParseError(std::format(
        "Line {}: PLOAD4 requires at least one element ID", ctx.line_num));
  }

  if (face_node1 && element_ids.size() != 1) {
    throw ParseError(std::format(
        "Line {}: PLOAD4 face grid selection cannot be combined with THRU",
        ctx.line_num));
  }

  const bool use_vector = has_any_nonblank(f, 9, 13);
  CoordId cid{0};
  Vec3 direction{0.0, 0.0, 0.0};
  if (use_vector) {
    cid = CoordId((f.size() > 9 && !f[9].empty()) ? parse_int(f[9], ctx.line_num)
                                                  : 0);
    direction = Vec3((f.size() > 10) ? parse_double(f[10], ctx.line_num) : 0.0,
                     (f.size() > 11) ? parse_double(f[11], ctx.line_num) : 0.0,
                     (f.size() > 12) ? parse_double(f[12], ctx.line_num) : 0.0);
  }

  for (int eid : element_ids) {
    Pload4Load l;
    l.sid = sid;
    l.element = ElementId(eid);
    l.pressures = pressures;
    l.use_vector = use_vector;
    l.cid = cid;
    l.direction = direction;
    l.face_node1 = face_node1;
    l.face_node34 = face_node34;
    ctx.model.loads.emplace_back(l);
  }
}

void BdfParser::process_spc(ParseContext &ctx,
                            const std::vector<std::string> &f) {
  // SPC, SID, G1, C1, D1, G2, C2, D2
  int sid = parse_int(f[1], ctx.line_num);
  for (int i = 0; i < 2; ++i) {
    int ni = 2 + 3 * i;
    int ci = 3 + 3 * i;
    int di = 4 + 3 * i;
    if (ni >= static_cast<int>(f.size()) || f[ni].empty())
      break;
    Spc spc;
    spc.sid = SpcSetId(sid);
    spc.node = NodeId(parse_int(f[ni], ctx.line_num));
    spc.dofs = DofSet::from_int(parse_int(f[ci], ctx.line_num));
    spc.value = (di < static_cast<int>(f.size()) && !f[di].empty())
                    ? parse_double(f[di], ctx.line_num)
                    : 0.0;
    ctx.model.spcs.push_back(spc);
  }
}

void BdfParser::process_spc1(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // SPC1, SID, C, G1, G2, G3, ... (or G1 THRU Gn)
  int sid = parse_int(f[1], ctx.line_num);
  DofSet dofs = DofSet::from_int(parse_int(f[2], ctx.line_num));

  // Collect node IDs, handle THRU
  std::vector<int> node_ids;
  bool thru_mode = false;
  int thru_start = 0;
  for (size_t i = 3; i < f.size(); ++i) {
    if (f[i].empty())
      continue;
    std::string upper = f[i];
    std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
    if (upper == "THRU") {
      thru_mode = true;
      if (!node_ids.empty()) node_ids.pop_back(); // start was prematurely added
    } else if (thru_mode) {
      int end = parse_int(f[i], ctx.line_num);
      for (int n = thru_start; n <= end; ++n)
        node_ids.push_back(n);
      thru_mode = false;
    } else {
      thru_start = parse_int(f[i], ctx.line_num);
      node_ids.push_back(thru_start);
    }
  }

  for (int nid : node_ids) {
    Spc spc;
    spc.sid = SpcSetId(sid);
    spc.node = NodeId(nid);
    spc.dofs = dofs;
    spc.value = 0.0;
    ctx.model.spcs.push_back(spc);
  }
}

void BdfParser::process_param(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // PARAM, NAME, VALUE
  if (f.size() < 3 || f[1].empty()) return;
  std::string name = f[1];
  std::transform(name.begin(), name.end(), name.begin(), ::toupper);
  // Numeric PARAMs are checked here, with the card's line, so a malformed
  // value is reported rather than replaced by a default where it is used.
  static const std::unordered_map<std::string, bool> numeric{
      // name -> integer (true) or real (false)
      {"WTMASS", false},   {"COUPMASS", true},  {"SNORM", false},
      {"MAXRATIO", false}, {"BAILOUT", true},   {"ASPECT", false},
      {"JACMIN", false},   {"WARP", false},     {"TAPER", false},
      {"MINANGLE", false}, {"MAXANGLE", false}, {"DUPNODTOL", false},
      {"AUTOMERGE", true}, {"EPZERO", false}};
  if (const auto it = numeric.find(name);
      it != numeric.end() && !f[2].empty() &&
      !(it->second ? parse_integer(f[2]).has_value()
                   : parse_real(f[2]).has_value()))
    throw ParseError(std::format(
        "Line {}: PARAM,{} value '{}' is not {}", ctx.line_num, name, f[2],
        it->second ? "an integer"
                   : "a real number (Nastran reals need a decimal point)"));
  ctx.model.params[name] = f[2];
}

// ── Coordinate system processors ──────────────────────────────────────────────

void BdfParser::process_cord2x(ParseContext &ctx,
                                const std::vector<std::string> &f,
                                CoordType ctype) {
  // CORD2R/CORD2C/CORD2S, CID, RID, A1, A2, A3, B1, B2, B3, C1, C2, C3
  CoordSys cs;
  cs.id   = CoordId(parse_int(f[1], ctx.line_num));
  cs.rid  = CoordId(f[2].empty() ? 0 : parse_int(f[2], ctx.line_num));
  cs.type = ctype;
  // Defining points in RID frame
  cs.pt_a = Vec3(parse_double(f[3], ctx.line_num),
                 parse_double(f[4], ctx.line_num),
                 parse_double(f[5], ctx.line_num));
  cs.pt_b = Vec3(parse_double(f[6], ctx.line_num),
                 parse_double(f[7], ctx.line_num),
                 parse_double(f[8], ctx.line_num));
  cs.pt_c = Vec3(parse_double(f[9], ctx.line_num),
                 parse_double(f[10], ctx.line_num),
                 parse_double(f[11], ctx.line_num));
  ctx.model.coord_systems[cs.id] = cs;
}

void BdfParser::process_cord1x(ParseContext &ctx,
                                const std::vector<std::string> &f,
                                CoordType ctype) {
  // CORD1R/CORD1C, CID, G1, G2, G3
  // G1=origin node, G2=Z-axis node, G3=XZ-plane node (all in basic)
  CoordSys cs;
  cs.id   = CoordId(parse_int(f[1], ctx.line_num));
  cs.rid  = CoordId{0};
  cs.type = ctype;
  cs.is_cord1   = true;
  cs.def_node_a = parse_int(f[2], ctx.line_num);
  cs.def_node_b = parse_int(f[3], ctx.line_num);
  cs.def_node_c = parse_int(f[4], ctx.line_num);
  ctx.model.coord_systems[cs.id] = cs;
}

// ── MPC processors ────────────────────────────────────────────────────────────

void BdfParser::process_mpc(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  // MPC, SID, G1, C1, A1, G2, C2, A2, ...  (continuation cards add more terms)
  // Each group of 3 fields (G, C, A) is one term.
  int sid = parse_int(f[1], ctx.line_num);
  Mpc mpc;
  mpc.sid = MpcSetId(sid);

  // Fixed-field MPC continuations reserve alignment fields between pairs of
  // terms, and logical-card flattening preserves those blanks, so blanks before
  // a point or a coefficient are skipped.  The component that follows a point is
  // read in place, since a scalar point's is blank.
  for (size_t i = 2; i < f.size();) {
    if (f[i].empty()) {
      ++i;
      continue;
    }
    size_t coeff = i + 2;
    while (coeff < f.size() && f[coeff].empty())
      ++coeff;
    if (coeff >= f.size())
      break;
    MpcTerm term;
    term.node  = NodeId(parse_int(f[i], ctx.line_num));
    term.dof   = parse_int(f[i + 1], ctx.line_num);
    term.coeff = parse_double(f[coeff], ctx.line_num);
    mpc.terms.push_back(term);
    i = coeff + 1;
  }

  if (!mpc.terms.empty())
    ctx.model.mpcs.push_back(std::move(mpc));
}

void BdfParser::process_mpcadd(ParseContext &ctx,
                                const std::vector<std::string> &f) {
  // MPCADD, SID, S1, S2, ...
  ParseContext::MpcAddCard card;
  card.sid = parse_int(f[1], ctx.line_num);
  card.line = ctx.line_num;
  for (size_t i = 2; i < f.size(); ++i)
    if (!f[i].empty())
      card.sources.push_back(parse_int(f[i], ctx.line_num));
  ctx.mpc_adds.push_back(std::move(card));
}

void BdfParser::resolve_mpcadds(ParseContext &ctx) {
  if (ctx.mpc_adds.empty())
    return;

  // Every SID an MPCADD defines holds only what its MPCADD cards name, since
  // MPCADD takes precedence over MPC cards of the same SID. A card may name its
  // own SID to mean those MPC cards, or another MPCADD to include its set.
  std::map<int, std::vector<const ParseContext::MpcAddCard *>> adds;
  for (const auto &card : ctx.mpc_adds)
    adds[card.sid].push_back(&card);

  const std::vector<Mpc> cards = std::move(ctx.model.mpcs);
  ctx.model.mpcs.clear();
  for (const Mpc &mpc : cards)
    if (!adds.contains(mpc.sid.value))
      ctx.model.mpcs.push_back(mpc);

  const auto append_cards = [&](const int sid, const int target, const int line) {
    bool found = false;
    for (const Mpc &mpc : cards) {
      if (mpc.sid.value != sid)
        continue;
      found = true;
      ctx.model.mpcs.push_back(mpc);
      ctx.model.mpcs.back().sid = MpcSetId(target);
    }
    if (!found)
      throw ParseError(std::format(
          "Line {}: MPCADD {} names MPC set {}, which no MPC or MPCADD card "
          "defines",
          line, target, sid));
  };

  std::vector<int> open;
  const auto append_set = [&](const auto &self, const int sid,
                              const int target) -> void {
    open.push_back(sid);
    for (const auto *card : adds.at(sid)) {
      for (const int source : card->sources) {
        if (source == sid || !adds.contains(source)) {
          append_cards(source, target, card->line);
        } else if (std::ranges::find(open, source) != open.end()) {
          throw ParseError(std::format(
              "Line {}: MPCADD {} names MPCADD {}, which includes it", card->line,
              sid, source));
        } else {
          self(self, source, target);
        }
      }
    }
    open.pop_back();
  };
  for (const auto &[sid, unused] : adds) {
    (void)unused;
    append_set(append_set, sid, sid);
  }
}

// ── Rigid element processors ──────────────────────────────────────────────────

void BdfParser::process_rbe2(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // RBE2, EID, GN, CM, GM1, GM2, ..., ALPHA
  Rbe2 rbe;
  rbe.eid = ElementId(parse_int(f[1], ctx.line_num));
  rbe.gn  = NodeId(parse_int(f[2], ctx.line_num));
  rbe.cm  = DofSet::from_int(parse_int(f[3], ctx.line_num));

  // GM1, GM2, ..., then ALPHA and TREF: the first real ends the grid list.
  size_t i = 4;
  for (; i < f.size(); ++i) {
    if (f[i].empty())
      continue;
    if (parse_real(without_blanks(f[i])))
      break;
    rbe.gm.push_back(NodeId(parse_int(f[i], ctx.line_num)));
  }
  if (rbe.gm.empty())
    throw ParseError(std::format("Line {}: RBE2 {} has no dependent grids",
                                 ctx.line_num, rbe.eid.value));
  std::vector<double> reals;
  for (; i < f.size(); ++i)
    if (!f[i].empty())
      reals.push_back(parse_double(f[i], ctx.line_num));
  if (reals.size() > 2)
    throw ParseError(std::format(
        "Line {}: RBE2 {}: unexpected '{}' after ALPHA and TREF", ctx.line_num,
        rbe.eid.value, reals[2]));
  if (!reals.empty()) {
    rbe.alpha = reals[0];
    if (rbe.alpha < 0.0)
      throw ParseError(std::format("Line {}: RBE2 {}: ALPHA {} is negative",
                                   ctx.line_num, rbe.eid.value, rbe.alpha));
  }
  if (reals.size() == 2)
    rbe.tref = reals[1];

  ctx.model.rbe2s.push_back(std::move(rbe));
}

void BdfParser::process_rbe3(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  // RBE3, EID, blank, REFGRID, REFC, WT1, C1, G1,1, G1,2, ..., WT2, C2, ...
  // The structure is: EID, (blank), REFGRID, REFC, then repeating weight groups:
  //   each group: weight, component_set, node1, node2, ...
  // Groups are separated by the next real-number weight field.
  Rbe3 rbe;
  rbe.eid      = ElementId(parse_int(f[1], ctx.line_num));
  // f[2] is blank (SPEC/reserved)
  rbe.ref_node = NodeId(parse_int(f[3], ctx.line_num));
  rbe.refc     = DofSet::from_int(parse_int(f[4], ctx.line_num));

  // The UM and ALPHA keywords, written bare or in quotes, end the weight
  // groups and start their own sections.
  const auto keyword = [&](const std::string &field) {
    std::string word = uppercase_copy(without_blanks(field));
    std::erase(word, '"');
    return word == "UM" || word == "ALPHA" ? word : std::string{};
  };

  // Weight groups start at field 5: a real weight, an integer component set,
  // then integer grid IDs. A weight needs its decimal point, which is what
  // separates it from a grid ID, so "1" after a grid is a grid, not a weight.
  size_t i = 5;
  while (i < f.size()) {
    if (f[i].empty()) { ++i; continue; }
    if (!keyword(f[i]).empty())
      break;

    const auto weight = parse_real(without_blanks(f[i]));
    if (!weight) {
      if (parse_integer(without_blanks(f[i])))
        throw ParseError(std::format(
            "Line {}: RBE3 {}: '{}' where a weight should start a group: a "
            "weight is a real number and needs a decimal point",
            ctx.line_num, rbe.eid.value, f[i]));
      throw ParseError(std::format("Line {}: RBE3 {}: expected a weight, found '{}'",
                                   ctx.line_num, rbe.eid.value, f[i]));
    }
    ++i;
    while (i < f.size() && f[i].empty())
      ++i;
    if (i >= f.size())
      throw ParseError(std::format("Line {}: RBE3 {}: weight {} has no component set",
                                   ctx.line_num, rbe.eid.value, *weight));

    Rbe3WeightGroup wg;
    wg.weight    = *weight;
    wg.component = DofSet::from_int(parse_int(f[i], ctx.line_num));
    ++i;

    // Grid IDs run until the next weight, keyword or the end of the card.
    while (i < f.size()) {
      if (f[i].empty()) { ++i; continue; }
      if (parse_real(without_blanks(f[i])) || !keyword(f[i]).empty())
        break;
      wg.nodes.push_back(NodeId(parse_int(f[i], ctx.line_num)));
      ++i;
    }

    if (wg.nodes.empty())
      throw ParseError(std::format("Line {}: RBE3 {}: weight group {} has no grids",
                                   ctx.line_num, rbe.eid.value, wg.weight));
    rbe.weight_groups.push_back(std::move(wg));
  }

  // "UM", GM1, CM1, GM2, CM2, ...: the dependent set in place of REFC, as
  // grid/component pairs. "ALPHA", ALPHA, TREF: thermal expansion. Each
  // section appears at most once, UM first. Blank fields between pairs are
  // the continuation layout and are skipped.
  const auto next_field = [&]() -> std::optional<std::string> {
    while (i < f.size() && f[i].empty())
      ++i;
    if (i >= f.size())
      return std::nullopt;
    return f[i++];
  };
  bool seen_um = false;
  bool seen_alpha = false;
  while (const auto field = next_field()) {
    const std::string section = keyword(*field);
    if (section.empty())
      throw ParseError(std::format(
          "Line {}: RBE3 {}: unexpected '{}' after the weight groups",
          ctx.line_num, rbe.eid.value, *field));
    if (section == "UM") {
      if (seen_um || seen_alpha)
        throw ParseError(std::format(
            "Line {}: RBE3 {}: UM must appear once, before ALPHA",
            ctx.line_num, rbe.eid.value));
      seen_um = true;
      while (i < f.size()) {
        const size_t at = i;
        const auto grid = next_field();
        if (!grid)
          break;
        if (!keyword(*grid).empty()) {
          i = at; // the next section
          break;
        }
        const auto component = next_field();
        if (!component || !keyword(*component).empty())
          throw ParseError(std::format(
              "Line {}: RBE3 {}: UM grid {} has no component", ctx.line_num,
              rbe.eid.value, *grid));
        const int components = parse_int(*component, ctx.line_num);
        if (components <= 0 || DofSet::from_int(components).mask == 0 ||
            std::to_string(components).find_first_not_of("123456") !=
                std::string::npos)
          throw ParseError(std::format(
              "Line {}: RBE3 {}: UM component '{}' is not a set of components "
              "1-6",
              ctx.line_num, rbe.eid.value, *component));
        rbe.um.push_back({NodeId(parse_int(*grid, ctx.line_num)),
                          DofSet::from_int(components)});
      }
      if (rbe.um.empty())
        throw ParseError(std::format("Line {}: RBE3 {}: UM lists no grids",
                                     ctx.line_num, rbe.eid.value));
    } else {
      if (seen_alpha)
        throw ParseError(std::format("Line {}: RBE3 {}: ALPHA appears twice",
                                     ctx.line_num, rbe.eid.value));
      seen_alpha = true;
      const auto alpha = next_field();
      if (!alpha)
        throw ParseError(std::format("Line {}: RBE3 {}: ALPHA has no value",
                                     ctx.line_num, rbe.eid.value));
      rbe.alpha = parse_double(*alpha, ctx.line_num);
      if (rbe.alpha < 0.0)
        throw ParseError(std::format(
            "Line {}: RBE3 {}: ALPHA {} is negative", ctx.line_num,
            rbe.eid.value, rbe.alpha));
      const size_t at = i;
      if (const auto tref = next_field(); tref && keyword(*tref).empty())
        rbe.tref = parse_double(*tref, ctx.line_num);
      else
        i = at;
    }
  }

  ctx.model.rbe3s.push_back(std::move(rbe));
}

// ── EIGRL processor ───────────────────────────────────────────────────────────

void BdfParser::process_eigrl(ParseContext& ctx,
                               const std::vector<std::string>& f) {
  // EIGRL, SID, V1, V2, ND, MSGLVL, MAXSET, SHFSCL, NORM
  // Field indices: 0=EIGRL, 1=SID, 2=V1, 3=V2, 4=ND, 5=MSGLVL, 6=MAXSET, 7=SHFSCL, 8=NORM
  EigRL e;
  e.sid = parse_int(f[1], ctx.line_num);
  if (f.size() > 2 && !f[2].empty())
    e.v1 = parse_double(f[2], ctx.line_num);
  if (f.size() > 3 && !f[3].empty())
    e.v2 = parse_double(f[3], ctx.line_num);
  if (f.size() > 4 && !f[4].empty())
    e.nd = parse_int(f[4], ctx.line_num);
  // Field 5 = MSGLVL, 6 = MAXSET, 7 = SHFSCL — skip
  if (f.size() > 8 && !f[8].empty()) {
    std::string norm = f[8];
    std::transform(norm.begin(), norm.end(), norm.begin(), ::toupper);
    if (norm.find("MAX") != std::string::npos)
      e.norm = EigRL::Norm::Max;
    else
      e.norm = EigRL::Norm::Mass;
  }
  ctx.model.eigrls[e.sid] = e;
}

// ── Thermal cards ───────────────────────────────────────────────────────────

namespace {

[[nodiscard]] ChbdyType parse_chbdy_type(const std::string &s, int line) {
  std::string u = s;
  std::transform(u.begin(), u.end(), u.begin(), ::toupper);
  if (u == "POINT") return ChbdyType::POINT;
  if (u == "LINE")  return ChbdyType::LINE;
  if (u == "REV")   return ChbdyType::REV;
  if (u == "AREA3") return ChbdyType::AREA3;
  if (u == "AREA4") return ChbdyType::AREA4;
  if (u == "ELCYL") return ChbdyType::ELCYL;
  if (u == "FTUBE") return ChbdyType::FTUBE;
  // Numeric legacy form (NASTRAN-95 FLAG: 1=POINT, 2=LINE, 3=REV, 4=AREA3,
  // 5=AREA4, 6=ELCYL, 7=FTUBE)
  switch (parse_integer(s).value_or(0)) {
  case 1: return ChbdyType::POINT;
  case 2: return ChbdyType::LINE;
  case 3: return ChbdyType::REV;
  case 4: return ChbdyType::AREA3;
  case 5: return ChbdyType::AREA4;
  case 6: return ChbdyType::ELCYL;
  case 7: return ChbdyType::FTUBE;
  default: break;
  }
  throw ParseError(std::format("Line {}: invalid CHBDY type '{}'", line, s));
}

[[nodiscard]] int chbdy_required_grids(ChbdyType t) {
  switch (t) {
  case ChbdyType::POINT: return 1;
  case ChbdyType::LINE:
  case ChbdyType::REV:
  case ChbdyType::ELCYL:
  case ChbdyType::FTUBE: return 2;
  case ChbdyType::AREA3: return 3;
  case ChbdyType::AREA4: return 4;
  }
  return 0;
}

} // namespace

// CHBDY, EID, PID, TYPE, G1, G2, G3, G4, blank
// +, GA1, GA2, GA3, GA4, V1, V2, V3
// TYPE may be a keyword (POINT/LINE/AREA3/AREA4/REV/ELCYL/FTUBE) or NASTRAN-95
// integer FLAG. GAi is the ambient grid corresponding to primary grid Gi.
void BdfParser::process_chbdy(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  ChbdyElement c;
  c.eid = ElementId(parse_int(f[1], ctx.line_num));
  c.pid = PropertyId(f[2].empty() ? 0 : parse_int(f[2], ctx.line_num));
  c.geom = parse_chbdy_type(f[3], ctx.line_num);
  const int n_required = chbdy_required_grids(c.geom);
  for (int i = 0; i < n_required; ++i) {
    const int idx = 4 + i;
    if (idx >= static_cast<int>(f.size()) || f[idx].empty())
      throw ParseError(std::format(
          "Line {}: CHBDY {} missing grid G{}", ctx.line_num, c.eid.value, i + 1));
    c.nodes.push_back(NodeId(parse_int(f[idx], ctx.line_num)));
  }
  c.ambient_nodes.resize(static_cast<size_t>(n_required), NodeId{0});
  for (int i = 0; i < n_required; ++i) {
    const int idx = 9 + i;
    if (idx < static_cast<int>(f.size()) && !f[idx].empty())
      c.ambient_nodes[static_cast<size_t>(i)] =
          NodeId(parse_int(f[idx], ctx.line_num));
  }
  c.orientation = Vec3(
      (f.size() > 13 && !f[13].empty()) ? parse_double(f[13], ctx.line_num) : 0.0,
      (f.size() > 14 && !f[14].empty()) ? parse_double(f[14], ctx.line_num) : 0.0,
      (f.size() > 15 && !f[15].empty()) ? parse_double(f[15], ctx.line_num) : 0.0);
  ctx.model.chbdy_elements.push_back(c);
}

// PHBDY, PID, MID, AF, E, ALPHA, R1, R2
void BdfParser::process_phbdy(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  PHBDY p;
  p.pid = PropertyId(parse_int(f[1], ctx.line_num));
  p.mid = MaterialId((f.size() > 2 && !f[2].empty())
                         ? parse_int(f[2], ctx.line_num)
                         : 0);
  p.af = (f.size() > 3 && !f[3].empty())
             ? parse_double(f[3], ctx.line_num)
             : 1.0;
  p.emissivity = (f.size() > 4 && !f[4].empty())
                     ? parse_double(f[4], ctx.line_num)
                     : 0.0;
  p.absorptivity = (f.size() > 5 && !f[5].empty())
                       ? parse_double(f[5], ctx.line_num)
                       : p.emissivity;
  p.r1 = (f.size() > 6 && !f[6].empty())
             ? parse_double(f[6], ctx.line_num)
             : 0.0;
  p.r2 = (f.size() > 7 && !f[7].empty())
             ? parse_double(f[7], ctx.line_num)
             : 0.0;
  ctx.model.phbdy_properties[p.pid] = p;
}

// QHBDY, SID, FLAG, Q0, AF, G1, G2, G3, G4
void BdfParser::process_qhbdy(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  QhbdyLoad q;
  q.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  q.geom = parse_chbdy_type(f[2], ctx.line_num);
  q.q0 = parse_double(f[3], ctx.line_num);
  if (q.geom == ChbdyType::ELCYL || q.geom == ChbdyType::FTUBE) {
    throw ParseError(std::format(
        "Line {}: QHBDY geometry must be POINT, LINE, REV, AREA3, or AREA4",
        ctx.line_num));
  }
  q.af = (f.size() > 4 && !f[4].empty()) ? parse_double(f[4], ctx.line_num) : 0.0;
  // NASTRAN-95 IFS1P: AF is mandatory (and must be > 0) for POINT and LINE,
  // whose area cannot be derived from the grid points; REV/AREA3/AREA4 take
  // their area geometrically and ignore AF.
  if ((q.geom == ChbdyType::POINT || q.geom == ChbdyType::LINE) && q.af <= 0.0)
    throw ParseError(std::format(
        "Line {}: QHBDY POINT/LINE requires a positive AF field", ctx.line_num));
  const int n_required = chbdy_required_grids(q.geom);
  for (int i = 0; i < n_required; ++i) {
    const int idx = 5 + i;
    if (idx >= static_cast<int>(f.size()) || f[idx].empty())
      throw ParseError(std::format(
          "Line {}: QHBDY missing grid G{}", ctx.line_num, i + 1));
    q.nodes.push_back(NodeId(parse_int(f[idx], ctx.line_num)));
  }
  ctx.model.loads.emplace_back(q);
}

// QBDY1, SID, Q0, EID1, EID2, ... (with optional THRU)
void BdfParser::process_qbdy1(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  Qbdy1Load q;
  q.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  q.q0  = parse_double(f[2], ctx.line_num);
  for (size_t i = 3; i < f.size(); ++i) {
    if (f[i].empty()) continue;
    std::string u = f[i];
    std::transform(u.begin(), u.end(), u.begin(), ::toupper);
    if (u == "THRU") {
      if (i + 1 >= f.size() || q.elements.empty())
        throw ParseError(std::format("Line {}: QBDY1 THRU malformed", ctx.line_num));
      const int end_id = parse_int(f[i + 1], ctx.line_num);
      const int start_id = q.elements.back().value;
      for (int e = start_id + 1; e <= end_id; ++e)
        q.elements.push_back(ElementId(e));
      ++i;
    } else {
      q.elements.push_back(ElementId(parse_int(f[i], ctx.line_num)));
    }
  }
  ctx.model.loads.emplace_back(q);
}

// QBDY2, SID, EID, Q1, Q2, Q3, Q4
void BdfParser::process_qbdy2(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  Qbdy2Load q;
  q.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  q.element = ElementId(parse_int(f[2], ctx.line_num));
  for (int i = 0; i < 4; ++i) {
    const int idx = 3 + i;
    if (idx < static_cast<int>(f.size()) && !f[idx].empty())
      q.q[i] = parse_double(f[idx], ctx.line_num);
  }
  ctx.model.loads.emplace_back(q);
}

// QVECT, SID, Q0, E1, E2, E3, EID1, EID2, ... (with optional THRU)
// Direction vector (E1,E2,E3) is in the basic frame.  Element list may include
// the keyword THRU to denote contiguous element-ID ranges.
void BdfParser::process_qvect(ParseContext &ctx,
                              const std::vector<std::string> &f) {
  QvectLoad q;
  q.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  q.q0 = parse_double(f[2], ctx.line_num);
  q.direction = Vec3(parse_double(f[3], ctx.line_num),
                     parse_double(f[4], ctx.line_num),
                     parse_double(f[5], ctx.line_num));
  for (size_t i = 6; i < f.size(); ++i) {
    if (f[i].empty()) continue;
    std::string u = f[i];
    std::transform(u.begin(), u.end(), u.begin(), ::toupper);
    if (u == "THRU") {
      if (i + 1 >= f.size() || q.elements.empty())
        throw ParseError(std::format("Line {}: QVECT THRU malformed", ctx.line_num));
      const int end_id = parse_int(f[i + 1], ctx.line_num);
      const int start_id = q.elements.back().value;
      for (int e = start_id + 1; e <= end_id; ++e)
        q.elements.push_back(ElementId(e));
      ++i;
    } else {
      q.elements.push_back(ElementId(parse_int(f[i], ctx.line_num)));
    }
  }
  ctx.model.loads.emplace_back(q);
}

// QVOL, SID, QVOL, EID1, EID2, ... (with optional THRU)
void BdfParser::process_qvol(ParseContext &ctx,
                             const std::vector<std::string> &f) {
  QvolLoad q;
  q.sid = LoadSetId(parse_int(f[1], ctx.line_num));
  q.q_vol = parse_double(f[2], ctx.line_num);
  for (size_t i = 3; i < f.size(); ++i) {
    if (f[i].empty()) continue;
    std::string u = f[i];
    std::transform(u.begin(), u.end(), u.begin(), ::toupper);
    if (u == "THRU") {
      if (i + 1 >= f.size() || q.elements.empty())
        throw ParseError(std::format("Line {}: QVOL THRU malformed", ctx.line_num));
      const int end_id = parse_int(f[i + 1], ctx.line_num);
      const int start_id = q.elements.back().value;
      for (int e = start_id + 1; e <= end_id; ++e)
        q.elements.push_back(ElementId(e));
      ++i;
    } else {
      q.elements.push_back(ElementId(parse_int(f[i], ctx.line_num)));
    }
  }
  ctx.model.loads.emplace_back(q);
}

} // namespace vibestran
