// src/main.cpp
// Command-line driver: vibestran [options] <input.bdf> [output.f06]
//
// Default backend is the vendored LDL^T library.  Use --backend to select
// another solver when available:
//   --backend=cpu               LDL^T library (always available, default)
//   --backend=cpu-eigen         Eigen sparse Cholesky: Accelerate, else CHOLMOD,
//                               else simplicial, to check the default against
//   --backend=cpu-pcg           CPU PCG + AMG (low memory)
//   --backend=cuda              NVIDIA cuDSS sparse direct solver (requires
//   CUDA)
//                               For SOL 103 modal: uses the CUDA shift-invert
//                               Lanczos eigensolver (requires
//                               cuDSS+cuBLAS+cuSPARSE)
//   --backend=cuda-pcg          NVIDIA cuBLAS/cuSPARSE PCG (stable float64
//   path,
//                               low memory, requires CUDA)
//   --backend=cuda-pcg-mixed    NVIDIA mixed-precision PCG experiment
//                               SOL 103 modal is not supported with
//                               --backend=cuda-pcg-mixed.
//   --backend=vulkan            Vulkan PCG (requires Vulkan SDK)
//                               SOL 103 modal is not supported with
//                               --backend=vulkan.
//   --cuda-precision=<fp32|fp64> Precision for the CUDA cuDSS direct solver.
//
// Thread control (CPU backends):
//   The default is one thread per physical core: on hyperthreaded CPUs more
//   than that is slower, up to twice as slow for a direct solve of a solid.
//   Set OMP_NUM_THREADS before running to choose another count, e.g.:
//     OMP_NUM_THREADS=4 vibestran input.bdf
//
// Exit codes:
//   0  solved
//   1  bad command line or unavailable backend
//   2  deck could not be parsed
//   3  solver error before any results were written
//   4  any other error
//   5  results were written under a fatal message at the top of the F06: a
//      singular K, a solution that does not carry the load, or a failed solve
//
// Output:
//   <stem>.f06   F06 text results (always written)
//   <stem>.op2   OP2 binary results (always written)
//   <stem>.node.csv  Nodal results CSV  \  written when PARAM,CSVOUT,YES is in
//   <stem>.elem.csv  Element results CSV/  the BDF, or when --csv is passed.
//   SOL MAGSTAT writes the F06 and <stem>.mag.vtkhdf (HDF5: VTKHDF fields for
//   ParaView plus the /MAGSTAT results group) instead.
//
// Logging:
//   --log-file=<path>  Write all log output to <path> in addition to stdout.
//
// Quality checks:
//   --checkmode=lenient  Override the deck and run quality checks in LENIENT
//                        mode for this invocation.

#include "core/host_memory.hpp"
#include "core/logger.hpp"
#include "core/quality_checks.hpp"
#include "core/threads.hpp"
#include "io/bdf_parser.hpp"
#include "io/inp_parser.hpp"
#include "io/results.hpp"
#include "magnetic/solver.hpp"
#include "solver/eigensolver_backend.hpp"
#include "solver/heat_transfer_steady.hpp"
#include "solver/linear_static.hpp"
#include "solver/modal.hpp"
#include "solver/solver_backend.hpp"
#include <Eigen/Core>
#ifdef HAVE_VULKAN
#include "solver/vulkan_solver_backend.hpp"
#endif
#ifdef HAVE_CUDA
#include "solver/cuda_mixed_pcg_solver_backend.hpp"
#include "solver/cuda_pcg_solver_backend.hpp"
#include "solver/cuda_solver_backend.hpp"
#endif
#ifdef HAVE_CUDA_EIGENSOLVER
#include "solver/cuda_eigensolver_backend.hpp"
#endif
#include <algorithm>
#include <numeric>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <spdlog/spdlog.h>
#include <string_view>
#ifdef _OPENMP
#include <omp.h>
#endif

/// Results were written, but under a fatal message at the top of the F06.
static constexpr int kExitFatal = 5;

enum class BackendChoice {
  Auto,
  Cpu,
  CpuEigen,
  CpuPCG,
  Vulkan,
  Cuda,
  CudaPCG,
  CudaPCGMixed
};
enum class CudaPrecisionChoice { Float64, Float32 };

static int exit_code_of(const vibestran::SolveSummary &summary) {
  if (summary.fatals.empty())
    return 0;
  spdlog::error("{} fatal message(s) at the top of the F06; the results are not to be trusted",
                summary.fatals.size());
  return kExitFatal;
}

/// OMP_NUM_THREADS if set, else one thread per physical core for OpenMP and Eigen.
static void configure_threads() {
  int eigen_threads = vibestran::physical_core_count();
  const char *omp_threads_env = std::getenv("OMP_NUM_THREADS");
  if (omp_threads_env != nullptr && omp_threads_env[0] != '\0') {
    char *end = nullptr;
    long parsed = std::strtol(omp_threads_env, &end, 10);
    if (end != omp_threads_env && *end == '\0' && parsed > 0 &&
        parsed <= std::numeric_limits<int>::max()) {
      eigen_threads = static_cast<int>(parsed);
    } else {
      spdlog::warn("Ignoring invalid OMP_NUM_THREADS='{}'", omp_threads_env);
    }
  }

  Eigen::setNbThreads(eigen_threads);
  if (omp_threads_env != nullptr && omp_threads_env[0] != '\0') {
    spdlog::info("CPU threads: {} (from OMP_NUM_THREADS={})", Eigen::nbThreads(),
                 omp_threads_env);
  } else {
#ifdef _OPENMP
    omp_set_num_threads(eigen_threads);
#endif
    spdlog::info("CPU threads: {} (physical cores)", Eigen::nbThreads());
  }
}

/// The solver backend for --backend, or nullptr (with the reason logged) when
/// it is unavailable in this build or on this machine.
static std::unique_ptr<vibestran::SolverBackend>
make_backend(BackendChoice backend_choice,
             [[maybe_unused]] CudaPrecisionChoice cuda_precision) {
  switch (backend_choice) {
  case BackendChoice::CpuEigen:
    return std::make_unique<vibestran::EigenSolverBackend>();
  case BackendChoice::CpuPCG:
    return std::make_unique<vibestran::CpuPCGSolverBackend>();
  case BackendChoice::Cuda: {
#ifdef HAVE_CUDA
    const auto precision = cuda_precision == CudaPrecisionChoice::Float32
                               ? vibestran::CudaSolverPrecision::Float32
                               : vibestran::CudaSolverPrecision::Float64;
    auto cu = vibestran::CudaSolverBackend::try_create(precision);
    if (cu.has_value())
      return std::make_unique<vibestran::CudaSolverBackend>(std::move(*cu));
    spdlog::error("CUDA backend requested but no usable CUDA device found (none present, or too little free device memory to start)");
#else
    spdlog::error("CUDA backend was not compiled into this build");
#endif
    return nullptr;
  }
  case BackendChoice::CudaPCG: {
#ifdef HAVE_CUDA
    auto cu = vibestran::CudaPCGSolverBackend::try_create();
    if (cu.has_value())
      return std::make_unique<vibestran::CudaPCGSolverBackend>(std::move(*cu));
    spdlog::error("CUDA PCG backend requested but no usable CUDA device found (none present, or too little free device memory to start)");
#else
    spdlog::error("CUDA PCG backend was not compiled into this build");
#endif
    return nullptr;
  }
  case BackendChoice::CudaPCGMixed: {
#ifdef HAVE_CUDA
    auto cu = vibestran::CudaMixedPCGSolverBackend::try_create();
    if (cu.has_value())
      return std::make_unique<vibestran::CudaMixedPCGSolverBackend>(
          std::move(*cu));
    spdlog::error("CUDA mixed PCG backend requested but no usable CUDA device found (none present, or too little free device memory to start)");
#else
    spdlog::error("CUDA mixed PCG backend was not compiled into this build");
#endif
    return nullptr;
  }
  case BackendChoice::Vulkan: {
#ifdef HAVE_VULKAN
    auto vk = vibestran::VulkanSolverBackend::try_create();
    if (vk.has_value())
      return std::make_unique<vibestran::VulkanSolverBackend>(std::move(*vk));
    spdlog::error("Vulkan backend requested but Vulkan is unavailable");
#else
    spdlog::error("Vulkan backend was not compiled into this build");
#endif
    return nullptr;
  }
  case BackendChoice::Auto:
  case BackendChoice::Cpu:
    break;
  }
  return std::make_unique<vibestran::LdltSolverBackend>();
}

static void print_usage() {
  spdlog::error(
      "Usage: vibestran "
      "[--backend=<cpu|cpu-eigen|cpu-pcg|vulkan|cuda|cuda-pcg|cuda-pcg-mixed>]\n"
      "                      [--cuda-precision=<fp32|fp64>] [--csv]\n"
      "                      [--log-file=<path>] "
      "[--checkmode=lenient]\n"
      "                      [--no-quality-checks] [--dump-system=<prefix>]\n"
      "                      [--refine]\n"
      "                      [--amg-modes=<constant|rigid|drilling>]\n"
      "                      <input.bdf|input.inp> [output.f06]\n"
      "  --backend=cpu              LDL^T library CPU solver (default)\n"
      "  --backend=cpu-eigen        Eigen sparse Cholesky CPU solver\n"
      "  --backend=cpu-pcg          CPU PCG + AMG solver (low memory)\n"
      "  --backend=vulkan           Vulkan PCG GPU solver (requires "
      "Vulkan; SOL 101 only)\n"
      "  --backend=cuda             CUDA cuDSS direct solver "
      "(requires CUDA; SOL 101 + SOL 103)\n"
      "  --backend=cuda-pcg         CUDA PCG + AMG/IC0 GPU solver "
      "(stable float64 path; requires CUDA; SOL 101 + SOL 103)\n"
      "  --backend=cuda-pcg-mixed   CUDA mixed-precision PCG + "
      "iterative refinement experiment (requires CUDA; SOL 101 only)\n"
      "  --cuda-precision=fp32|fp64 Precision for --backend=cuda "
      "(default: fp64)\n"
      "  --csv                      Write CSV output even if "
      "PARAM,CSVOUT is not in the BDF\n"
      "  --log-file=<path>          Also write all log output to "
      "this file\n"
      "  --checkmode=lenient        Override the deck and run quality "
      "checks in LENIENT mode\n"
      "  --no-quality-checks        Skip all pre-flight quality checks\n"
      "  --refine                   Refine direct solves to full accuracy\n"
      "                             (also PARAM,REFINE,YES)\n"
      "  --amg-modes=constant|rigid|drilling\n"
      "                             Near-nullspace of the AMG preconditioner\n"
      "                             for SOL 101 on GPU PCG backends;\n"
      "                             drilling is the default (also\n"
      "                             PARAM,AMGMODES)\n"
      "  --dump-system=<prefix>     Write each subcase's reduced K (and M,\n"
      "                             F, u) in Matrix Market format and its\n"
      "                             DOF map: <prefix>_sc<N>_K.mtx etc.\n"
      "  OMP_NUM_THREADS=N          Limit CPU solver threads, e.g.:\n"
      "                             OMP_NUM_THREADS=8 vibestran "
      "input.bdf\n");
}

int main(int argc, const char *argv[]) {
  int exit_code = 0;
  // ── Argument parsing ─────────────────────────────────────────────────────
  BackendChoice backend_choice = BackendChoice::Auto;
  CudaPrecisionChoice cuda_precision = CudaPrecisionChoice::Float64;
  bool force_csv = false;
  bool force_refine = false;
  std::optional<vibestran::AmgModes> amg_modes;
  bool force_checkmode_lenient = false;
  bool skip_quality_checks = false;
  std::filesystem::path log_file_path;
  std::string dump_prefix;
  int positional = 0;
  std::filesystem::path bdf_path;
  std::filesystem::path f06_path;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg.starts_with("--cuda-precision=")) {
      std::string_view val =
          arg.substr(std::string_view("--cuda-precision=").size());
      if (val == "fp32")
        cuda_precision = CudaPrecisionChoice::Float32;
      else if (val == "fp64")
        cuda_precision = CudaPrecisionChoice::Float64;
      else {
        vibestran::init_logger();
        spdlog::error("Unknown CUDA precision '{}'. Valid: fp32, fp64", val);
        print_usage();
        return 1;
      }
    } else if (arg == "--csv") {
      force_csv = true;
    } else if (arg == "--refine") {
      force_refine = true;
    } else if (arg.starts_with("--amg-modes=")) {
      amg_modes = vibestran::parse_amg_modes(
          std::string(arg.substr(std::string_view("--amg-modes=").size())));
      if (!amg_modes) {
        spdlog::error("--amg-modes expects constant, rigid or drilling");
        return 1;
      }
    } else if (arg == "--no-quality-checks") {
      skip_quality_checks = true;
    } else if (arg.starts_with("--checkmode=")) {
      std::string_view val = arg.substr(std::string_view("--checkmode=").size());
      if (val == "lenient") {
        force_checkmode_lenient = true;
      } else {
        vibestran::init_logger();
        spdlog::error("Unknown checkmode '{}'. Valid: lenient", val);
        print_usage();
        return 1;
      }
    } else if (arg.starts_with("--dump-system=")) {
      dump_prefix =
          std::string(arg.substr(std::string_view("--dump-system=").size()));
    } else if (arg.starts_with("--log-file=")) {
      log_file_path =
          std::string(arg.substr(std::string_view("--log-file=").size()));
    } else if (arg.starts_with("--backend=")) {
      std::string_view val = arg.substr(std::string_view("--backend=").size());
      if (val == "cpu")
        backend_choice = BackendChoice::Cpu;
      else if (val == "cpu-eigen")
        backend_choice = BackendChoice::CpuEigen;
      else if (val == "cpu-pcg")
        backend_choice = BackendChoice::CpuPCG;
      else if (val == "vulkan")
        backend_choice = BackendChoice::Vulkan;
      else if (val == "cuda")
        backend_choice = BackendChoice::Cuda;
      else if (val == "cuda-pcg")
        backend_choice = BackendChoice::CudaPCG;
      else if (val == "cuda-pcg-mixed")
        backend_choice = BackendChoice::CudaPCGMixed;
      else {
        // init_logger with no file so error() goes somewhere
        vibestran::init_logger();
        spdlog::error("Unknown backend '{}'. Valid: cpu, cpu-eigen, cpu-pcg, vulkan, "
                      "cuda, cuda-pcg, cuda-pcg-mixed",
                      val);
        print_usage();
        return 1;
      }
    } else if (positional == 0) {
      bdf_path = arg;
      ++positional;
    } else if (positional == 1) {
      f06_path = arg;
      ++positional;
    } else {
      vibestran::init_logger();
      spdlog::error("Unexpected argument: {}", arg);
      print_usage();
      return 1;
    }
  }

  if (positional == 0) {
    vibestran::init_logger();
    print_usage();
    return 1;
  }

  // Initialise logger (and optional file sink) before any logging.
  vibestran::init_logger(log_file_path);
  configure_threads();

  if (cuda_precision != CudaPrecisionChoice::Float64 &&
      backend_choice != BackendChoice::Cuda) {
    spdlog::error("--cuda-precision is only supported with --backend=cuda");
    return 1;
  }

  if (f06_path.empty())
    // Uppercase extension for compatibility with the MYSTRAN validation
    // suite runner (case-sensitive filesystems).
    f06_path = std::filesystem::path(bdf_path).replace_extension(".F06");

  try {
    auto t0 = std::chrono::steady_clock::now();
    // RUN section of the F06 header; the wall time is set before each write.
    vibestran::F06RunInfo run;
    run.input = std::filesystem::absolute(bdf_path);
    for (int i = 0; i < argc; ++i)
      run.command_line += (i ? " " : "") + std::string(argv[i]);
    run.started = vibestran::local_time_text();
    run.cpu_threads = Eigen::nbThreads();
    const auto stamp = [&run, t0] {
      run.elapsed_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return &run;
    };

    spdlog::info("Reading: {}", bdf_path.string());
    std::string ext = bdf_path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (ext != ".inp") {
      auto magnetic = vibestran::magnetic::is_magnetic_deck(bdf_path);
      if (auto* error = std::get_if<vibestran::Error>(&magnetic)) {
        spdlog::error("{}", error->message);
        return 2;
      }
      if (std::get<bool>(magnetic)) {
        if (force_refine || force_checkmode_lenient || skip_quality_checks || !dump_prefix.empty()) {
          spdlog::error("SOL MAGSTAT keeps its mandatory magnetic checks; --refine, --checkmode=lenient, --no-quality-checks and --dump-system are unavailable");
          return 1;
        }
        if (!vibestran::magnetic::output_available()) {
          spdlog::error("SOL MAGSTAT writes its results as HDF5, but this build has no HDF5; install it (libhdf5-dev or brew install hdf5) and reconfigure with -Dhdf5=enabled");
          return 1;
        }
        auto parsed = vibestran::magnetic::parse_file(bdf_path);
        if (auto* error = std::get_if<vibestran::Error>(&parsed)) {
          spdlog::error("{}", error->message);
          return 2;
        }
        const auto& magnetic_model = std::get<vibestran::magnetic::Model>(parsed);
        spdlog::info("{}: {} elements, {} winding regions, {} wire segments",
                     magnetic_model.options.transient ? "Transient magnetics"
                     : magnetic_model.options.harmonic ? "Harmonic magnetics" : "Magnetostatics",
                     magnetic_model.elements.size(), magnetic_model.coils.size()+magnetic_model.planar_coils.size(), magnetic_model.wires.size());
        const auto backend = make_backend(backend_choice, cuda_precision);
        if (!backend)
          return 1;
        spdlog::info("Solver backend: {}", backend->name());
        auto solved = vibestran::magnetic::solve(magnetic_model, *backend);
        if (auto* error = std::get_if<vibestran::Error>(&solved)) {
          spdlog::error("{}", error->message);
          return 3;
        }
        const auto& results = std::get<vibestran::magnetic::Results>(solved);
        if (auto error = vibestran::magnetic::write_results(magnetic_model, results, f06_path, stamp())) {
          spdlog::error("{}", error->message);
          return 4;
        }
        for (const auto& result : results.cases)
          if (!result.has_results)
            spdlog::error("Magnetic subcase {}: no results: {}", result.id, result.failure);
          else if (result.transient)
            spdlog::info("Magnetic subcase {}: {} cycles, periodic steady state {}",
                         result.id, result.transient->cycles,
                         result.transient->converged ? "converged" : "unsettled");
          else if (result.harmonic)
            spdlog::info("Magnetic subcase {}: {:.6g} Hz, mean eddy loss {:.6g} W",
                         result.id, result.harmonic->frequency, result.harmonic->mean_loss);
          else if (result.steps.empty())
            spdlog::info("Magnetic subcase {}: residual {:.3e}, energy {:.8e} J{}", result.id,
                         result.residual, result.energy,
                         result.extrapolated ? " (BH extrapolated)" : "");
          else
            spdlog::info("Magnetic subcase {}: {} MOTION positions, largest residual {:.3e}{}",
                         result.id, result.steps.size(), result.residual,
                         result.extrapolated ? " (BH extrapolated)" : "");
        spdlog::info("Wrote magnetic F06 and VTKHDF results: {}", f06_path.string());
        return exit_code_of(results.summary);
      }
    }
    vibestran::Model model = (ext == ".inp")
                                 ? vibestran::InpParser::parse_file(bdf_path)
                                 : vibestran::BdfParser::parse_file(bdf_path);

    if (force_checkmode_lenient) {
      model.params["CHECKMODE"] = "LENIENT";
      spdlog::info("CLI override: PARAM,CHECKMODE,LENIENT");
    }

    spdlog::info("  Nodes:    {}", model.nodes.size());
    spdlog::info("  Elements: {}", model.elements.size());
    spdlog::info("  Materials:{}", model.material_count());
    spdlog::info("  Subcases: {}", model.analysis.subcases.size());

    // ── Pre-flight quality checks ─────────────────────────────────────────
    if (!skip_quality_checks) {
        auto tq0 = std::chrono::steady_clock::now();
        vibestran::QualityThresholds qt = vibestran::build_thresholds(model);
        vibestran::run_quality_checks(model, qt);
        auto tq1 = std::chrono::steady_clock::now();
        spdlog::info("quality checks: {:.3f} ms",
            std::chrono::duration<double, std::milli>(tq1 - tq0).count());
    }
    // Reading a deck frees several times the memory the model keeps.
    vibestran::release_freed_memory();


    auto backend = make_backend(backend_choice, cuda_precision);
    if (!backend)
      return 1;

    // Iterative refinement of direct solves is opt-in (--refine or
    // PARAM,REFINE,YES); a single backward-stable solve is the default, as
    // in Nastran.  PCG and fp32 backends always refine.
    bool refine = force_refine;
    if (!refine) {
      auto it = model.params.find("REFINE");
      refine = it != model.params.end() && it->second == "YES";
    }
    backend->set_refinement(refine);

    auto op2_path = std::filesystem::path(f06_path).replace_extension(".op2");

    if (model.analysis.sol == vibestran::SolutionType::HeatTransferSteady) {
      // ── SOL 153 Heat Transfer Steady-State (with optional STATICS chain) ─
      // Partition subcases by ANALYSIS keyword.  Unspecified subcases default
      // to HEAT under SOL 153.  STATICS subcases that follow run a linear
      // static pass with TEMP(LOAD)=THERMAL consuming the most recent heat
      // subcase's temperatures.
      std::vector<vibestran::SubCase> heat_subcases;
      std::vector<std::pair<size_t, vibestran::SubCase>> stat_subcases;
      for (size_t i = 0; i < model.analysis.subcases.size(); ++i) {
        const auto &sc = model.analysis.subcases[i];
        if (sc.analysis_type == vibestran::SubCaseAnalysis::Statics)
          stat_subcases.emplace_back(i, sc);
        else
          heat_subcases.push_back(sc);
      }
      if (heat_subcases.empty())
        throw vibestran::SolverError("SOL 153 deck has no HEAT subcases");

      vibestran::Model heat_model = model;
      heat_model.analysis.subcases = heat_subcases;
      spdlog::info("Solving thermal with: {}", backend->name());
      vibestran::SolverResults thermal_results;
      {
        vibestran::HeatTransferSteadySolver thsolver(std::move(backend));
        thermal_results = thsolver.solve(heat_model);
      }

      auto t1 = std::chrono::steady_clock::now();
      spdlog::info("Thermal solution complete in {:.3f} s",
                   std::chrono::duration<double>(t1 - t0).count());

      // Write thermal F06
      vibestran::F06Writer::write_thermal(thermal_results, heat_model, f06_path, stamp());
      spdlog::info("F06 written: {}", f06_path.string());
      exit_code = exit_code_of(thermal_results.summary);

      // ── STATICS chain ────────────────────────────────────────────────────
      if (!stat_subcases.empty()) {
        // Synthetic TempLoad SID for materialized temperatures.  Choose one
        // above any existing load set ID.
        int max_sid = 0;
        for (const auto &l : model.loads)
          std::visit([&](const auto &ll){ max_sid = std::max(max_sid, ll.sid.value); }, l);
        max_sid = std::accumulate(
            model.tempd.begin(), model.tempd.end(), max_sid,
            [](int m, const auto &tl) { return std::max(m, tl.first); });
        int next_sid = max_sid + 1000;

        vibestran::Model stat_model = model;
        stat_model.analysis.sol = vibestran::SolutionType::LinearStatic;
        stat_model.analysis.subcases.clear();

        for (auto [subcase_index, sc] : stat_subcases) {
          if (sc.temp_from_heat) {
            const auto heat_index = vibestran::preceding_heat_result_index(
                model.analysis.subcases, subcase_index);
            if (!heat_index || *heat_index >= thermal_results.subcases.size()) {
              throw vibestran::SolverError(std::format(
                  "STATICS subcase {} requests TEMP(LOAD)=THERMAL but no HEAT "
                  "subcase precedes it", sc.id));
            }
            const auto &th = thermal_results.subcases[*heat_index];
            for (const auto &nt : th.temperatures) {
              vibestran::TempLoad t;
              t.sid = vibestran::LoadSetId(next_sid);
              t.node = nt.node;
              t.temperature = nt.temperature;
              stat_model.loads.emplace_back(t);
            }
            sc.temp_load_set = next_sid;
            ++next_sid;
          }
          stat_model.analysis.subcases.push_back(sc);
        }

        auto chain_backend = std::make_unique<vibestran::LdltSolverBackend>();
        spdlog::info("Solving structural chain with: {}", chain_backend->name());
        chain_backend->set_refinement(refine);
        vibestran::LinearStaticSolver lsolver(std::move(chain_backend));
        lsolver.set_system_dump(dump_prefix);
        vibestran::SolverResults stat_results = lsolver.solve(stat_model);

        auto t2 = std::chrono::steady_clock::now();
        spdlog::info("Structural solution complete in {:.3f} s",
                     std::chrono::duration<double>(t2 - t1).count());

        // Append structural F06 to a sibling file <stem>.structural.F06
        auto struct_f06 =
            std::filesystem::path(f06_path).replace_extension(".structural.F06");
        vibestran::F06Writer::write(stat_results, stat_model, struct_f06, stamp());
        spdlog::info("F06 written: {}", struct_f06.string());

        auto struct_op2 =
            std::filesystem::path(f06_path).replace_extension(".structural.op2");
        vibestran::Op2Writer::write(stat_results, stat_model, struct_op2);
        spdlog::info("OP2 written: {}", struct_op2.string());
        exit_code = std::max(exit_code, exit_code_of(stat_results.summary));
      }
    } else if (model.analysis.sol == vibestran::SolutionType::Modal) {
      // ── SOL 103 Modal Analysis ───────────────────────────────────────────
      // Select eigensolver backend.
      // CUDA (cuda / cuda-pcg): use the GPU shift-invert Lanczos eigensolver
      //   when the CUDA eigensolver was compiled in; error otherwise.
      // Vulkan: not supported for modal analysis.
      // CPU / Auto: Spectra over the LDL^T library; cpu-eigen: over Accelerate or CHOLMOD.
      std::unique_ptr<vibestran::EigensolverBackend> eig_backend;

      if (backend_choice == BackendChoice::Cuda ||
          backend_choice == BackendChoice::CudaPCG) {
#ifdef HAVE_CUDA_EIGENSOLVER
        auto cu_eig = vibestran::CudaEigensolverBackend::try_create();
        if (!cu_eig.has_value()) {
          spdlog::error("CUDA eigensolver requested but no usable CUDA device found (none present, or too little free device memory to start)");
          return 1;
        }
        eig_backend = std::make_unique<vibestran::CudaEigensolverBackend>(
            std::move(*cu_eig));
#else
        spdlog::error("CUDA eigensolver was not compiled into this build "
                      "(requires cuDSS + cuBLAS + cuSPARSE)");
        return 1;
#endif
      } else if (backend_choice == BackendChoice::CudaPCGMixed) {
        spdlog::error(
            "--backend=cuda-pcg-mixed is not supported for SOL 103 "
            "modal analysis; use --backend=cuda or --backend=cuda-pcg");
        return 1;
      } else if (backend_choice == BackendChoice::Vulkan) {
        spdlog::error("--backend=vulkan is not supported for SOL 103 modal "
                      "analysis; use --backend=cuda or --backend=cpu");
        return 1;
      } else {
        eig_backend = std::make_unique<vibestran::SpectraEigensolverBackend>(
            backend_choice == BackendChoice::CpuEigen
                ? vibestran::ShiftInvertFactorization::Eigen
                : vibestran::ShiftInvertFactorization::Ldlt);
      }

      spdlog::info("Solving with: {}", eig_backend->name());
      vibestran::ModalSolver modal_solver(std::move(eig_backend));
      modal_solver.set_system_dump(dump_prefix);
      vibestran::ModalSolverResults modal_results = modal_solver.solve(model);

      auto t1 = std::chrono::steady_clock::now();
      double elapsed = std::chrono::duration<double>(t1 - t0).count();
      spdlog::info("Solution complete in {:.3f} s", elapsed);

      vibestran::F06Writer::write_modal(modal_results, model, f06_path, stamp());
      spdlog::info("F06 written: {}", f06_path.string());

      vibestran::Op2Writer::write_modal(modal_results, model, op2_path);
      spdlog::info("OP2 written: {}", op2_path.string());
      exit_code = exit_code_of(modal_results.summary);

    } else {
      // ── SOL 101 Linear Static ────────────────────────────────────────────
      spdlog::info("Solving with: {}", backend->name());
      vibestran::LinearStaticSolver solver(std::move(backend));
      solver.set_system_dump(dump_prefix);
      solver.set_amg_modes(amg_modes);
      vibestran::SolverResults results = solver.solve(model);

      auto t1 = std::chrono::steady_clock::now();
      double elapsed = std::chrono::duration<double>(t1 - t0).count();
      spdlog::info("Solution complete in {:.3f} s", elapsed);

      vibestran::F06Writer::write(results, model, f06_path, stamp());
      spdlog::info("F06 written: {}", f06_path.string());

      vibestran::Op2Writer::write(results, model, op2_path);
      spdlog::info("OP2 written: {}", op2_path.string());
      exit_code = exit_code_of(results.summary);

      // ── Write CSV (if requested via --csv or PARAM,CSVOUT,YES) ──────────
      bool write_csv = force_csv;
      if (!write_csv) {
        auto it = model.params.find("CSVOUT");
        if (it != model.params.end() && it->second == "YES")
          write_csv = true;
      }
      if (write_csv) {
        auto csv_stem = std::filesystem::path(f06_path).replace_extension("");
        vibestran::CsvWriter::write(results, model, csv_stem);
        spdlog::info("CSV written: {}.node.csv / .elem.csv", csv_stem.string());
      }
    }

  } catch (const vibestran::ParseError &e) {
    spdlog::error("Parse error: {}", e.what());
    return 2;
  } catch (const vibestran::SolverError &e) {
    spdlog::error("Solver error: {}", e.what());
    return 3;
  } catch (const std::exception &e) {
    spdlog::error("Error: {}", e.what());
    return 4;
  }
  return exit_code;
}
