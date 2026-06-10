#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mtree/io_particle.hpp"
#include "mtree/kfr.hpp"
#include "mtree/targets.hpp"

#ifdef MTREE_HAS_OPENBLAS
#include <cblas.h>
extern "C" void openblas_set_num_threads(int num_threads);
#endif

namespace {

std::map<std::string, std::string> parse_args(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string token(argv[i]);
    if (token.rfind("--", 0) == 0) {
      const std::string key = token.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        args[key] = argv[++i];
      } else {
        args[key] = "1";
      }
    }
  }
  return args;
}

template <typename T>
T get_or(const std::map<std::string, std::string>& args, const std::string& key, const T& default_value);

template <>
int get_or(const std::map<std::string, std::string>& args, const std::string& key, const int& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : std::stoi(it->second);
}

template <>
double get_or(const std::map<std::string, std::string>& args, const std::string& key, const double& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : std::stod(it->second);
}

template <>
std::string get_or(
    const std::map<std::string, std::string>& args,
    const std::string& key,
    const std::string& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : it->second;
}

std::vector<std::string> split_csv(const std::string& text) {
  std::vector<std::string> out;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    if (comma == std::string::npos) {
      out.push_back(text.substr(start));
      break;
    }
    out.push_back(text.substr(start, comma - start));
    start = comma + 1;
  }
  return out;
}

std::vector<double> parse_csv_doubles(const std::string& text) {
  std::vector<double> out;
  if (text.empty()) {
    return out;
  }
  for (const std::string& token : split_csv(text)) {
    if (token.empty()) {
      continue;
    }
    out.push_back(std::stod(token));
  }
  return out;
}

std::vector<std::size_t> parse_csv_sizes(const std::string& text) {
  std::vector<std::size_t> out;
  if (text.empty()) {
    return out;
  }
  for (const std::string& token : split_csv(text)) {
    if (token.empty()) {
      continue;
    }
    out.push_back(static_cast<std::size_t>(std::stoull(token)));
  }
  return out;
}

std::vector<double> make_hardcoded_means(std::size_t mode_count, std::size_t d) {
  std::vector<double> means(mode_count * d, 0.0);
  for (std::size_t k = 0; k < mode_count; ++k) {
    for (std::size_t dim = 0; dim < d; ++dim) {
      const double sign = ((k + dim) % 2 == 0) ? 1.0 : -1.0;
      const double scale = 2.5 + static_cast<double>((k + dim) % 3);
      means[k * d + dim] = sign * scale;
    }
  }
  return means;
}

std::vector<double> parse_or_default(
    const std::map<std::string, std::string>& args,
    const std::string& key,
    std::size_t expected_size,
    double default_value) {
  const auto it = args.find(key);
  if (it == args.end()) {
    return std::vector<double>(expected_size, default_value);
  }
  std::vector<double> values = parse_csv_doubles(it->second);
  if (values.size() != expected_size) {
    throw std::invalid_argument("Expected " + std::to_string(expected_size) + " values for --" + key);
  }
  return values;
}

std::string make_gaussian_target_json(const mtree::GaussianMixtureParams& params) {
  std::ostringstream out;
  out << "{"
      << "\"name\":\"gaussian_mixture\","
      << "\"mode_count\":" << params.mode_count << ","
      << "\"weights\":[";
  for (std::size_t i = 0; i < params.weights.size(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << params.weights[i];
  }
  out << "],\"means\":[";
  for (std::size_t i = 0; i < params.means.size(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << params.means[i];
  }
  out << "],\"variances\":[";
  for (std::size_t i = 0; i < params.variances.size(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << params.variances[i];
  }
  out << "]}";
  return out.str();
}

std::string make_example_target_json(const mtree::TwoDExampleTargetParams& params) {
  std::ostringstream out;
  out << "{"
      << "\"name\":\"" << params.example << "\","
      << "\"prior_sigma\":" << params.prior_sigma << ","
      << "\"ystar\":" << params.ystar << ","
      << "\"sigma_eps\":" << params.sigma_eps
      << "}";
  return out.str();
}

// Reads Julia-format particle CSV: header "particle,x1,x2,...", then rows "1,v0,v1,...".
// Particles may be in any order (sorted by particle id before output).
std::vector<double> read_init_particles_csv(const std::string& path, std::size_t n, std::size_t d) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Cannot open init-particles file: " + path);
  }
  std::string line;
  std::getline(file, line); // skip header

  std::map<std::size_t, std::vector<double>> by_id;
  while (std::getline(file, line)) {
    if (line.empty()) {
      continue;
    }
    const auto tokens = split_csv(line);
    if (tokens.size() < 1 + d) {
      throw std::runtime_error("init-particles CSV row has too few columns: " + line);
    }
    const std::size_t pid = static_cast<std::size_t>(std::stoull(tokens[0]));
    std::vector<double> coords(d);
    for (std::size_t dim = 0; dim < d; ++dim) {
      coords[dim] = std::stod(tokens[1 + dim]);
    }
    by_id[pid] = std::move(coords);
  }

  if (by_id.size() != n) {
    throw std::runtime_error(
        "init-particles CSV has " + std::to_string(by_id.size()) +
        " rows, expected " + std::to_string(n));
  }

  std::vector<double> out(n * d);
  std::size_t idx = 0;
  for (const auto& [pid, coords] : by_id) {
    for (std::size_t dim = 0; dim < d; ++dim) {
      out[idx * d + dim] = coords[dim];
    }
    ++idx;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef MTREE_HAS_OPENBLAS
  // OpenBLAS links against its own libomp. Limit to 1 thread so repeated DSYSV calls
  // don't accumulate thread-pool entries, which crashes on macOS with large N.
  openblas_set_num_threads(1);
#endif
  try {
    const auto args = parse_args(argc, argv);

    const std::size_t n = static_cast<std::size_t>(get_or<int>(args, "n", 200));
    const std::size_t d = static_cast<std::size_t>(get_or<int>(args, "d", 2));
    const std::string budget_mode_name = get_or<std::string>(args, "budget-mode", "steps");
    const double duration_sec = get_or<double>(args, "duration-sec", 0.0);
    const std::size_t max_steps_for_duration =
      static_cast<std::size_t>(get_or<int>(args, "max-steps-duration", 0));
    const std::size_t steps = static_cast<std::size_t>(get_or<int>(args, "steps", 200));
    const double step_size = get_or<double>(args, "step-size", 0.02);
    const double theta = get_or<double>(args, "theta", 1.0);
    const bool approximate = get_or<int>(args, "approximate", 1) != 0;
    const std::string tree_name = get_or<std::string>(args, "tree", "vptree");
    const std::string interaction_mode_name = get_or<std::string>(args, "interaction-mode", "tree");
    const std::size_t snapshot_count = static_cast<std::size_t>(get_or<int>(args, "snapshot-count", 20));
    const std::size_t reference_sample_size = static_cast<std::size_t>(get_or<int>(args, "reference-samples", 2000));
    const std::uint64_t seed = static_cast<std::uint64_t>(get_or<int>(args, "seed", 42));
    const std::uint64_t init_seed = static_cast<std::uint64_t>(get_or<int>(args, "init-seed", 31415));
    const std::string init_particles_path = get_or<std::string>(args, "init-particles", "");
    const bool progress = get_or<int>(args, "progress", 1) != 0;
    const std::size_t progress_every = static_cast<std::size_t>(get_or<int>(args, "progress-every", 1));
    const std::filesystem::path out_dir = get_or<std::string>(args, "out", "out/manual_kfr");

    const std::string solver_name = get_or<std::string>(args, "solver", "cg");
    const std::string kernel_name = get_or<std::string>(args, "kernel", "imq");
    const double kernel_bandwidth = get_or<double>(args, "kernel-bandwidth", 0.0);
    const std::size_t solver_max_iters = static_cast<std::size_t>(get_or<int>(args, "solver-max-iters", 500));
    const double solver_tol = get_or<double>(args, "solver-tol", 1e-6);
    const double solver_diag_shift = get_or<double>(args, "solver-diag-shift", 1e-6);
    const bool solver_jacobi = get_or<int>(args, "solver-jacobi", 1) != 0;

    const std::string target_name = get_or<std::string>(args, "target-name", "gaussian_mixture");

    const std::size_t mode_count = static_cast<std::size_t>(get_or<int>(args, "mode-count", 4));
    const std::vector<double> weights = parse_or_default(args, "weights", mode_count, 1.0 / static_cast<double>(mode_count));

    std::vector<double> means;
    const auto means_it = args.find("means");
    if (means_it == args.end()) {
      means = make_hardcoded_means(mode_count, d);
    } else {
      means = parse_csv_doubles(means_it->second);
      if (means.size() != mode_count * d) {
        throw std::invalid_argument("Expected mode-count * d values for --means");
      }
    }

    const std::vector<double> variances = parse_or_default(args, "variances", mode_count * d, 1.0);
    const std::vector<std::size_t> projection_dims = parse_csv_sizes(get_or<std::string>(args, "projection-dims", "0,1"));

    mtree::TreeKind tree_kind = mtree::TreeKind::kVPTree;
    if (tree_name == "kdtree") {
      tree_kind = mtree::TreeKind::kKDTree;
    } else if (tree_name != "vptree") {
      throw std::invalid_argument("--tree must be one of: kdtree, vptree");
    }

    if (n == 0 || d == 0) {
      throw std::invalid_argument("n and d must be positive");
    }
    if (projection_dims.size() != 2) {
      throw std::invalid_argument("--projection-dims must contain exactly 2 dimensions");
    }
    if (projection_dims[0] >= d || projection_dims[1] >= d) {
      throw std::invalid_argument("projection dims must be within [0, d)");
    }

    mtree::InteractionMode interaction_mode = mtree::InteractionMode::kTree;
    if (interaction_mode_name == "tree") {
      interaction_mode = mtree::InteractionMode::kTree;
    } else if (interaction_mode_name == "exact") {
      interaction_mode = mtree::InteractionMode::kExact;
    } else {
      throw std::invalid_argument("--interaction-mode must be one of: tree, exact");
    }

    mtree::RunBudgetMode budget_mode = mtree::RunBudgetMode::kSteps;
    if (budget_mode_name == "steps") {
      budget_mode = mtree::RunBudgetMode::kSteps;
    } else if (budget_mode_name == "duration") {
      budget_mode = mtree::RunBudgetMode::kDuration;
    } else {
      throw std::invalid_argument("--budget-mode must be one of: steps, duration");
    }

    mtree::LinearSolverKind solver_kind = mtree::LinearSolverKind::kCG;
    if (solver_name == "dense") {
      solver_kind = mtree::LinearSolverKind::kDense;
    } else if (solver_name == "cg") {
      solver_kind = mtree::LinearSolverKind::kCG;
    } else if (solver_name == "bicgstab") {
      solver_kind = mtree::LinearSolverKind::kBiCGSTAB;
    } else {
      throw std::invalid_argument("--solver must be one of: dense, cg, bicgstab");
    }

    std::filesystem::create_directories(out_dir);

    std::unique_ptr<mtree::TargetDistribution> target;
    std::string target_json;

    if (target_name == "gaussian_mixture") {
      const mtree::GaussianMixtureParams target_params{
          .d = d,
          .mode_count = mode_count,
          .weights = weights,
          .means = means,
          .variances = variances,
      };
      target_json = make_gaussian_target_json(target_params);
      target = std::make_unique<mtree::GaussianMixtureTarget>(target_params);
    } else if (target_name == "donut" || target_name == "spaceships" || target_name == "butterfly") {
      if (d != 2) {
        throw std::invalid_argument("Named analytic targets require d=2");
      }
      const double prior_sigma = get_or<double>(args, "target-prior-sigma", 1.0);
      const double ystar_default = target_name == "donut" ? 2.0 : -1.0;
      const double sigma_default =
          target_name == "donut" ? 0.25 : (target_name == "spaceships" ? 0.5 : 0.6);
      const mtree::TwoDExampleTargetParams target_params{
          .example = target_name,
          .prior_sigma = prior_sigma,
          .ystar = get_or<double>(args, "target-ystar", ystar_default),
          .sigma_eps = get_or<double>(args, "target-sigma-eps", sigma_default),
      };
      target_json = make_example_target_json(target_params);
      target = std::make_unique<mtree::TwoDExampleTarget>(target_params);
    } else {
      throw std::invalid_argument("--target-name must be one of: gaussian_mixture, donut, spaceships, butterfly");
    }

    mtree::KfrRunConfig config;
    config.n = n;
    config.d = d;
    config.steps = steps;
    config.budget_mode = budget_mode;
    config.duration_sec = duration_sec;
    config.max_steps_for_duration = max_steps_for_duration;
    config.step_size = step_size;
    config.theta = theta;
    config.approximate = approximate;
    config.tree_kind = tree_kind;
    config.interaction_mode = interaction_mode;
    config.snapshot_count = snapshot_count;
    config.reference_sample_size = reference_sample_size;
    config.seed = seed;
    config.init_seed = init_seed;
    if (!init_particles_path.empty()) {
      config.initial_particles = read_init_particles_csv(init_particles_path, n, d);
    }
    config.progress = progress;
    config.progress_every = progress_every;
    config.kernel = kernel_name;
    config.kernel_bandwidth = kernel_bandwidth;
    config.solver.kind = solver_kind;
    config.solver.max_iterations = solver_max_iters;
    config.solver.tolerance = solver_tol;
    config.solver.diagonal_shift = solver_diag_shift;
    config.solver.jacobi_preconditioner = solver_jacobi;

    mtree::KfrResult result = mtree::run_kfr(config, *target);

    mtree::write_kfr_metrics_csv(out_dir / "kfr_metrics.csv", result.metrics);
    mtree::write_svgd_particles_csv(out_dir / "particles_initial.csv", result.initial_particles, n, d, "initial", 0);
    const std::size_t final_step = result.metrics.empty() ? 0 : result.metrics.back().step;
    mtree::write_svgd_particles_csv(out_dir / "particles_final.csv", result.final_particles, n, d, "final", final_step);
    mtree::write_svgd_particles_csv(
        out_dir / "reference_samples.csv",
        result.reference_samples,
        reference_sample_size,
        d,
        "reference",
        0);
    mtree::write_svgd_snapshots_csv(
      out_dir / "particle_snapshots.csv",
      result.snapshots,
      result.snapshot_steps,
      result.snapshot_times_sec,
      n,
      d);
    mtree::write_kfr_run_metadata(
        out_dir / "run_metadata.json",
        config,
      target_json,
        projection_dims,
        result.snapshot_steps);

    std::cout << "kfr n=" << n << " d=" << d
          << " budget_mode=" << budget_mode_name
          << " duration_sec=" << duration_sec
          << " steps=" << steps
          << " tree=" << tree_name << " theta=" << theta
          << " interaction_mode=" << interaction_mode_name
          << " approximate=" << (approximate ? "1" : "0")
          << " solver=" << solver_name
          << " target=" << target_name
          << " solver_tol=" << solver_tol
          << " solver_max_iters=" << solver_max_iters
          << " solver_diag_shift=" << solver_diag_shift
          << '\n';
    if (!result.metrics.empty()) {
      const auto& last = result.metrics.back();
      std::cout << "final_w1=" << last.w1 << " bandwidth=" << last.bandwidth
                << " nnz_ratio=" << last.nnz_ratio
                << " basis_size=" << last.basis_size
                << " solver_iters=" << last.solver_iters
                << " solver_residual=" << last.solver_residual
                << '\n';
    }
    std::cout << "wrote outputs to " << out_dir << '\n';
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << '\n';
    return 1;
  }
}
