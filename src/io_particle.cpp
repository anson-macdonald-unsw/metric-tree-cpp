#include "mtree/io_particle.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mtree {

namespace {

std::ofstream open_out(const std::filesystem::path& path) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open output file: " + path.string());
  }
  out << std::setprecision(17);
  return out;
}

template <typename T>
std::string join_numbers(const std::vector<T>& values) {
  std::ostringstream oss;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      oss << ",";
    }
    oss << values[i];
  }
  return oss.str();
}

}  // namespace

void write_svgd_metrics_csv(
    const std::filesystem::path& path,
    const std::vector<SvgdStepMetrics>& metrics) {
  std::ofstream out = open_out(path);
  out << "step,time_sec,w1,bandwidth,theta,nnz,total_pairs,nnz_ratio,build_ms,interactions_ms,svgd_ms\n";
  for (const SvgdStepMetrics& row : metrics) {
    out << row.step << "," << row.time_sec << "," << row.w1 << "," << row.bandwidth << ","
        << row.theta << "," << row.nnz << "," << row.total_pairs << "," << row.nnz_ratio << ","
        << row.build_ms << "," << row.interactions_ms << "," << row.svgd_ms << "\n";
  }
}

void write_svgd_particles_csv(
    const std::filesystem::path& path,
    const std::vector<double>& particles,
    std::size_t n,
    std::size_t d,
    const std::string& phase,
    std::size_t step) {
  if (particles.size() != n * d) {
    throw std::invalid_argument("particles size must be n * d");
  }

  std::ofstream out = open_out(path);
  out << "phase,step,particle,dim,value\n";
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t dim = 0; dim < d; ++dim) {
      out << phase << "," << step << "," << i << "," << dim << "," << particles[i * d + dim]
          << "\n";
    }
  }
}

void write_svgd_snapshots_csv(
    const std::filesystem::path& path,
    const std::vector<double>& snapshots,
    const std::vector<std::size_t>& snapshot_steps,
    const std::vector<double>& snapshot_times_sec,
    std::size_t n,
    std::size_t d) {
  if (snapshot_steps.empty()) {
    std::ofstream out = open_out(path);
    out << "snapshot_index,step,time_sec,particle,dim,value\n";
    return;
  }

  const std::size_t chunk = n * d;
  if (snapshots.size() != snapshot_steps.size() * chunk) {
    throw std::invalid_argument("snapshots size must be snapshot_steps.size() * n * d");
  }
  if (snapshot_times_sec.size() != snapshot_steps.size()) {
    throw std::invalid_argument("snapshot_times_sec size must match snapshot_steps size");
  }

  std::ofstream out = open_out(path);
  out << "snapshot_index,step,time_sec,particle,dim,value\n";
  for (std::size_t s = 0; s < snapshot_steps.size(); ++s) {
    const std::size_t offset = s * chunk;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t dim = 0; dim < d; ++dim) {
        out << s << "," << snapshot_steps[s] << "," << snapshot_times_sec[s] << "," << i << "," << dim << ","
            << snapshots[offset + i * d + dim] << "\n";
      }
    }
  }
}

void write_svgd_run_metadata(
    const std::filesystem::path& path,
    const SvgdRunConfig& config,
  const std::string& target_json,
    const std::vector<std::size_t>& projection_dims,
    const std::vector<std::size_t>& snapshot_steps) {
  std::ofstream out = open_out(path);
  out << "{\n";
  out << "  \"run_kind\": \"svgd\",\n";
  out << "  \"n\": " << config.n << ",\n";
  out << "  \"d\": " << config.d << ",\n";
  out << "  \"budget_mode\": \""
      << (config.budget_mode == RunBudgetMode::kDuration ? "duration" : "steps")
      << "\",\n";
  out << "  \"duration_sec\": " << config.duration_sec << ",\n";
  out << "  \"max_steps_for_duration\": " << config.max_steps_for_duration << ",\n";
  out << "  \"steps\": " << config.steps << ",\n";
  out << "  \"step_size\": " << config.step_size << ",\n";
  out << "  \"theta\": " << config.theta << ",\n";
  out << "  \"approximate\": " << (config.approximate ? "true" : "false") << ",\n";
    out << "  \"interaction_mode\": \""
      << (config.interaction_mode == InteractionMode::kExact ? "exact" : "tree")
      << "\",\n";
  out << "  \"tree_kind\": \"" << (config.tree_kind == TreeKind::kKDTree ? "kdtree" : "vptree")
      << "\",\n";
  out << "  \"kernel\": \"" << config.kernel << "\",\n";
  out << "  \"seed\": " << config.seed << ",\n";
  out << "  \"init_seed\": " << config.init_seed << ",\n";
  out << "  \"reference_sample_size\": " << config.reference_sample_size << ",\n";
  out << "  \"target\": " << target_json << ",\n";
  out << "  \"projection_dims\": [" << join_numbers(projection_dims) << "],\n";
  out << "  \"snapshot_steps\": [" << join_numbers(snapshot_steps) << "]\n";
  out << "}\n";
}

void write_kfr_metrics_csv(
    const std::filesystem::path& path,
    const std::vector<KfrStepMetrics>& metrics) {
  std::ofstream out = open_out(path);
  out << "step,time_sec,w1,bandwidth,nnz,total_pairs,nnz_ratio,basis_size,solver_iters,solver_residual,build_ms,interactions_ms,assemble_ms,solve_ms,kfr_ms\n";
  for (const KfrStepMetrics& row : metrics) {
    out << row.step << "," << row.time_sec << "," << row.w1 << "," << row.bandwidth << ","
        << row.nnz << "," << row.total_pairs << "," << row.nnz_ratio << ","
        << row.basis_size << "," << row.solver_iters << "," << row.solver_residual << ","
        << row.build_ms << "," << row.interactions_ms << "," << row.assemble_ms << ","
        << row.solve_ms << "," << row.kfr_ms << "\n";
  }
}

void write_kfr_run_metadata(
    const std::filesystem::path& path,
    const KfrRunConfig& config,
  const std::string& target_json,
    const std::vector<std::size_t>& projection_dims,
    const std::vector<std::size_t>& snapshot_steps) {
  std::ofstream out = open_out(path);
  out << "{\n";
  out << "  \"run_kind\": \"kfr\",\n";
  out << "  \"n\": " << config.n << ",\n";
  out << "  \"d\": " << config.d << ",\n";
  out << "  \"budget_mode\": \""
      << (config.budget_mode == RunBudgetMode::kDuration ? "duration" : "steps")
      << "\",\n";
  out << "  \"duration_sec\": " << config.duration_sec << ",\n";
  out << "  \"max_steps_for_duration\": " << config.max_steps_for_duration << ",\n";
  out << "  \"steps\": " << config.steps << ",\n";
  out << "  \"step_size\": " << config.step_size << ",\n";
  out << "  \"theta\": " << config.theta << ",\n";
  out << "  \"approximate\": " << (config.approximate ? "true" : "false") << ",\n";
  out << "  \"interaction_mode\": \""
      << (config.interaction_mode == InteractionMode::kExact ? "exact" : "tree")
      << "\",\n";
  out << "  \"tree_kind\": \"" << (config.tree_kind == TreeKind::kKDTree ? "kdtree" : "vptree")
      << "\",\n";
  out << "  \"kernel\": \"" << config.kernel << "\",\n";
  out << "  \"kernel_bandwidth\": " << config.kernel_bandwidth << ",\n";
  out << "  \"seed\": " << config.seed << ",\n";
  out << "  \"init_seed\": " << config.init_seed << ",\n";
  out << "  \"reference_sample_size\": " << config.reference_sample_size << ",\n";

  std::string solver_name = "cg";
  if (config.solver.kind == LinearSolverKind::kDense) {
    solver_name = "dense";
  } else if (config.solver.kind == LinearSolverKind::kBiCGSTAB) {
    solver_name = "bicgstab";
  }
  out << "  \"solver\": {\n";
  out << "    \"kind\": \"" << solver_name << "\",\n";
  out << "    \"max_iterations\": " << config.solver.max_iterations << ",\n";
  out << "    \"tolerance\": " << config.solver.tolerance << ",\n";
  out << "    \"diagonal_shift\": " << config.solver.diagonal_shift << ",\n";
  out << "    \"jacobi_preconditioner\": "
      << (config.solver.jacobi_preconditioner ? "true" : "false") << "\n";
  out << "  },\n";

  out << "  \"target\": " << target_json << ",\n";
  out << "  \"projection_dims\": [" << join_numbers(projection_dims) << "],\n";
  out << "  \"snapshot_steps\": [" << join_numbers(snapshot_steps) << "]\n";
  out << "}\n";
}

}  // namespace mtree
