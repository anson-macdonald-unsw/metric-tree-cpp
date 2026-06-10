#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mtree/svgd.hpp"
#include "mtree/targets.hpp"

namespace mtree {

enum class LinearSolverKind {
  kDense,
  kCG,
  kBiCGSTAB,
};

struct LinearSolverConfig {
  LinearSolverKind kind = LinearSolverKind::kCG;
  std::size_t max_iterations = 500;
  double tolerance = 1e-6;
  double diagonal_shift = 1e-6;
  bool jacobi_preconditioner = true;
};

struct KfrRunConfig {
  std::size_t n = 0;
  std::size_t d = 0;
  std::size_t steps = 0;
  RunBudgetMode budget_mode = RunBudgetMode::kSteps;
  double duration_sec = 0.0;
  std::size_t max_steps_for_duration = 0;
  double step_size = 0.0;
  double theta = 1.0;
  bool approximate = true;
  TreeKind tree_kind = TreeKind::kVPTree;
  InteractionMode interaction_mode = InteractionMode::kTree;
  std::size_t snapshot_count = 0;
  std::size_t reference_sample_size = 0;
  std::uint64_t seed = 0;
  std::uint64_t init_seed = 0;
  std::string kernel = "imq";
  double kernel_bandwidth = 0.0;
  std::vector<double> initial_particles; // if non-empty, overrides RNG init
  bool progress = true;
  std::size_t progress_every = 1;
  LinearSolverConfig solver{};
};

struct KfrStepMetrics {
  std::size_t step = 0;
  double time_sec = 0.0;
  double w1 = 0.0;
  double bandwidth = 0.0;
  std::size_t nnz = 0;
  std::size_t total_pairs = 0;
  double nnz_ratio = 0.0;
  std::size_t basis_size = 0;
  std::size_t solver_iters = 0;
  double solver_residual = 0.0;
  double build_ms = 0.0;
  double interactions_ms = 0.0;
  double assemble_ms = 0.0;
  double solve_ms = 0.0;
  double kfr_ms = 0.0;
};

struct KfrResult {
  std::vector<double> initial_particles; // [n * d]
  std::vector<double> final_particles;   // [n * d]
  std::vector<double> reference_samples; // [n_ref * d]
  std::vector<KfrStepMetrics> metrics;
  std::vector<std::size_t> snapshot_steps;
  std::vector<double> snapshot_times_sec;
  std::vector<double> snapshots;         // [num_snapshots * n * d]
};

KfrResult run_kfr(const KfrRunConfig& config, const TargetDistribution& target);

}  // namespace mtree
