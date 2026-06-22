#include "mtree/svgd.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/metrics.hpp"
#include "mtree/particle_system.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace mtree {

namespace {

std::unique_ptr<BinaryMetricTree> make_tree(TreeKind kind, PointSet points) {
  if (kind == TreeKind::kKDTree) {
    return std::make_unique<KDTree>(std::move(points));
  }
  return std::make_unique<VPTree>(std::move(points));
}

PointSet make_point_set_from_flat(const std::vector<double>& flat, std::size_t n, std::size_t d) {
  PointSet points(n, d);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      points(i, j) = flat[i * d + j];
    }
  }
  return points;
}

void append_snapshot(std::vector<double>& snapshots, const std::vector<double>& particles) {
  snapshots.insert(snapshots.end(), particles.begin(), particles.end());
}

double median_or_default(std::vector<double>& values, double fallback) {
  if (values.empty()) {
    return fallback;
  }
  const std::size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
  double med = values[mid];
  if (values.size() % 2 == 0 && mid > 0) {
    std::nth_element(
        values.begin(),
        values.begin() + static_cast<std::ptrdiff_t>(mid - 1),
        values.begin() + static_cast<std::ptrdiff_t>(mid));
    med = 0.5 * (med + values[mid - 1]);
  }
  return med;
}

}  // namespace

SvgdResult run_svgd(const SvgdRunConfig& config, const TargetDistribution& target) {
  if (config.n == 0 || config.d == 0) {
    throw std::invalid_argument("SVGD config requires n > 0 and d > 0");
  }
  if (target.dimension() != config.d) {
    throw std::invalid_argument("SVGD config d must match target dimension");
  }
  if (config.budget_mode == RunBudgetMode::kSteps && config.steps == 0) {
    throw std::invalid_argument("SVGD config requires steps > 0 in step-budget mode");
  }
  if (config.budget_mode == RunBudgetMode::kDuration && config.duration_sec <= 0.0) {
    throw std::invalid_argument("SVGD config requires duration_sec > 0 in duration-budget mode");
  }
  if (config.step_size <= 0.0) {
    throw std::invalid_argument("SVGD config requires step_size > 0");
  }
  if (config.reference_sample_size == 0) {
    throw std::invalid_argument("SVGD config requires reference_sample_size > 0");
  }
  if (config.kernel != "rbf") {
    throw std::invalid_argument("Only kernel=rbf is currently supported");
  }
  if (config.progress_every == 0) {
    throw std::invalid_argument("SVGD config requires progress_every >= 1");
  }

  SvgdResult result;
  result.initial_particles.assign(config.n * config.d, 0.0);
  result.final_particles.assign(config.n * config.d, 0.0);

  std::mt19937_64 init_rng(config.init_seed);
  std::uniform_real_distribution<double> init_dist(-2.0, 2.0);
  for (double& x : result.initial_particles) {
    x = init_dist(init_rng);
  }
  result.final_particles = result.initial_particles;

  result.reference_samples = target.sample(config.reference_sample_size, config.seed + 101);

  const bool is_duration_budget = config.budget_mode == RunBudgetMode::kDuration;

  std::vector<double> snapshot_time_targets;
  SnapshotPlan step_plan;
  if (is_duration_budget) {
    if (config.snapshot_count > 0) {
      snapshot_time_targets.reserve(config.snapshot_count);
      if (config.snapshot_count == 1) {
        snapshot_time_targets.push_back(config.duration_sec);
      } else {
        for (std::size_t i = 0; i < config.snapshot_count; ++i) {
          const double t = static_cast<double>(i) / static_cast<double>(config.snapshot_count - 1);
          snapshot_time_targets.push_back(t * config.duration_sec);
        }
      }
    }
    result.snapshot_steps.reserve(snapshot_time_targets.size());
    result.snapshot_times_sec.reserve(snapshot_time_targets.size());
    result.snapshots.reserve(snapshot_time_targets.size() * config.n * config.d);
    if (!snapshot_time_targets.empty() && snapshot_time_targets.front() <= 0.0) {
      append_snapshot(result.snapshots, result.final_particles);
      result.snapshot_steps.push_back(0);
      result.snapshot_times_sec.push_back(0.0);
    }
  } else {
    step_plan = make_snapshot_plan(config.steps, config.snapshot_count);
    result.snapshot_steps = step_plan.steps;
    result.snapshot_times_sec.assign(result.snapshot_steps.size(), 0.0);
    result.snapshots.reserve(result.snapshot_steps.size() * config.n * config.d);
    if (step_in_plan(step_plan, 0)) {
      append_snapshot(result.snapshots, result.final_particles);
    }
  }

  const auto run_start = std::chrono::steady_clock::now();

  SvgdStepMetrics initial{};
  initial.step = 0;
  initial.time_sec = 0.0;
  initial.w1 = avg_w1_per_dim(
      result.final_particles,
      config.n,
      config.d,
      result.reference_samples,
      config.reference_sample_size);
  initial.total_pairs = config.interaction_mode == InteractionMode::kExact
      ? config.n * config.n
      : config.n * (2 * config.n - 1);
  result.metrics.push_back(initial);

  std::vector<double> g(config.n * config.d, 0.0);
  std::vector<double> repulsive(config.n * config.d, 0.0);

  double current_theta = config.theta;
  std::size_t step = 1;
  std::size_t next_time_target_idx =
      (!snapshot_time_targets.empty() && snapshot_time_targets.front() <= 0.0) ? 1 : 0;

  while (true) {
    if (!is_duration_budget && step > config.steps) {
      break;
    }
    if (is_duration_budget && config.max_steps_for_duration > 0 && step > config.max_steps_for_duration) {
      break;
    }

    std::fill(g.begin(), g.end(), 0.0);
    std::fill(repulsive.begin(), repulsive.end(), 0.0);

    const auto build_t0 = std::chrono::steady_clock::now();
    const auto interact_t0 = build_t0;
    auto build_t1 = build_t0;
    auto interact_t1 = build_t0;
    const auto svgd_t0 = std::chrono::steady_clock::now();

    double h = 0.0;
    std::size_t nnz = 0;
    std::size_t total_pairs = 0;

    if (config.interaction_mode == InteractionMode::kTree) {
      PointSet points = make_point_set_from_flat(result.final_particles, config.n, config.d);
      std::unique_ptr<BinaryMetricTree> tree = make_tree(config.tree_kind, std::move(points));
      tree->build();
      build_t1 = std::chrono::steady_clock::now();

      const SparseInteractions interactions =
          compute_hierarchical_interactions(*tree, current_theta, config.approximate, true);
      interact_t1 = std::chrono::steady_clock::now();

      const auto& nodes = tree->nodes();
      const std::size_t num_nodes = nodes.size();
      std::vector<double> centers(num_nodes * config.d, 0.0);
      for (std::size_t k = 0; k < num_nodes; ++k) {
        for (std::size_t dim = 0; dim < config.d; ++dim) {
          centers[k * config.d + dim] = nodes[k].center_of_mass[dim];
        }
      }
      const std::vector<double> scores = target.score(centers, num_nodes);

      h = rbf_bandwidth_from_median_sq(interactions.median_sq, config.n);
      const double inv_n = 1.0 / static_cast<double>(config.n);

      for (std::size_t row = 0; row < config.n; ++row) {
        const std::int64_t start = interactions.node_counts.indptr[row];
        const std::int64_t end = interactions.node_counts.indptr[row + 1];
        for (std::int64_t idx = start; idx < end; ++idx) {
          const std::size_t id = static_cast<std::size_t>(idx);
          const std::size_t col = static_cast<std::size_t>(interactions.node_counts.indices[id]);
          const double weight = interactions.node_counts.data[id] * inv_n;
          const double sq_dist = interactions.squared_distances.data[id];
          const double k_val = std::exp(-sq_dist / h);

          for (std::size_t dim = 0; dim < config.d; ++dim) {
            const std::size_t p_idx = row * config.d + dim;
            const std::size_t c_idx = col * config.d + dim;
            const double center_minus_x = centers[c_idx] - result.final_particles[p_idx];
            g[p_idx] += weight * k_val * scores[c_idx];
            repulsive[p_idx] += -weight * k_val * center_minus_x;
          }
        }
      }

      nnz = interactions.node_counts.indices.size();
      total_pairs = config.n * (2 * config.n - 1);
    } else {
      build_t1 = build_t0;
      interact_t1 = interact_t0;

      const std::vector<double> scores = target.score(result.final_particles, config.n);
      std::vector<double> sq_dists;
      sq_dists.reserve(config.n * config.n);
      for (std::size_t i = 0; i < config.n; ++i) {
        for (std::size_t j = 0; j < config.n; ++j) {
          double sq = 0.0;
          for (std::size_t dim = 0; dim < config.d; ++dim) {
            const double diff =
                result.final_particles[j * config.d + dim] - result.final_particles[i * config.d + dim];
            sq += diff * diff;
          }
          sq_dists.push_back(sq);
        }
      }
      const double med_sq = median_or_default(sq_dists, 1.0);
      h = rbf_bandwidth_from_median_sq(med_sq, config.n);

      const double inv_n = 1.0 / static_cast<double>(config.n);
      for (std::size_t i = 0; i < config.n; ++i) {
        for (std::size_t j = 0; j < config.n; ++j) {
          double sq = 0.0;
          for (std::size_t dim = 0; dim < config.d; ++dim) {
            const double diff =
                result.final_particles[j * config.d + dim] - result.final_particles[i * config.d + dim];
            sq += diff * diff;
          }
          const double k_val = std::exp(-sq / h);
          for (std::size_t dim = 0; dim < config.d; ++dim) {
            const std::size_t p_idx = i * config.d + dim;
            const std::size_t q_idx = j * config.d + dim;
            const double xj_minus_xi = result.final_particles[q_idx] - result.final_particles[p_idx];
            g[p_idx] += inv_n * k_val * scores[q_idx];
            repulsive[p_idx] += -inv_n * k_val * xj_minus_xi;
          }
        }
      }

      nnz = config.n * config.n;
      total_pairs = nnz;
    }

    for (std::size_t i = 0; i < config.n * config.d; ++i) {
      const double phi = g[i] + 2.0 * repulsive[i] / h;
      result.final_particles[i] += config.step_size * phi;
    }

    const auto svgd_t1 = std::chrono::steady_clock::now();

    SvgdStepMetrics row{};
    row.step = step;
    row.time_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
    row.w1 = avg_w1_per_dim(
        result.final_particles,
        config.n,
        config.d,
        result.reference_samples,
        config.reference_sample_size);
    row.bandwidth = h;
    row.theta = current_theta;
    row.nnz = nnz;
    row.total_pairs = total_pairs;
    row.nnz_ratio = row.total_pairs > 0
        ? static_cast<double>(row.nnz) / static_cast<double>(row.total_pairs)
        : 0.0;
    row.build_ms =
        std::chrono::duration<double, std::milli>(build_t1 - build_t0).count();
    row.interactions_ms =
        std::chrono::duration<double, std::milli>(interact_t1 - interact_t0).count();
    row.svgd_ms =
        std::chrono::duration<double, std::milli>(svgd_t1 - svgd_t0).count();

    result.metrics.push_back(row);

    // Adaptive theta: adjust theta so nnz_ratio converges to target_sparsity.
    // Higher theta causes more tree recursion → HIGHER nnz_ratio, so:
    //   nnz_ratio > target → decrease theta to prune more aggressively
    //   nnz_ratio < target → increase theta to allow more interactions
    if (config.target_sparsity > 0.0 && config.interaction_mode == InteractionMode::kTree
        && row.nnz_ratio > 0.0) {
      const double ratio = config.target_sparsity / row.nnz_ratio;
      current_theta *= std::pow(ratio, 0.002);
      current_theta = std::max(0.3, std::min(current_theta, 5.0));
    }

    if (is_duration_budget) {
      while (next_time_target_idx < snapshot_time_targets.size()
             && row.time_sec + 1e-12 >= snapshot_time_targets[next_time_target_idx]) {
        append_snapshot(result.snapshots, result.final_particles);
        result.snapshot_steps.push_back(step);
        result.snapshot_times_sec.push_back(row.time_sec);
        ++next_time_target_idx;
      }
    }

    if (config.progress
      && (step == 1
        || (!is_duration_budget && step == config.steps)
        || (step % config.progress_every == 0))) {
      const double elapsed = row.time_sec;
      const double avg_sec_per_step = elapsed / static_cast<double>(step);
      const double eta_sec = is_duration_budget
        ? std::max(config.duration_sec - elapsed, 0.0)
        : avg_sec_per_step * static_cast<double>(config.steps - step);
      const double pct = is_duration_budget
        ? 100.0 * std::min(elapsed / config.duration_sec, 1.0)
        : 100.0 * static_cast<double>(step) / static_cast<double>(config.steps);

      std::cout << "[svgd] step=" << step;
      if (!is_duration_budget) {
        std::cout << "/" << config.steps;
      }
      std::cout << " (" << std::fixed << std::setprecision(1) << pct << "%)"
                << " elapsed_s=" << std::setprecision(2) << elapsed
                << " eta_s=" << eta_sec
                << " w1=" << std::setprecision(5) << row.w1
                << " nnz_ratio=" << std::setprecision(5) << row.nnz_ratio
                << " build_ms=" << std::setprecision(2) << row.build_ms
                << " interactions_ms=" << row.interactions_ms
                << " svgd_ms=" << row.svgd_ms
                << std::endl;
    }

    if (!is_duration_budget && step_in_plan(step_plan, step)) {
      append_snapshot(result.snapshots, result.final_particles);
    }

    if (is_duration_budget && row.time_sec >= config.duration_sec) {
      break;
    }

    ++step;
  }

  if (!is_duration_budget) {
    std::size_t snap_i = 0;
    for (const std::size_t s_step : result.snapshot_steps) {
      double t = 0.0;
      for (const auto& m : result.metrics) {
        if (m.step == s_step) {
          t = m.time_sec;
          break;
        }
      }
      if (snap_i < result.snapshot_times_sec.size()) {
        result.snapshot_times_sec[snap_i] = t;
      }
      ++snap_i;
    }
  } else if (!snapshot_time_targets.empty() && next_time_target_idx < snapshot_time_targets.size()) {
    const std::size_t final_step = result.metrics.empty() ? 0 : result.metrics.back().step;
    const double final_time = result.metrics.empty() ? 0.0 : result.metrics.back().time_sec;
    while (next_time_target_idx < snapshot_time_targets.size()) {
      append_snapshot(result.snapshots, result.final_particles);
      result.snapshot_steps.push_back(final_step);
      result.snapshot_times_sec.push_back(final_time);
      ++next_time_target_idx;
    }
  }

  return result;
}

}  // namespace mtree
