#include "mtree/targets.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace mtree {

namespace {

constexpr double kEps = 1e-12;
constexpr double kPi = 3.14159265358979323846;

}  // namespace

GaussianMixtureTarget::GaussianMixtureTarget(GaussianMixtureParams params) : params_(std::move(params)) {
  if (params_.d == 0 || params_.mode_count == 0) {
    throw std::invalid_argument("GaussianMixtureTarget requires d > 0 and mode_count > 0");
  }
  if (params_.weights.size() != params_.mode_count) {
    throw std::invalid_argument("weights must have length mode_count");
  }
  if (params_.means.size() != params_.mode_count * params_.d) {
    throw std::invalid_argument("means must have size mode_count * d");
  }
  if (params_.variances.size() != params_.mode_count * params_.d) {
    throw std::invalid_argument("variances must have size mode_count * d");
  }

  for (double& v : params_.variances) {
    if (v <= 0.0) {
      throw std::invalid_argument("all variances must be positive");
    }
  }

  const double w_sum = std::accumulate(params_.weights.begin(), params_.weights.end(), 0.0);
  if (w_sum <= kEps) {
    throw std::invalid_argument("weights must sum to a positive value");
  }

  normalized_weights_ = params_.weights;
  for (double& w : normalized_weights_) {
    if (w < 0.0) {
      throw std::invalid_argument("weights must be non-negative");
    }
    w /= w_sum;
  }
}

std::vector<double> GaussianMixtureTarget::score(const std::vector<double>& points, std::size_t n) const {
  if (points.size() != n * params_.d) {
    throw std::invalid_argument("points size must be n * d");
  }

  std::vector<double> out(n * params_.d, 0.0);
  std::vector<double> log_terms(params_.mode_count, 0.0);

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t row_off = i * params_.d;

    double row_max = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < params_.mode_count; ++k) {
      const std::size_t mode_off = k * params_.d;
      double quad = 0.0;
      double norm_term = 0.0;
      for (std::size_t dim = 0; dim < params_.d; ++dim) {
        const double var = params_.variances[mode_off + dim];
        const double diff = points[row_off + dim] - params_.means[mode_off + dim];
        quad += (diff * diff) / var;
        norm_term += std::log(2.0 * kPi * var);
      }
      const double safe_weight = std::max(normalized_weights_[k], kEps);
      const double logp = std::log(safe_weight) - 0.5 * norm_term - 0.5 * quad;
      log_terms[k] = logp;
      row_max = std::max(row_max, logp);
    }

    double denom = 0.0;
    for (std::size_t k = 0; k < params_.mode_count; ++k) {
      denom += std::exp(log_terms[k] - row_max);
    }

    for (std::size_t k = 0; k < params_.mode_count; ++k) {
      const double resp = std::exp(log_terms[k] - row_max) / denom;
      const std::size_t mode_off = k * params_.d;
      for (std::size_t dim = 0; dim < params_.d; ++dim) {
        const double var = params_.variances[mode_off + dim];
        const double diff = points[row_off + dim] - params_.means[mode_off + dim];
        out[row_off + dim] += resp * (-diff / var);
      }
    }
  }

  return out;
}

std::vector<double> GaussianMixtureTarget::sample(std::size_t n, std::uint64_t seed) const {
  std::vector<double> out(n * params_.d, 0.0);
  std::mt19937_64 rng(seed);
  std::discrete_distribution<std::size_t> mode_dist(normalized_weights_.begin(), normalized_weights_.end());

  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t k = mode_dist(rng);
    const std::size_t mode_off = k * params_.d;
    const std::size_t row_off = i * params_.d;
    for (std::size_t dim = 0; dim < params_.d; ++dim) {
      const double mean = params_.means[mode_off + dim];
      const double stddev = std::sqrt(params_.variances[mode_off + dim]);
      std::normal_distribution<double> normal(mean, stddev);
      out[row_off + dim] = normal(rng);
    }
  }

  return out;
}

}  // namespace mtree
