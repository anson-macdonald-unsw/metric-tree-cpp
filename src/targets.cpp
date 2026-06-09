#include "mtree/targets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <random>

namespace mtree {

namespace {

constexpr double kEps = 1e-12;
constexpr double kPi = 3.14159265358979323846;

}  // namespace

TwoDExampleTarget::TwoDExampleTarget(TwoDExampleTargetParams params) : params_(std::move(params)) {
  if (params_.prior_sigma <= 0.0) {
    throw std::invalid_argument("TwoDExampleTarget requires prior_sigma > 0");
  }
  if (params_.sigma_eps <= 0.0) {
    throw std::invalid_argument("TwoDExampleTarget requires sigma_eps > 0");
  }
  if (params_.example != "donut" && params_.example != "spaceships" && params_.example != "butterfly") {
    throw std::invalid_argument("TwoDExampleTarget example must be one of: donut, spaceships, butterfly");
  }
}

double TwoDExampleTarget::g_value(double x, double y) const {
  if (params_.example == "donut") {
    return std::sqrt(x * x + y * y);
  }
  if (params_.example == "spaceships") {
    const double z = x * y;
    return std::sin(z) + std::cos(z);
  }
  return std::sin(y) + std::cos(x);
}

std::pair<double, double> TwoDExampleTarget::g_gradient(double x, double y) const {
  if (params_.example == "donut") {
    const double r = std::sqrt(x * x + y * y);
    if (r < kEps) {
      return {0.0, 0.0};
    }
    return {x / r, y / r};
  }
  if (params_.example == "spaceships") {
    const double z = x * y;
    const double c = std::cos(z) - std::sin(z);
    return {c * y, c * x};
  }
  return {-std::sin(x), std::cos(y)};
}

double TwoDExampleTarget::log_ratio(double x, double y) const {
  const double g = g_value(x, y);
  const double diff = g - params_.ystar;
  const double denom = params_.sigma_eps * params_.sigma_eps;
  return -0.5 * (diff * diff) / std::max(denom, kEps);
}

std::vector<double> TwoDExampleTarget::score(const std::vector<double>& points, std::size_t n) const {
  if (points.size() != n * 2) {
    throw std::invalid_argument("points size must be n * 2");
  }

  std::vector<double> out(n * 2, 0.0);
  const double prior_var = params_.prior_sigma * params_.prior_sigma;
  const double inv_prior_var = 1.0 / std::max(prior_var, kEps);
  const double inv_eps_var = 1.0 / std::max(params_.sigma_eps * params_.sigma_eps, kEps);

  for (std::size_t i = 0; i < n; ++i) {
    const double x = points[i * 2];
    const double y = points[i * 2 + 1];

    const double g = g_value(x, y);
    const auto [gx, gy] = g_gradient(x, y);
    const double scale = -(g - params_.ystar) * inv_eps_var;

    out[i * 2] = -x * inv_prior_var + scale * gx;
    out[i * 2 + 1] = -y * inv_prior_var + scale * gy;
  }

  return out;
}

std::vector<double> TwoDExampleTarget::log_density(
    const std::vector<double>& points,
    std::size_t n) const {
  if (points.size() != n * 2) {
    throw std::invalid_argument("points size must be n * 2");
  }

  std::vector<double> out(n, 0.0);
  const double prior_var = params_.prior_sigma * params_.prior_sigma;
  const double norm_const = -std::log(2.0 * kPi * prior_var);

  for (std::size_t i = 0; i < n; ++i) {
    const double x = points[i * 2];
    const double y = points[i * 2 + 1];
    const double sq = (x * x + y * y) / std::max(prior_var, kEps);
    out[i] = norm_const - 0.5 * sq + log_ratio(x, y);
  }

  return out;
}

std::vector<double> TwoDExampleTarget::log_ratio_to_standard_normal(
    const std::vector<double>& points,
    std::size_t n) const {
  if (points.size() != n * 2) {
    throw std::invalid_argument("points size must be n * 2");
  }

  std::vector<double> out(n, 0.0);
  const double prior_var = params_.prior_sigma * params_.prior_sigma;
  const double log_const = -std::log(std::max(prior_var, kEps));
  const double quad_scale = -0.5 * ((1.0 / std::max(prior_var, kEps)) - 1.0);

  for (std::size_t i = 0; i < n; ++i) {
    const double x = points[i * 2];
    const double y = points[i * 2 + 1];
    const double sq = x * x + y * y;
    out[i] = log_const + quad_scale * sq + log_ratio(x, y);
  }

  return out;
}

std::vector<double> TwoDExampleTarget::sample(std::size_t n, std::uint64_t seed) const {
  std::vector<double> out(n * 2, 0.0);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal(0.0, params_.prior_sigma);
  std::uniform_real_distribution<double> uniform01(0.0, 1.0);

  std::size_t accepted = 0;
  while (accepted < n) {
    const double x = normal(rng);
    const double y = normal(rng);
    const double accept_prob = std::exp(log_ratio(x, y));
    if (uniform01(rng) <= std::max(0.0, std::min(1.0, accept_prob))) {
      out[accepted * 2] = x;
      out[accepted * 2 + 1] = y;
      ++accepted;
    }
  }

  return out;
}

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

std::vector<double> GaussianMixtureTarget::log_density(
    const std::vector<double>& points,
    std::size_t n) const {
  if (points.size() != n * params_.d) {
    throw std::invalid_argument("points size must be n * d");
  }

  std::vector<double> out(n, 0.0);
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
    for (double v : log_terms) {
      denom += std::exp(v - row_max);
    }
    out[i] = row_max + std::log(std::max(denom, kEps));
  }

  return out;
}

std::vector<double> GaussianMixtureTarget::log_ratio_to_standard_normal(
    const std::vector<double>& points,
    std::size_t n) const {
  const std::vector<double> target_log = log_density(points, n);
  std::vector<double> out(n, 0.0);

  const double norm_const = -0.5 * static_cast<double>(params_.d) * std::log(2.0 * kPi);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t row_off = i * params_.d;
    double sq = 0.0;
    for (std::size_t dim = 0; dim < params_.d; ++dim) {
      const double x = points[row_off + dim];
      sq += x * x;
    }
    const double ref_log = norm_const - 0.5 * sq;
    out[i] = target_log[i] - ref_log;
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
