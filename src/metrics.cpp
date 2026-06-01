#include "mtree/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mtree {

namespace {

constexpr double kBandwidthEps = 1e-6;

double quantile_interp(const std::vector<double>& sorted_values, double q) {
  if (sorted_values.empty()) {
    return 0.0;
  }
  if (sorted_values.size() == 1) {
    return sorted_values.front();
  }

  const double pos = q * static_cast<double>(sorted_values.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
  if (lo == hi) {
    return sorted_values[lo];
  }
  const double t = pos - static_cast<double>(lo);
  return (1.0 - t) * sorted_values[lo] + t * sorted_values[hi];
}

}  // namespace

double rbf_bandwidth_from_median_sq(double median_sq, std::size_t n_particles) {
  if (n_particles == 0) {
    return kBandwidthEps;
  }
  const double safe_med = std::max(median_sq, kBandwidthEps);
  const double denom = std::max(std::log(static_cast<double>(n_particles) + 1.0), 1.0);
  const double h = std::sqrt(0.5 * safe_med / denom);
  return std::max(h, kBandwidthEps);
}

double approx_w1_1d(std::vector<double> a, std::vector<double> b) {
  if (a.empty() || b.empty()) {
    return 0.0;
  }

  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());

  const std::size_t m = std::max(a.size(), b.size());
  double acc = 0.0;
  for (std::size_t i = 0; i < m; ++i) {
    const double q = (static_cast<double>(i) + 0.5) / static_cast<double>(m);
    const double qa = quantile_interp(a, q);
    const double qb = quantile_interp(b, q);
    acc += std::abs(qa - qb);
  }
  return acc / static_cast<double>(m);
}

double avg_w1_per_dim(
    const std::vector<double>& particles,
    std::size_t n,
    std::size_t d,
    const std::vector<double>& reference,
    std::size_t n_ref) {
  if (d == 0) {
    return 0.0;
  }
  if (particles.size() != n * d) {
    throw std::invalid_argument("particles size must be n * d");
  }
  if (reference.size() != n_ref * d) {
    throw std::invalid_argument("reference size must be n_ref * d");
  }

  double acc = 0.0;
  for (std::size_t dim = 0; dim < d; ++dim) {
    std::vector<double> p_dim(n, 0.0);
    std::vector<double> r_dim(n_ref, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      p_dim[i] = particles[i * d + dim];
    }
    for (std::size_t i = 0; i < n_ref; ++i) {
      r_dim[i] = reference[i * d + dim];
    }
    acc += approx_w1_1d(std::move(p_dim), std::move(r_dim));
  }

  return acc / static_cast<double>(d);
}

}  // namespace mtree
