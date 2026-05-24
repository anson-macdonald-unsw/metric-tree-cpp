#include "mtree/point_set.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace mtree {

PointSet::PointSet(std::size_t n, std::size_t d) : n_(n), d_(d), values_(n * d, 0.0) {
  if (n == 0 || d == 0) {
    throw std::invalid_argument("PointSet requires n > 0 and d > 0");
  }
}

PointSet PointSet::random_uniform(std::size_t n, std::size_t d, std::uint64_t seed) {
  PointSet points(n, d);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      points(i, j) = unif(rng);
    }
  }
  return points;
}

std::vector<double> compute_center_of_mass(const PointSet& points, const std::vector<Index>& indices) {
  std::vector<double> center(points.d(), 0.0);
  for (const Index idx : indices) {
    for (std::size_t j = 0; j < points.d(); ++j) {
      center[j] += points(static_cast<std::size_t>(idx), j);
    }
  }
  const double inv = 1.0 / static_cast<double>(indices.size());
  for (double& v : center) {
    v *= inv;
  }
  return center;
}

double squared_distance_row_vec(const PointSet& points, Index row, const std::vector<double>& vec) {
  double acc = 0.0;
  for (std::size_t j = 0; j < points.d(); ++j) {
    const double diff = points(static_cast<std::size_t>(row), j) - vec[j];
    acc += diff * diff;
  }
  return acc;
}

double euclidean_distance_rows(const PointSet& points, Index a, Index b) {
  double acc = 0.0;
  for (std::size_t j = 0; j < points.d(); ++j) {
    const double diff = points(static_cast<std::size_t>(a), j) - points(static_cast<std::size_t>(b), j);
    acc += diff * diff;
  }
  return std::sqrt(acc);
}

std::string now_iso8601_utc() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

}  // namespace mtree
