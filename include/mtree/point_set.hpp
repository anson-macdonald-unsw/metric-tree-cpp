#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mtree {

using Index = std::int32_t;

class PointSet {
 public:
  PointSet() = default;
  PointSet(std::size_t n, std::size_t d);

  static PointSet random_uniform(std::size_t n, std::size_t d, std::uint64_t seed);

  std::size_t n() const { return n_; }
  std::size_t d() const { return d_; }

  double& operator()(std::size_t i, std::size_t j) { return values_.at(i * d_ + j); }
  double operator()(std::size_t i, std::size_t j) const { return values_.at(i * d_ + j); }

  const std::vector<double>& values() const { return values_; }

 private:
  std::size_t n_ = 0;
  std::size_t d_ = 0;
  std::vector<double> values_;
};

std::vector<double> compute_center_of_mass(const PointSet& points, const std::vector<Index>& indices);
double squared_distance_row_vec(const PointSet& points, Index row, const std::vector<double>& vec);

double euclidean_distance_rows(const PointSet& points, Index a, Index b);

std::string now_iso8601_utc();

}  // namespace mtree
