#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mtree {

struct GaussianMixtureParams {
  std::size_t d = 0;
  std::size_t mode_count = 0;
  std::vector<double> weights;
  std::vector<double> means;      // flattened [mode_count * d]
  std::vector<double> variances;  // flattened [mode_count * d], diagonal covariance
};

class GaussianMixtureTarget {
 public:
  explicit GaussianMixtureTarget(GaussianMixtureParams params);

  const GaussianMixtureParams& params() const { return params_; }

  // points is flattened [n * d], output is flattened [n * d]
  std::vector<double> score(const std::vector<double>& points, std::size_t n) const;

  // Returns flattened [n * d] samples.
  std::vector<double> sample(std::size_t n, std::uint64_t seed) const;

 private:
  GaussianMixtureParams params_;
  std::vector<double> normalized_weights_;
};

}  // namespace mtree
