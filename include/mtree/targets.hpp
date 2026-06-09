#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

namespace mtree {

class TargetDistribution {
 public:
  virtual ~TargetDistribution() = default;

  virtual std::size_t dimension() const = 0;
  virtual std::string name() const = 0;

  // points is flattened [n * d], output is flattened [n * d]
  virtual std::vector<double> score(const std::vector<double>& points, std::size_t n) const = 0;

  // points is flattened [n * d], output is length n.
  virtual std::vector<double> log_density(const std::vector<double>& points, std::size_t n) const = 0;

  // points is flattened [n * d], output is length n with log(pi1 / pi0)
  // where pi0 is standard normal N(0, I_d).
  virtual std::vector<double> log_ratio_to_standard_normal(
      const std::vector<double>& points,
      std::size_t n) const = 0;

  // Returns flattened [n * d] samples.
  virtual std::vector<double> sample(std::size_t n, std::uint64_t seed) const = 0;
};

struct GaussianMixtureParams {
  std::size_t d = 0;
  std::size_t mode_count = 0;
  std::vector<double> weights;
  std::vector<double> means;      // flattened [mode_count * d]
  std::vector<double> variances;  // flattened [mode_count * d], diagonal covariance
};

class GaussianMixtureTarget : public TargetDistribution {
 public:
  explicit GaussianMixtureTarget(GaussianMixtureParams params);

  const GaussianMixtureParams& params() const { return params_; }

  std::size_t dimension() const override { return params_.d; }
  std::string name() const override { return "gaussian_mixture"; }

  // points is flattened [n * d], output is flattened [n * d]
  std::vector<double> score(const std::vector<double>& points, std::size_t n) const override;

  // points is flattened [n * d], output is length n.
  std::vector<double> log_density(const std::vector<double>& points, std::size_t n) const override;

  // points is flattened [n * d], output is length n with log(pi1 / pi0)
  // where pi0 is standard normal N(0, I_d).
  std::vector<double> log_ratio_to_standard_normal(
      const std::vector<double>& points,
      std::size_t n) const override;

  // Returns flattened [n * d] samples.
  std::vector<double> sample(std::size_t n, std::uint64_t seed) const override;

 private:
  GaussianMixtureParams params_;
  std::vector<double> normalized_weights_;
};

struct TwoDExampleTargetParams {
  std::string example = "donut"; // donut | spaceships | butterfly
  double prior_sigma = 1.0;
  double ystar = 2.0;
  double sigma_eps = 0.25;
};

class TwoDExampleTarget : public TargetDistribution {
 public:
  explicit TwoDExampleTarget(TwoDExampleTargetParams params);

  const TwoDExampleTargetParams& params() const { return params_; }

  std::size_t dimension() const override { return 2; }
  std::string name() const override { return params_.example; }

  std::vector<double> score(const std::vector<double>& points, std::size_t n) const override;
  std::vector<double> log_density(const std::vector<double>& points, std::size_t n) const override;
  std::vector<double> log_ratio_to_standard_normal(
      const std::vector<double>& points,
      std::size_t n) const override;
  std::vector<double> sample(std::size_t n, std::uint64_t seed) const override;

 private:
  double g_value(double x, double y) const;
  std::pair<double, double> g_gradient(double x, double y) const;
  double log_ratio(double x, double y) const;

  TwoDExampleTargetParams params_;
};

}  // namespace mtree
