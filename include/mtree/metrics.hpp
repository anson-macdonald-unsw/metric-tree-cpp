#pragma once

#include <cstddef>
#include <vector>

namespace mtree {

double rbf_bandwidth_from_median_sq(double median_sq, std::size_t n_particles);

double approx_w1_1d(std::vector<double> a, std::vector<double> b);

// particles is flattened [n * d], reference is flattened [n_ref * d]
double avg_w1_per_dim(
    const std::vector<double>& particles,
    std::size_t n,
    std::size_t d,
    const std::vector<double>& reference,
    std::size_t n_ref);

}  // namespace mtree
