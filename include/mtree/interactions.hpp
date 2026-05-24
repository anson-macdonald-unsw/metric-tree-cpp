#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mtree/tree.hpp"

namespace mtree {

struct CsrMatrix {
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::vector<std::int64_t> indptr;
  std::vector<Index> indices;
  std::vector<double> data;

  bool validate() const;
};

struct SparseInteractions {
  CsrMatrix node_counts;
  CsrMatrix squared_distances;
  double median_sq = -1.0;
};

SparseInteractions compute_hierarchical_interactions(
    const BinaryMetricTree& tree,
    double theta,
    bool approximate,
    bool compute_median = true);

double weighted_median_from_sparse(const std::vector<double>& distances, const std::vector<double>& weights);

}  // namespace mtree
