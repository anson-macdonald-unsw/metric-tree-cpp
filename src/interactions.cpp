#include "mtree/interactions.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stack>
#include <stdexcept>
#include <utility>

namespace mtree {

bool CsrMatrix::validate() const {
  if (indptr.size() != rows + 1) {
    return false;
  }
  if (indptr.front() != 0) {
    return false;
  }
  for (std::size_t i = 1; i < indptr.size(); ++i) {
    if (indptr[i] < indptr[i - 1]) {
      return false;
    }
  }
  if (static_cast<std::size_t>(indptr.back()) != indices.size()) {
    return false;
  }
  if (indices.size() != data.size()) {
    return false;
  }
  for (const Index c : indices) {
    if (c < 0 || static_cast<std::size_t>(c) >= cols) {
      return false;
    }
  }
  return true;
}

double weighted_median_from_sparse(const std::vector<double>& distances, const std::vector<double>& weights) {
  if (distances.size() != weights.size()) {
    throw std::invalid_argument("distances and weights must have same length");
  }

  std::vector<std::pair<double, double>> pairs;
  pairs.reserve(distances.size());
  double total_weight = 0.0;

  for (std::size_t i = 0; i < distances.size(); ++i) {
    if (weights[i] <= 0.0) {
      continue;
    }
    pairs.emplace_back(distances[i], weights[i]);
    total_weight += weights[i];
  }

  if (pairs.empty() || total_weight <= 0.0) {
    return -1.0;
  }

  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
    return a.first < b.first;
  });

  const double half_weight = std::floor(total_weight * 0.5);
  double cumulative = 0.0;
  for (const auto& item : pairs) {
    cumulative += item.second;
    if (cumulative >= half_weight) {
      return item.first;
    }
  }

  return pairs.back().first;
}

SparseInteractions compute_hierarchical_interactions(
    const BinaryMetricTree& tree,
    double theta,
    bool approximate,
    bool compute_median) {
  const auto& points = tree.points();
  const auto& nodes = tree.nodes();

  if (nodes.empty()) {
    throw std::invalid_argument("tree has no nodes; call build() first");
  }

  CsrMatrix node_counts;
  CsrMatrix squared_distances;
  node_counts.rows = points.n();
  squared_distances.rows = points.n();
  node_counts.cols = nodes.size();
  squared_distances.cols = nodes.size();
  node_counts.indptr.reserve(points.n() + 1);
  squared_distances.indptr.reserve(points.n() + 1);
  node_counts.indptr.push_back(0);
  squared_distances.indptr.push_back(0);

  const double theta_sq = theta * theta;

  for (Index i = 0; i < static_cast<Index>(points.n()); ++i) {
    std::vector<Index> stack;
    stack.reserve(128);
    stack.push_back(0);

    while (!stack.empty()) {
      const Index node_id = stack.back();
      stack.pop_back();

      const TreeNode& node = nodes[static_cast<std::size_t>(node_id)];
      const double dist_sq = squared_distance_row_vec(points, i, node.center_of_mass);
      const bool is_distant = (node.node_size > 0.0) && (dist_sq > theta_sq * node.node_size * node.node_size);
      const bool is_leaf = node.left < 0 && node.right < 0;

      if (is_leaf || is_distant) {
        if (!is_distant || approximate) {
          node_counts.indices.push_back(node_id);
          squared_distances.indices.push_back(node_id);

          node_counts.data.push_back(static_cast<double>(node.indices.size()));
          squared_distances.data.push_back(dist_sq);
        }
      } else {
        if (node.right >= 0) {
          stack.push_back(node.right);
        }
        if (node.left >= 0) {
          stack.push_back(node.left);
        }
      }
    }

    node_counts.indptr.push_back(static_cast<std::int64_t>(node_counts.indices.size()));
    squared_distances.indptr.push_back(static_cast<std::int64_t>(squared_distances.indices.size()));
  }

  SparseInteractions out;
  out.node_counts = std::move(node_counts);
  out.squared_distances = std::move(squared_distances);
  if (compute_median) {
    out.median_sq = weighted_median_from_sparse(out.squared_distances.data, out.node_counts.data);
  }

  return out;
}

}  // namespace mtree
