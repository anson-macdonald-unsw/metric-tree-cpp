#include "mtree/kdtree.hpp"
#include "mtree/vptree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace mtree {

void KDTree::build() {
  nodes_.clear();
  nodes_.reserve(2 * points_.n() - 1);
  std::vector<Index> indices(points_.n());
  std::iota(indices.begin(), indices.end(), static_cast<Index>(0));
  build_recursive(std::move(indices), 0, -1, false);
}

Index KDTree::build_recursive(std::vector<Index> indices, std::int32_t depth, Index parent, bool is_left) {
  const Index node_id = static_cast<Index>(nodes_.size());
  nodes_.push_back(TreeNode{});
  TreeNode& node = nodes_[static_cast<std::size_t>(node_id)];

  node.id = node_id;
  node.parent = parent;
  node.is_left = is_left;
  node.depth = depth;
  node.indices = indices;
  node.center_of_mass = compute_center_of_mass(points_, node.indices);

  std::vector<double> min_v(points_.d(), std::numeric_limits<double>::infinity());
  std::vector<double> max_v(points_.d(), -std::numeric_limits<double>::infinity());
  for (const Index idx : node.indices) {
    for (std::size_t j = 0; j < points_.d(); ++j) {
      min_v[j] = std::min(min_v[j], points_(static_cast<std::size_t>(idx), j));
      max_v[j] = std::max(max_v[j], points_(static_cast<std::size_t>(idx), j));
    }
  }

  double diag_sq = 0.0;
  for (std::size_t j = 0; j < points_.d(); ++j) {
    const double diff = max_v[j] - min_v[j];
    diag_sq += diff * diff;
  }
  node.node_size = 0.5 * std::sqrt(diag_sq);

  if (node.indices.size() == 1) {
    return node_id;
  }

  const std::size_t axis = static_cast<std::size_t>(depth) % points_.d();
  std::sort(indices.begin(), indices.end(), [&](const Index a, const Index b) {
    return points_(static_cast<std::size_t>(a), axis) < points_(static_cast<std::size_t>(b), axis);
  });

  const std::size_t median_idx = indices.size() / 2;
  std::vector<Index> left_indices(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(median_idx));
  std::vector<Index> right_indices(indices.begin() + static_cast<std::ptrdiff_t>(median_idx), indices.end());

  if (left_indices.empty() || right_indices.empty()) {
    const std::size_t half = indices.size() / 2;
    left_indices.assign(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(half));
    right_indices.assign(indices.begin() + static_cast<std::ptrdiff_t>(half), indices.end());
  }

  const Index left_child = build_recursive(std::move(left_indices), depth + 1, node_id, true);
  const Index right_child = build_recursive(std::move(right_indices), depth + 1, node_id, false);
  nodes_[static_cast<std::size_t>(node_id)].left = left_child;
  nodes_[static_cast<std::size_t>(node_id)].right = right_child;

  return node_id;
}

void VPTree::build() {
  nodes_.clear();
  nodes_.reserve(2 * points_.n() - 1);
  std::vector<Index> indices(points_.n());
  std::iota(indices.begin(), indices.end(), static_cast<Index>(0));
  build_recursive(std::move(indices), 0, -1, false);
}

Index VPTree::build_recursive(std::vector<Index> indices, std::int32_t depth, Index parent, bool is_left) {
  const Index node_id = static_cast<Index>(nodes_.size());
  nodes_.push_back(TreeNode{});
  TreeNode& node = nodes_[static_cast<std::size_t>(node_id)];

  node.id = node_id;
  node.parent = parent;
  node.is_left = is_left;
  node.depth = depth;
  node.indices = indices;
  node.center_of_mass = compute_center_of_mass(points_, node.indices);

  if (node.indices.size() == 1) {
    node.node_size = 0.0;
    return node_id;
  }

  Index vantage_idx = indices.front();
  double max_dist = -1.0;
  for (const Index idx : indices) {
    const double dist_sq = squared_distance_row_vec(points_, idx, node.center_of_mass);
    if (dist_sq > max_dist) {
      max_dist = dist_sq;
      vantage_idx = idx;
    }
  }

  node.vantage_point.resize(points_.d());
  for (std::size_t j = 0; j < points_.d(); ++j) {
    node.vantage_point[j] = points_(static_cast<std::size_t>(vantage_idx), j);
  }

  std::vector<std::pair<double, Index>> dist_with_index;
  dist_with_index.reserve(indices.size());
  std::vector<double> distances;
  distances.reserve(indices.size());
  for (const Index idx : indices) {
    const double dist = euclidean_distance_rows(points_, idx, vantage_idx);
    dist_with_index.emplace_back(dist, idx);
    distances.push_back(dist);
  }

  std::vector<double> sorted_dist = distances;
  std::sort(sorted_dist.begin(), sorted_dist.end());
  const std::size_t m = sorted_dist.size();
  const double median = (m % 2 == 0) ? 0.5 * (sorted_dist[m / 2 - 1] + sorted_dist[m / 2]) : sorted_dist[m / 2];
  node.node_size = median;

  std::vector<Index> left_indices;
  std::vector<Index> right_indices;
  left_indices.reserve(indices.size() / 2 + 1);
  right_indices.reserve(indices.size() / 2 + 1);

  for (const auto& item : dist_with_index) {
    if (item.first <= median) {
      left_indices.push_back(item.second);
    } else {
      right_indices.push_back(item.second);
    }
  }

  if (left_indices.empty() || right_indices.empty()) {
    std::sort(dist_with_index.begin(), dist_with_index.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    left_indices.clear();
    right_indices.clear();
    const std::size_t half = dist_with_index.size() / 2;
    for (std::size_t i = 0; i < dist_with_index.size(); ++i) {
      if (i < half) {
        left_indices.push_back(dist_with_index[i].second);
      } else {
        right_indices.push_back(dist_with_index[i].second);
      }
    }
  }

  const Index left_child = build_recursive(std::move(left_indices), depth + 1, node_id, true);
  const Index right_child = build_recursive(std::move(right_indices), depth + 1, node_id, false);
  nodes_[static_cast<std::size_t>(node_id)].left = left_child;
  nodes_[static_cast<std::size_t>(node_id)].right = right_child;

  return node_id;
}

}  // namespace mtree
