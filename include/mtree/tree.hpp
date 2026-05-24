#pragma once

#include <cstddef>
#include <vector>

#include "mtree/point_set.hpp"

namespace mtree {

struct TreeNode {
  Index id = -1;
  Index parent = -1;
  Index left = -1;
  Index right = -1;
  bool is_left = false;
  std::int32_t depth = 0;

  std::vector<Index> indices;
  std::vector<double> center_of_mass;

  // Generic node size used by hierarchical interactions.
  // KDTree: half diagonal of bbox.
  // VPTree: median radius around vantage point.
  double node_size = 0.0;

  // Optional for VPTree.
  std::vector<double> vantage_point;
};

class BinaryMetricTree {
 public:
  explicit BinaryMetricTree(PointSet points) : points_(std::move(points)) {}
  virtual ~BinaryMetricTree() = default;

  virtual void build() = 0;

  const PointSet& points() const { return points_; }
  const std::vector<TreeNode>& nodes() const { return nodes_; }

  std::size_t num_points() const { return points_.n(); }
  std::size_t num_nodes() const { return nodes_.size(); }

 protected:
  PointSet points_;
  std::vector<TreeNode> nodes_;
};

}  // namespace mtree
