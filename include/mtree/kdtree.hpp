#pragma once

#include "mtree/tree.hpp"

namespace mtree {

class KDTree final : public BinaryMetricTree {
 public:
  explicit KDTree(PointSet points) : BinaryMetricTree(std::move(points)) {}
  void build() override;

 private:
  Index build_recursive(std::vector<Index> indices, std::int32_t depth, Index parent, bool is_left);
};

}  // namespace mtree
