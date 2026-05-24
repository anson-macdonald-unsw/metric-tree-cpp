#include <iostream>
#include <stdexcept>

#include "mtree/kdtree.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace {

void assert_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

void check_tree_invariants(mtree::BinaryMetricTree& tree, std::size_t n_expected) {
  tree.build();
  const auto& nodes = tree.nodes();

  assert_true(nodes.size() == (2 * n_expected - 1), "node count must be 2N-1 for full binary tree");

  std::size_t leaf_count = 0;
  for (const auto& node : nodes) {
    const bool is_leaf = node.left < 0 && node.right < 0;
    if (is_leaf) {
      ++leaf_count;
      assert_true(node.indices.size() == 1, "leaf must hold exactly one point");
    } else {
      assert_true(node.left >= 0 && node.right >= 0, "internal node must have both children");
    }

    if (node.parent < 0) {
      assert_true(node.id == 0, "only root can have parent=-1");
    }
  }

  assert_true(leaf_count == n_expected, "leaf count must equal N");
}

}  // namespace

int main() {
  try {
    constexpr std::size_t n = 63;
    constexpr std::size_t d = 5;

    {
      auto points = mtree::PointSet::random_uniform(n, d, 123);
      mtree::KDTree tree(std::move(points));
      check_tree_invariants(tree, n);
    }

    {
      auto points = mtree::PointSet::random_uniform(n, d, 456);
      mtree::VPTree tree(std::move(points));
      check_tree_invariants(tree, n);
    }

    std::cout << "test_tree: PASS\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "test_tree: FAIL: " << ex.what() << '\n';
    return 1;
  }
}
