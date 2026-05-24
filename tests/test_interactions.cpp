#include <iostream>
#include <stdexcept>

#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/point_set.hpp"

namespace {

void assert_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

}  // namespace

int main() {
  try {
    constexpr std::size_t n = 128;
    constexpr std::size_t d = 4;

    auto points = mtree::PointSet::random_uniform(n, d, 321);
    mtree::KDTree tree(std::move(points));
    tree.build();

    const auto sparse = mtree::compute_hierarchical_interactions(tree, 1.0, true, true);

    assert_true(sparse.node_counts.validate(), "node_counts CSR failed validation");
    assert_true(sparse.squared_distances.validate(), "squared_distances CSR failed validation");
    assert_true(sparse.node_counts.rows == n, "node_counts rows mismatch");
    assert_true(sparse.node_counts.cols == tree.num_nodes(), "node_counts cols mismatch");
    assert_true(!sparse.node_counts.indices.empty(), "expected non-empty interactions");
    assert_true(sparse.median_sq >= 0.0, "median_sq must be non-negative");

    std::cout << "test_interactions: PASS\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "test_interactions: FAIL: " << ex.what() << '\n';
    return 1;
  }
}
