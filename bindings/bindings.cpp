#include <memory>
#include <stdexcept>
#include <string>

#include <pybind11/pybind11.h>

#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace py = pybind11;

namespace {

std::unique_ptr<mtree::BinaryMetricTree> make_tree(
    const std::string& tree_name,
    std::size_t n,
    std::size_t d,
    std::uint64_t seed) {
  auto points = mtree::PointSet::random_uniform(n, d, seed);
  if (tree_name == "kdtree") {
    return std::make_unique<mtree::KDTree>(std::move(points));
  }
  if (tree_name == "vptree") {
    return std::make_unique<mtree::VPTree>(std::move(points));
  }
  throw std::invalid_argument("tree must be 'kdtree' or 'vptree'");
}

py::dict build_and_interact(
    const std::string& tree,
    std::size_t n,
    std::size_t d,
    double theta,
    bool approximate,
    std::uint64_t seed) {
  auto t = make_tree(tree, n, d, seed);
  t->build();
  auto sparse = mtree::compute_hierarchical_interactions(*t, theta, approximate, true);

  py::dict out;
  out["num_nodes"] = t->num_nodes();
  out["nnz"] = sparse.node_counts.indices.size();
  out["median_sq"] = sparse.median_sq;
  return out;
}

}  // namespace

PYBIND11_MODULE(mtree_cpp, m) {
  m.doc() = "Metric-tree C++ prototype bindings";

  m.def(
      "build_and_interact",
      &build_and_interact,
      py::arg("tree") = "vptree",
      py::arg("n") = 1000,
      py::arg("d") = 8,
      py::arg("theta") = 1.0,
      py::arg("approximate") = true,
      py::arg("seed") = 42);
}
