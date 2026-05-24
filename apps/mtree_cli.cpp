#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "mtree/export.hpp"
#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace {

std::map<std::string, std::string> parse_args(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string token(argv[i]);
    if (token.rfind("--", 0) == 0) {
      const std::string key = token.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        args[key] = argv[++i];
      } else {
        args[key] = "1";
      }
    }
  }
  return args;
}

template <typename T>
T get_or(const std::map<std::string, std::string>& args, const std::string& key, const T& default_value);

template <>
int get_or(const std::map<std::string, std::string>& args, const std::string& key, const int& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : std::stoi(it->second);
}

template <>
double get_or(const std::map<std::string, std::string>& args, const std::string& key, const double& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : std::stod(it->second);
}

template <>
std::string get_or(
    const std::map<std::string, std::string>& args,
    const std::string& key,
    const std::string& default_value) {
  const auto it = args.find(key);
  return it == args.end() ? default_value : it->second;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto args = parse_args(argc, argv);
    const int n = get_or<int>(args, "n", 1000);
    const int d = get_or<int>(args, "d", 8);
    const std::uint64_t seed = static_cast<std::uint64_t>(get_or<int>(args, "seed", 42));
    const double theta = get_or<double>(args, "theta", 1.0);
    const bool approximate = get_or<int>(args, "approximate", 1) != 0;
    const std::string tree_name = get_or<std::string>(args, "tree", "vptree");
    const std::filesystem::path out_dir = get_or<std::string>(args, "out", "out/manual");

    std::filesystem::create_directories(out_dir);

    mtree::PointSet points = mtree::PointSet::random_uniform(static_cast<std::size_t>(n), static_cast<std::size_t>(d), seed);

    std::unique_ptr<mtree::BinaryMetricTree> tree;
    if (tree_name == "kdtree") {
      tree = std::make_unique<mtree::KDTree>(std::move(points));
    } else if (tree_name == "vptree") {
      tree = std::make_unique<mtree::VPTree>(std::move(points));
    } else {
      throw std::invalid_argument("--tree must be one of: kdtree, vptree");
    }

    const auto t0 = std::chrono::steady_clock::now();
    tree->build();
    const auto t1 = std::chrono::steady_clock::now();
    const auto sparse = mtree::compute_hierarchical_interactions(*tree, theta, approximate, true);
    const auto t2 = std::chrono::steady_clock::now();

    if (!sparse.node_counts.validate() || !sparse.squared_distances.validate()) {
      throw std::runtime_error("generated CSR matrices failed validation");
    }

    mtree::write_nodes_csv(*tree, out_dir / "nodes.csv");
    mtree::write_csr_csv(sparse.node_counts, out_dir / "node_counts.csv");
    mtree::write_csr_csv(sparse.squared_distances, out_dir / "squared_distances.csv");

    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double interactions_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    mtree::write_metadata_json(
        {
            {"timestamp_utc", mtree::now_iso8601_utc()},
            {"tree", tree_name},
            {"n", std::to_string(n)},
            {"d", std::to_string(d)},
            {"theta", std::to_string(theta)},
            {"approximate", approximate ? "1" : "0"},
            {"seed", std::to_string(seed)},
            {"num_nodes", std::to_string(tree->num_nodes())},
            {"nnz", std::to_string(sparse.node_counts.indices.size())},
            {"median_sq", std::to_string(sparse.median_sq)},
            {"build_ms", std::to_string(build_ms)},
            {"interactions_ms", std::to_string(interactions_ms)},
        },
        out_dir / "run_metadata.json");

    std::cout << "tree=" << tree_name << " n=" << n << " d=" << d << " theta=" << theta
              << " approximate=" << (approximate ? "1" : "0") << '\n';
    std::cout << "num_nodes=" << tree->num_nodes() << " nnz=" << sparse.node_counts.indices.size() << '\n';
    std::cout << "build_ms=" << build_ms << " interactions_ms=" << interactions_ms << '\n';
    std::cout << "wrote outputs to " << out_dir << '\n';

    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << '\n';
    return 1;
  }
}
