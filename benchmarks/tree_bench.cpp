#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "mtree/interactions.hpp"
#include "mtree/kdtree.hpp"
#include "mtree/point_set.hpp"
#include "mtree/vptree.hpp"

namespace {

struct ResultRow {
  std::string tree;
  int n;
  int d;
  double theta;
  int approximate;
  int repeats;
  double mean_build_ms;
  double mean_interactions_ms;
  double mean_total_ms;
  double mean_nnz;
};

std::vector<int> parse_int_list(const std::string& csv) {
  std::vector<int> out;
  std::size_t start = 0;
  while (start < csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::size_t end = (comma == std::string::npos) ? csv.size() : comma;
    out.push_back(std::stoi(csv.substr(start, end - start)));
    start = end + 1;
  }
  return out;
}

std::vector<double> parse_double_list(const std::string& csv) {
  std::vector<double> out;
  std::size_t start = 0;
  while (start < csv.size()) {
    const std::size_t comma = csv.find(',', start);
    const std::size_t end = (comma == std::string::npos) ? csv.size() : comma;
    out.push_back(std::stod(csv.substr(start, end - start)));
    start = end + 1;
  }
  return out;
}

std::string arg_or(int argc, char** argv, const std::string& key, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == key) {
      return argv[i + 1];
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto n_values = parse_int_list(arg_or(argc, argv, "--n-values", "100,300,1000"));
    const auto theta_values = parse_double_list(arg_or(argc, argv, "--theta-values", "0.8,1.0,1.3"));
    const int d = std::stoi(arg_or(argc, argv, "--d", "8"));
    const int repeats = std::stoi(arg_or(argc, argv, "--repeats", "5"));
    const bool approximate = std::stoi(arg_or(argc, argv, "--approximate", "1")) != 0;
    const std::filesystem::path out_dir = arg_or(argc, argv, "--out", "out/benchmarks");

    std::filesystem::create_directories(out_dir);
    std::vector<ResultRow> rows;

    for (const std::string& tree_name : {std::string("vptree"), std::string("kdtree")}) {
      for (const int n : n_values) {
        for (const double theta : theta_values) {
          std::vector<double> build_ms;
          std::vector<double> interactions_ms;
          std::vector<double> nnz;
          build_ms.reserve(static_cast<std::size_t>(repeats));
          interactions_ms.reserve(static_cast<std::size_t>(repeats));
          nnz.reserve(static_cast<std::size_t>(repeats));

          for (int rep = 0; rep < repeats; ++rep) {
            mtree::PointSet points = mtree::PointSet::random_uniform(
                static_cast<std::size_t>(n),
                static_cast<std::size_t>(d),
                static_cast<std::uint64_t>(42 + rep));

            std::unique_ptr<mtree::BinaryMetricTree> tree;
            if (tree_name == "kdtree") {
              tree = std::make_unique<mtree::KDTree>(std::move(points));
            } else {
              tree = std::make_unique<mtree::VPTree>(std::move(points));
            }

            const auto t0 = std::chrono::steady_clock::now();
            tree->build();
            const auto t1 = std::chrono::steady_clock::now();
            const auto sparse = mtree::compute_hierarchical_interactions(*tree, theta, approximate, true);
            const auto t2 = std::chrono::steady_clock::now();

            build_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            interactions_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            nnz.push_back(static_cast<double>(sparse.node_counts.indices.size()));
          }

          const auto avg = [](const std::vector<double>& x) {
            return std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
          };

          ResultRow row;
          row.tree = tree_name;
          row.n = n;
          row.d = d;
          row.theta = theta;
          row.approximate = approximate ? 1 : 0;
          row.repeats = repeats;
          row.mean_build_ms = avg(build_ms);
          row.mean_interactions_ms = avg(interactions_ms);
          row.mean_total_ms = row.mean_build_ms + row.mean_interactions_ms;
          row.mean_nnz = avg(nnz);
          rows.push_back(row);

          std::cout << "bench tree=" << tree_name << " n=" << n << " theta=" << theta
                    << " total_ms=" << row.mean_total_ms << '\n';
        }
      }
    }

    std::ofstream out(out_dir / "benchmark_results.csv");
    out << "tree,n,d,theta,approximate,repeats,mean_build_ms,mean_interactions_ms,mean_total_ms,mean_nnz\n";
    for (const auto& row : rows) {
      out << row.tree << ',' << row.n << ',' << row.d << ',' << row.theta << ',' << row.approximate << ','
          << row.repeats << ',' << row.mean_build_ms << ',' << row.mean_interactions_ms << ','
          << row.mean_total_ms << ',' << row.mean_nnz << '\n';
    }

    std::cout << "wrote benchmark CSV to " << (out_dir / "benchmark_results.csv") << '\n';
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << '\n';
    return 1;
  }
}
