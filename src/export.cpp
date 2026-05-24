#include "mtree/export.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace mtree {

void write_nodes_csv(const BinaryMetricTree& tree, const std::filesystem::path& file_path) {
  std::ofstream out(file_path);
  if (!out) {
    throw std::runtime_error("failed to open file for write: " + file_path.string());
  }

  out << "node_id,parent,left,right,depth,is_left,node_size,num_particles\n";
  for (const auto& node : tree.nodes()) {
    out << node.id << ',' << node.parent << ',' << node.left << ',' << node.right << ',' << node.depth << ','
        << (node.is_left ? 1 : 0) << ',' << std::setprecision(17) << node.node_size << ',' << node.indices.size()
        << '\n';
  }
}

void write_csr_csv(const CsrMatrix& mat, const std::filesystem::path& file_path) {
  std::ofstream out(file_path);
  if (!out) {
    throw std::runtime_error("failed to open file for write: " + file_path.string());
  }

  out << "row,col,value\n";
  for (std::size_t row = 0; row < mat.rows; ++row) {
    const std::int64_t start = mat.indptr[row];
    const std::int64_t end = mat.indptr[row + 1];
    for (std::int64_t idx = start; idx < end; ++idx) {
      out << row << ',' << mat.indices[static_cast<std::size_t>(idx)] << ',' << std::setprecision(17)
          << mat.data[static_cast<std::size_t>(idx)] << '\n';
    }
  }
}

void write_metadata_json(
    const std::map<std::string, std::string>& values,
    const std::filesystem::path& file_path) {
  std::ofstream out(file_path);
  if (!out) {
    throw std::runtime_error("failed to open file for write: " + file_path.string());
  }

  out << "{\n";
  std::size_t i = 0;
  for (const auto& kv : values) {
    out << "  \"" << kv.first << "\": \"" << kv.second << "\"";
    if (i + 1 < values.size()) {
      out << ',';
    }
    out << "\n";
    ++i;
  }
  out << "}\n";
}

}  // namespace mtree
