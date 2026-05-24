#pragma once

#include <filesystem>
#include <map>
#include <string>

#include "mtree/interactions.hpp"
#include "mtree/tree.hpp"

namespace mtree {

void write_nodes_csv(const BinaryMetricTree& tree, const std::filesystem::path& file_path);
void write_csr_csv(const CsrMatrix& mat, const std::filesystem::path& file_path);
void write_metadata_json(
    const std::map<std::string, std::string>& values,
    const std::filesystem::path& file_path);

}  // namespace mtree
