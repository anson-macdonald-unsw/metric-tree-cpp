#pragma once

#include <cstddef>
#include <vector>

namespace mtree {

struct SnapshotPlan {
  std::vector<std::size_t> steps;
};

SnapshotPlan make_snapshot_plan(std::size_t total_steps, std::size_t snapshot_count);

bool step_in_plan(const SnapshotPlan& plan, std::size_t step);

}  // namespace mtree
