#include "mtree/particle_system.hpp"

#include <algorithm>

namespace mtree {

SnapshotPlan make_snapshot_plan(std::size_t total_steps, std::size_t snapshot_count) {
  SnapshotPlan plan;
  if (snapshot_count == 0) {
    return plan;
  }
  if (snapshot_count == 1) {
    plan.steps.push_back(total_steps);
    return plan;
  }

  plan.steps.reserve(snapshot_count);
  for (std::size_t i = 0; i < snapshot_count; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(snapshot_count - 1);
    const std::size_t step = static_cast<std::size_t>(t * static_cast<double>(total_steps));
    plan.steps.push_back(step);
  }
  std::sort(plan.steps.begin(), plan.steps.end());
  plan.steps.erase(std::unique(plan.steps.begin(), plan.steps.end()), plan.steps.end());
  return plan;
}

bool step_in_plan(const SnapshotPlan& plan, std::size_t step) {
  return std::binary_search(plan.steps.begin(), plan.steps.end(), step);
}

}  // namespace mtree
