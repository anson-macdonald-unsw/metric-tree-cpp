#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "mtree/kfr.hpp"
#include "mtree/svgd.hpp"
#include "mtree/targets.hpp"

namespace mtree {

void write_svgd_metrics_csv(
    const std::filesystem::path& path,
    const std::vector<SvgdStepMetrics>& metrics);

void write_svgd_particles_csv(
    const std::filesystem::path& path,
    const std::vector<double>& particles,
    std::size_t n,
    std::size_t d,
    const std::string& phase,
    std::size_t step);

void write_svgd_snapshots_csv(
    const std::filesystem::path& path,
    const std::vector<double>& snapshots,
    const std::vector<std::size_t>& snapshot_steps,
    const std::vector<double>& snapshot_times_sec,
    std::size_t n,
    std::size_t d);

void write_svgd_run_metadata(
    const std::filesystem::path& path,
    const SvgdRunConfig& config,
    const std::string& target_json,
    const std::vector<std::size_t>& projection_dims,
    const std::vector<std::size_t>& snapshot_steps);

void write_kfr_metrics_csv(
    const std::filesystem::path& path,
    const std::vector<KfrStepMetrics>& metrics);

void write_kfr_run_metadata(
    const std::filesystem::path& path,
    const KfrRunConfig& config,
    const std::string& target_json,
    const std::vector<std::size_t>& projection_dims,
    const std::vector<std::size_t>& snapshot_steps);

}  // namespace mtree
