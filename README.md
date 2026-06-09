# metric-tree-cpp

C++ project for building metric trees (VP-tree, KD-tree), constructing hierarchical sparse interaction matrices, evolving interacting particle systems, and exporting reproducible artifacts for Python notebook analysis and visualisation.

## What is implemented now

Initial implementation milestone includes:

- C++20 core library:
  - `PointSet` contiguous point storage,
  - `KDTree` and `VPTree` builders,
  - full binary-tree structure (`2N-1` nodes for `N` points),
  - hierarchical sparse interactions in CSR format,
  - weighted median estimate from sparse squared distances for SVGD bandwidth heuristic.
- CLI runner:
  - builds tree,
  - computes sparse matrices,
  - writes `nodes.csv`, `node_counts.csv`, `squared_distances.csv`, `run_metadata.json`.
- SVGD runner (`svgd_cli`):
  - runs iterative SVGD in C++ against a configurable Gaussian mixture target,
  - supports either hardcoded means or notebook-provided means,
  - records per-step metrics including W1,
  - writes particle snapshots for animation and 2D projection plotting.
- KFR runner (`kfr_cli`):
  - runs Kernel Fisher-Rao Flow with either exact or metric-tree interactions,
  - supports fixed-step or fixed-duration budgets,
  - supports sparse linear solvers (`dense`, `cg`, `bicgstab`) with configurable tolerance/iterations,
  - writes per-step diagnostics including solver residual/iterations and W1.
- Benchmark runner:
  - sweeps over tree type, `N`, `theta`, repeat count,
  - writes summary CSV.
- Tests:
  - tree invariants,
  - CSR validation.
- Optional pybind11 module (`mtree_cpp`) for notebook-side quick checks.

## Repository layout

```text
metric-tree-cpp/
  CMakeLists.txt
  CMakePresets.json
  include/mtree/
    point_set.hpp
    tree.hpp
    kdtree.hpp
    vptree.hpp
    interactions.hpp
    export.hpp
    targets.hpp
    metrics.hpp
    particle_system.hpp
    svgd.hpp
    kfr.hpp
    io_particle.hpp
  src/
    point_set.cpp
    tree.cpp
    interactions.cpp
    export.cpp
    targets.cpp
    metrics.cpp
    particle_system.cpp
    svgd.cpp
    kfr.cpp
    io_particle.cpp
  apps/
    mtree_cli.cpp
    svgd_cli.cpp
    kfr_cli.cpp
  benchmarks/
    tree_bench.cpp
  notebooks/
    config.py
    runner.py
    analysis.py
    01_single_run_visual_check.ipynb
    02_sweep_and_compare.ipynb
    03_svgd_single_run_visual_check.ipynb
  tests/
    test_tree.cpp
    test_interactions.cpp
  bindings/
    CMakeLists.txt
    bindings.cpp
```

## macOS M1 setup

### 1. Install developer tools

```bash
xcode-select --install
```

### 2. Install dependencies

```bash
brew install cmake llvm libomp pybind11
```

### 2b. (Optional) Create a minimal Conda env for notebooks

```bash
conda env create -f environment.yml
conda activate metric-tree-cpp
```

### 3. Build using presets

Default preset (Unix Makefiles):

```bash
cmake --preset default
cmake --build --preset default
ctest --preset default
```

If your system compiler cannot find C++ standard headers, use the Homebrew LLVM preset:

```bash
cmake --preset macos-llvm
cmake --build --preset macos-llvm
ctest --preset macos-llvm
```

Notes:

- OpenMP is auto-enabled when detected.
- Python bindings are optional; configure continues even if pybind/Python dev headers are unavailable.

## CLI quickstart

```bash
./build/default/mtree_cli \
  --tree vptree \
  --n 1000 \
  --d 8 \
  --theta 1.0 \
  --approximate 1 \
  --seed 42 \
  --out out/manual
```

Parameters:

- `--tree`: `vptree` or `kdtree`
- `--n`: number of points
- `--d`: point dimension
- `--theta`: interaction distance multiplier
- `--approximate`: `1` include distant-node aggregates, `0` drop distant nodes
- `--seed`: RNG seed for deterministic synthetic data
- `--out`: output directory

## Benchmark quickstart

Smoke-scale benchmark (CI-oriented target range):

```bash
./build/default/tree_bench \
  --n-values 100,300,1000 \
  --theta-values 0.8,1.0,1.3 \
  --d 8 \
  --repeats 5 \
  --approximate 1 \
  --out out/benchmarks/smoke
```

Full local benchmark (requested local range):

```bash
./build/default/tree_bench \
  --n-values 1000,2000,5000,10000 \
  --theta-values 0.8,1.0,1.3 \
  --d 8 \
  --repeats 5 \
  --approximate 1 \
  --out out/benchmarks/full
```

Generated file:

- `benchmark_results.csv` with columns:
  - `tree,n,d,theta,approximate,repeats,mean_build_ms,mean_interactions_ms,mean_total_ms,mean_nnz`

## SVGD quickstart

Single-run SVGD with generated hardcoded means:

```bash
./build/default/svgd_cli \
  --tree vptree \
  --n 200 \
  --d 4 \
  --steps 250 \
  --step-size 0.03 \
  --theta 1.0 \
  --approximate 1 \
  --snapshot-count 24 \
  --reference-samples 2500 \
  --mode-count 4 \
  --progress 1 \
  --progress-every 10 \
  --projection-dims 0,1 \
  --out out/manual_svgd
```

You can override the target explicitly from notebook/CLI:

- `--weights`: comma-separated mode weights
- `--means`: comma-separated flattened means of length `mode_count * d`
- `--variances`: comma-separated flattened diagonal variances of length `mode_count * d`
- `--interaction-mode`: `tree` (metric-tree aggregation) or `exact` (dense particle-pair SVGD)
- `--progress`: `1` prints live per-step timing/progress lines, `0` disables
- `--progress-every`: print interval in steps (for example `10`)

Generated files for each run:

- `svgd_metrics.csv` (`step,time_sec,w1,bandwidth,nnz,total_pairs,nnz_ratio,...`)
- `particles_initial.csv`
- `particles_final.csv`
- `particle_snapshots.csv`
- `reference_samples.csv`
- `run_metadata.json`

## KFR quickstart

Single-run KFR with metric-tree approximation and CG solver:

```bash
./build/default/kfr_cli \
  --interaction-mode tree \
  --tree vptree \
  --budget-mode steps \
  --n 400 \
  --d 4 \
  --steps 200 \
  --step-size 0.02 \
  --theta 1.2 \
  --approximate 1 \
  --snapshot-count 24 \
  --reference-samples 2500 \
  --mode-count 4 \
  --solver cg \
  --solver-max-iters 800 \
  --solver-tol 1e-6 \
  --solver-diag-shift 1e-5 \
  --solver-jacobi 1 \
  --projection-dims 0,1 \
  --out out/manual_kfr
```

Important KFR-only flags:

- `--solver`: `dense`, `cg`, `bicgstab`
- `--solver-max-iters`: maximum iterative solver iterations
- `--solver-tol`: residual tolerance for iterative solvers
- `--solver-diag-shift`: diagonal regularization (Tikhonov)
- `--solver-jacobi`: `1` enables Jacobi preconditioning for iterative solvers

Generated KFR files:

- `kfr_metrics.csv`
- `particles_initial.csv`
- `particles_final.csv`
- `particle_snapshots.csv`
- `reference_samples.csv`
- `run_metadata.json`

Shell helper scripts (`scripts/run_smoke_bench.sh`,
`scripts/run_full_local_bench.sh`) now write into unique run directories under
`out/runs/{run_id}/` and append entries to `out/runs/manifest.jsonl`.

## Notebook quickstart

This repository now includes notebook-oriented wrappers that run C++ binaries,
stream command output into notebook cells, and store each run in a non-overwriting
run registry.

### 1. Start Jupyter from the project root

```bash
cd metric-tree-cpp
jupyter lab
```

### 2. Open one of these notebooks

- `notebooks/01_single_run_visual_check.ipynb`
- `notebooks/02_sweep_and_compare.ipynb`
- `notebooks/03_svgd_single_run_visual_check.ipynb`
- `notebooks/04_svgd_theta_and_exact_comparison.ipynb`
- `notebooks/05_kfr_single_run_visual_check.ipynb`

### 3. Edit parameters in top config cells

Parameters are Python dataclasses in `notebooks/config.py` and include:

- single run: tree, `N`, `d`, theta, approximate, seed
- benchmark run: `n_values`, `theta_values`, `d`, repeats, approximate

### 4. Run cells to execute C++ commands

Execution wrappers in `notebooks/runner.py`:

- build binaries (optional)
- call `mtree_cli`, `tree_bench`, or `svgd_cli`
- stream stdout/stderr into notebook output cells
- write logs and metadata files
- append run records to manifest

### 5. Plot and compare results

Use helpers in `notebooks/analysis.py` to:

- load run manifest
- aggregate benchmark CSV outputs
- render runtime and sparsity charts
- reload SVGD artifacts by `run_id` without rerunning C++
- render W1-over-time and 2D projected particle plots/snapshots

## Python usage (optional bindings)

```python
import mtree_cpp

summary = mtree_cpp.build_and_interact(
    tree="vptree",
    n=1000,
    d=8,
    theta=1.0,
    approximate=True,
    seed=42,
)
print(summary)
```

## Output schema

### Run registry layout

Notebook and updated shell-script workflows write to a run registry under:

- `out/runs/{run_id}/`

where `run_id` follows:

- `{timestamp_utc}_{label}_{short_config_hash}`

This makes repeated runs collision-safe and keeps full history for later
comparison.

Each run directory contains:

- command metadata: `command.json`
- command logs: `stdout.log`, `stderr.log`
- executable outputs such as CSV and metadata JSON

Manifest index:

- `out/runs/manifest.jsonl` (one JSON record per run)
- used for historical filtering and plotting

`nodes.csv`:

- `node_id,parent,left,right,depth,is_left,node_size,num_particles`

`node_counts.csv` and `squared_distances.csv`:

- COO-style rows with `row,col,value`
- `row` in `[0, N-1]`, `col` in `[0, 2N-2]`

`run_metadata.json`:

- run timestamp
- tree type and parameters (`n,d,theta,approximate,seed`)
- structural metrics (`num_nodes, nnz`)
- timing metrics (`build_ms, interactions_ms`)

`command.json`:

- run identity (`run_id`, `kind`, `preset`)
- full command string
- return code
- start/finish timestamps
- output directory

`manifest.jsonl` record:

- `run_id`, `kind`, `status`
- params dictionary
- artifact paths (`run_dir`, logs, command file, metadata file)
- run timestamps

## Quality and testing

Current tests cover:

- full binary tree invariants (`2N-1`, leaf structure, child consistency),
- CSR structural validity (`indptr`, index bounds, nnz consistency).

Future tests will include:

- permutation-invariance checks where expected,
- edge cases (`N=1`, duplicate points, degenerate dimensions),
- cross-language parity against fixed Python baselines.

## Benchmark methodology (current and planned)

Current implementation provides repeat-averaged timings for tree build and interaction assembly.

Planned benchmark hardening:

- warmup iterations,
- confidence intervals and stddev,
- hardware metadata capture,
- thread-count sweeps,
- accuracy proxies vs denser references,
- automatic non-regression checks in CI.

## Roadmap

1. Add cross-language parity harness against Python reference outputs.
2. Add sparse compute kernels for downstream operations (matmul + solver interfaces).
3. Expand pybind API to expose arrays directly to NumPy.
4. Add experiment config files and scriptable sweep orchestration.
5. Add CI pipeline for smoke tests and benchmark artifacts.

## Contributing notes

- Keep behavior changes behind tests.
- Preserve output schema stability (`CSV + JSON`) to avoid notebook breakage.
- Include benchmark deltas for performance-impacting changes.

## Authoring new script integrations

When adding a new C++ executable or shell workflow, follow this pattern so it
is notebook-compatible by default:

1. Expose parameters as CLI flags, not hardcoded constants.
2. Accept an explicit `--out` directory.
3. Write machine-readable metadata (`run_metadata.json` or equivalent).
4. Ensure logs can be captured by subprocess and saved as `stdout.log`/`stderr.log`.
5. Register runs in `out/runs/manifest.jsonl` with params and artifact paths.
6. Add a minimal notebook cell example that calls the new command through
  `notebooks/runner.py`.
7. Add one plot helper in `notebooks/analysis.py` for quick visual verification.
