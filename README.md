# metric-tree-cpp

High-performance C++ project for building metric trees (VP-tree, KD-tree), constructing hierarchical sparse interaction matrices, and exporting reproducible artifacts for Python notebook analysis.

This repository is the C++ implementation track for your existing Python pipeline in `MT-SVGD/src/tree` and `MT-SVGD/src/svgd`, with a focus on:

- parity with current semantics,
- testability and reproducibility,
- rigorous benchmark methodology,
- notebook-friendly outputs (CSV + JSON metadata).

## What is implemented now

Initial implementation milestone includes:

- C++20 core library:
  - `PointSet` contiguous point storage,
  - `KDTree` and `VPTree` builders,
  - full binary-tree structure (`2N-1` nodes for `N` points),
  - hierarchical sparse interactions in CSR format,
  - weighted median estimate from sparse squared distances.
- CLI runner:
  - builds tree,
  - computes sparse matrices,
  - writes `nodes.csv`, `node_counts.csv`, `squared_distances.csv`, `run_metadata.json`.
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
  src/
    point_set.cpp
    tree.cpp
    interactions.cpp
    export.cpp
  apps/
    mtree_cli.cpp
  benchmarks/
    tree_bench.cpp
  notebooks/
    config.py
    runner.py
    analysis.py
    01_single_run_visual_check.ipynb
    02_sweep_and_compare.ipynb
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

### 3. Edit parameters in top config cells

Parameters are Python dataclasses in `notebooks/config.py` and include:

- single run: tree, `N`, `d`, theta, approximate, seed
- benchmark run: `n_values`, `theta_values`, `d`, repeats, approximate

### 4. Run cells to execute C++ commands

Execution wrappers in `notebooks/runner.py`:

- build binaries (optional)
- call `mtree_cli` or `tree_bench`
- stream stdout/stderr into notebook output cells
- write logs and metadata files
- append run records to manifest

### 5. Plot and compare results

Use helpers in `notebooks/analysis.py` to:

- load run manifest
- aggregate benchmark CSV outputs
- render runtime and sparsity charts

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

## Alignment with existing Python code

This C++ implementation is intended to mirror semantics in:

- `MT-SVGD/src/tree/vptree.py`
- `MT-SVGD/src/tree/kdtree.py`
- `MT-SVGD/src/tree/utils.py` (`hierarchical_interactions` and weighted median behavior)

Parity hardening (exact/cross-language checks) is part of the next milestone.

## Quality and testing

Current tests cover:

- full binary tree invariants (`2N-1`, leaf structure, child consistency),
- CSR structural validity (`indptr`, index bounds, nnz consistency).

Near-term test expansions:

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
