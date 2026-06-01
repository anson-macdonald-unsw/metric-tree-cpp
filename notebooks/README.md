# Notebook Workflow

This folder contains a lightweight Python orchestration layer and example notebooks
for running C++ executables from Jupyter with live logs and non-overwriting output
storage.

## Files

- config.py: dataclasses for run parameters.
- runner.py: executes mtree_cli, tree_bench, and svgd_cli; streams logs; writes run registry.
- analysis.py: manifest loading, benchmark helpers, and SVGD plot/reload helpers.
- 01_single_run_visual_check.ipynb: one-run sanity workflow.
- 02_sweep_and_compare.ipynb: parameter sweeps and comparisons.
- 03_svgd_single_run_visual_check.ipynb: single-run SVGD visual validation and run reload.
- 04_svgd_theta_and_exact_comparison.ipynb: SVGD comparison (exact and different choices of theta) with W1 plot and particle animation.

## Run registry

All notebook-driven runs go to out/runs/{run_id}/ where:

- run_id = {utc timestamp}_{label}_{short hash}
- stdout.log and stderr.log are always saved
- command.json stores command and parameter metadata
- manifest.jsonl indexes all runs

This avoids overwrite and supports historical analysis across many configs.

## SVGD artifacts

SVGD runs write additional files into each run directory:

- svgd_metrics.csv
- particles_initial.csv
- particles_final.csv
- particle_snapshots.csv
- reference_samples.csv
- run_metadata.json (includes target params, projection dims, snapshot steps)
