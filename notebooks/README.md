# Notebook Workflow

This folder contains a lightweight Python orchestration layer and example notebooks
for running C++ executables from Jupyter with live logs and non-overwriting output
storage.

## Files

- config.py: dataclasses for run parameters.
- runner.py: executes mtree_cli and tree_bench, streams logs, writes run registry.
- analysis.py: manifest loading and chart helpers.
- 01_single_run_visual_check.ipynb: one-run sanity workflow.
- 02_sweep_and_compare.ipynb: parameter sweeps and comparisons.

## Run registry

All notebook-driven runs go to out/runs/{run_id}/ where:

- run_id = {utc timestamp}_{label}_{short hash}
- stdout.log and stderr.log are always saved
- command.json stores command and parameter metadata
- manifest.jsonl indexes all runs

This avoids overwrite and supports historical analysis across many configs.
