from __future__ import annotations

import hashlib
import json
import os
import numbers
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import BenchmarkRunConfig, CliRunConfig, KfrRunConfig, RunOptions, SvgdRunConfig


class _NumpyEncoder(json.JSONEncoder):
    """Serialise numpy scalars and arrays to plain Python types."""

    def default(self, obj: object) -> object:
        try:
            import numpy as np  # noqa: PLC0415

            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except ImportError:
            pass
        if isinstance(obj, numbers.Integral):
            return int(obj)
        if isinstance(obj, numbers.Real):
            return float(obj)
        return super().default(obj)


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    command: list[str]
    return_code: int
    manifest_record: dict[str, Any]
    metadata: dict[str, Any]


def default_preset() -> str:
    if Path("/opt/homebrew/opt/llvm/bin/clang++").exists():
        return "macos-llvm"
    return "default"


def _timestamp_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _config_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), cls=_NumpyEncoder).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:8]


def _ensure_build(preset: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[build] Configuring preset={preset}")
    subprocess.run(["cmake", "--preset", preset], cwd=ROOT, check=True)
    if verbose:
        print(f"[build] Building preset={preset}")
    subprocess.run(["cmake", "--build", "--preset", preset], cwd=ROOT, check=True)


def _next_run_dir(out_root: Path, base_id: str, overwrite: bool) -> tuple[str, Path]:
    out_root.mkdir(parents=True, exist_ok=True)
    if overwrite:
        run_dir = out_root / base_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return base_id, run_dir

    candidate_id = base_id
    suffix = 0
    while True:
        run_dir = out_root / candidate_id
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=False)
            return candidate_id, run_dir
        suffix += 1
        candidate_id = f"{base_id}_{suffix:02d}"


def _append_manifest(record: dict[str, Any], out_root: Path) -> Path:
    manifest_path = out_root / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True, cls=_NumpyEncoder) + "\n")
    return manifest_path


def _run_command(
    command: list[str],
    cwd: Path,
    run_dir: Path,
    verbose: bool,
    env: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    stdout_lines: list[str] = []

    with stdout_path.open("w", encoding="utf-8") as out_fh:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            stdout_lines.append(line)
            out_fh.write(line)
            if verbose:
                print(line, end="", flush=True)
        return_code = process.wait()

    stderr_path.write_text("", encoding="utf-8")
    return return_code, stdout_lines


def _execute(
    command: list[str],
    run_kind: str,
    params: dict[str, Any],
    options: RunOptions,
    executable_name: str,
) -> RunResult:
    preset = options.preset or default_preset()
    out_root = (ROOT / options.out_root).resolve()

    if options.build_before_run:
        _ensure_build(preset, verbose=options.verbose)

    started_at = datetime.now(timezone.utc)
    id_payload = {
        "kind": run_kind,
        "exe": executable_name,
        "preset": preset,
        "params": params,
        "label": options.label,
    }
    run_hash = _config_hash(id_payload)
    label = options.label or run_kind
    base_id = f"{_timestamp_utc()}_{label}_{run_hash}"
    run_id, run_dir = _next_run_dir(out_root, base_id, options.overwrite)

    effective_command = command + ["--out", str(run_dir)]
    if options.verbose:
        print("[run]", " ".join(effective_command))

    env = os.environ.copy()
    env.update(options.env)
    return_code, _stdout_lines = _run_command(
        effective_command,
        cwd=ROOT,
        run_dir=run_dir,
        verbose=options.verbose,
        env=env,
    )
    finished_at = datetime.now(timezone.utc)

    metadata_path = run_dir / "run_metadata.json"
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    command_record = {
        "run_id": run_id,
        "kind": run_kind,
        "executable": executable_name,
        "preset": preset,
        "params": params,
        "command": effective_command,
        "return_code": return_code,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "run_dir": str(run_dir),
        "metadata_file": str(metadata_path) if metadata_path.exists() else "",
    }
    (run_dir / "command.json").write_text(json.dumps(command_record, indent=2, sort_keys=True, cls=_NumpyEncoder), encoding="utf-8")

    manifest_record = {
        "run_id": run_id,
        "kind": run_kind,
        "status": "success" if return_code == 0 else "failed",
        "preset": preset,
        "params": params,
        "run_dir": str(run_dir),
        "stdout_log": str(run_dir / "stdout.log"),
        "stderr_log": str(run_dir / "stderr.log"),
        "command_file": str(run_dir / "command.json"),
        "metadata_file": str(metadata_path) if metadata_path.exists() else "",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
    }
    _append_manifest(manifest_record, out_root)

    if return_code != 0:
        raise RuntimeError(f"Command failed with return code {return_code}: {' '.join(effective_command)}")

    return RunResult(
        run_id=run_id,
        run_dir=run_dir,
        command=effective_command,
        return_code=return_code,
        manifest_record=manifest_record,
        metadata=metadata,
    )


def run_cli(config: CliRunConfig, options: RunOptions | None = None) -> RunResult:
    opts = options or RunOptions()
    preset = opts.preset or default_preset()
    executable = (ROOT / "build" / preset / "mtree_cli").resolve()
    params = config.to_params()
    command = [
        str(executable),
        "--interaction-mode",
        str(config.interaction_mode),
        "--budget-mode",
        str(config.budget_mode),
        "--duration-sec",
        str(config.duration_sec),
        "--max-steps-duration",
        str(config.max_steps_for_duration),
        "--tree",
        str(config.tree),
        "--n",
        str(config.n),
        "--d",
        str(config.d),
        "--theta",
        str(config.theta),
        "--approximate",
        "1" if config.approximate else "0",
        "--seed",
        str(config.seed),
    ]
    return _execute(command, "cli", params, opts, executable_name="mtree_cli")


def run_benchmark(config: BenchmarkRunConfig, options: RunOptions | None = None) -> RunResult:
    opts = options or RunOptions()
    preset = opts.preset or default_preset()
    executable = (ROOT / "build" / preset / "tree_bench").resolve()
    params = config.to_params()
    n_values_csv = ",".join(str(v) for v in config.n_values)
    theta_values_csv = ",".join(str(v) for v in config.theta_values)

    command = [
        str(executable),
        "--n-values",
        n_values_csv,
        "--theta-values",
        theta_values_csv,
        "--d",
        str(config.d),
        "--repeats",
        str(config.repeats),
        "--approximate",
        "1" if config.approximate else "0",
    ]
    return _execute(command, "benchmark", params, opts, executable_name="tree_bench")


def run_svgd(config: SvgdRunConfig, options: RunOptions | None = None) -> RunResult:
    opts = options or RunOptions()
    preset = opts.preset or default_preset()
    executable = (ROOT / "build" / preset / "svgd_cli").resolve()
    params = config.to_params()

    command = [
        str(executable),
        "--interaction-mode",
        str(config.interaction_mode),
        "--budget-mode",
        str(config.budget_mode),
        "--duration-sec",
        str(config.duration_sec),
        "--max-steps-duration",
        str(config.max_steps_for_duration),
        "--tree",
        str(config.tree),
        "--n",
        str(config.n),
        "--d",
        str(config.d),
        "--steps",
        str(config.steps),
        "--step-size",
        str(config.step_size),
        "--theta",
        str(config.theta),
        "--target-sparsity",
        str(config.target_sparsity),
        "--approximate",
        "1" if config.approximate else "0",
        "--snapshot-count",
        str(config.snapshot_count),
        "--reference-samples",
        str(config.reference_samples),
        "--seed",
        str(config.seed),
        "--init-seed",
        str(config.init_seed),
        "--progress",
        "1" if config.progress else "0",
        "--progress-every",
        str(config.progress_every),
        "--kernel",
        str(config.kernel),
        "--mode-count",
        str(config.mode_count),
        "--target-name",
        str(config.target_name),
        "--target-prior-sigma",
        str(config.target_prior_sigma),
        "--target-ystar",
        str(config.target_ystar),
        "--target-sigma-eps",
        str(config.target_sigma_eps),
        "--kernel-bandwidth",
        str(config.kernel_bandwidth),
        "--projection-dims",
        f"{config.projection_dims[0]},{config.projection_dims[1]}",
    ]

    if config.weights is not None:
        command.extend(["--weights", ",".join(str(v) for v in config.weights)])
    if config.means is not None:
        command.extend(["--means", ",".join(str(v) for v in config.means)])
    if config.variances is not None:
        command.extend(["--variances", ",".join(str(v) for v in config.variances)])

    return _execute(command, "svgd", params, opts, executable_name="svgd_cli")


def run_kfr(config: KfrRunConfig, options: RunOptions | None = None) -> RunResult:
    opts = options or RunOptions()
    preset = opts.preset or default_preset()
    executable = (ROOT / "build" / preset / "kfr_cli").resolve()
    params = config.to_params()

    command = [
        str(executable),
        "--interaction-mode",
        str(config.interaction_mode),
        "--budget-mode",
        str(config.budget_mode),
        "--duration-sec",
        str(config.duration_sec),
        "--max-steps-duration",
        str(config.max_steps_for_duration),
        "--tree",
        str(config.tree),
        "--n",
        str(config.n),
        "--d",
        str(config.d),
        "--steps",
        str(config.steps),
        "--step-size",
        str(config.step_size),
        "--theta",
        str(config.theta),
        "--approximate",
        "1" if config.approximate else "0",
        "--snapshot-count",
        str(config.snapshot_count),
        "--reference-samples",
        str(config.reference_samples),
        "--seed",
        str(config.seed),
        "--init-seed",
        str(config.init_seed),
        "--progress",
        "1" if config.progress else "0",
        "--progress-every",
        str(config.progress_every),
        "--mode-count",
        str(config.mode_count),
        "--projection-dims",
        f"{config.projection_dims[0]},{config.projection_dims[1]}",
        "--solver",
        str(config.solver),
        "--solver-max-iters",
        str(config.solver_max_iters),
        "--solver-tol",
        str(config.solver_tol),
        "--solver-diag-shift",
        str(config.solver_diag_shift),
        "--solver-jacobi",
        "1" if config.solver_jacobi else "0",
        "--kernel",
        str(config.kernel),
        "--kernel-bandwidth",
        str(config.kernel_bandwidth),
        "--target-name",
        str(config.target_name),
        "--target-prior-sigma",
        str(config.target_prior_sigma),
        "--target-ystar",
        str(config.target_ystar),
        "--target-sigma-eps",
        str(config.target_sigma_eps),
    ]

    if config.weights is not None:
        command.extend(["--weights", ",".join(str(v) for v in config.weights)])
    if config.means is not None:
        command.extend(["--means", ",".join(str(v) for v in config.means)])
    if config.variances is not None:
        command.extend(["--variances", ",".join(str(v) for v in config.variances)])
    if config.init_particles_path:
        command.extend(["--init-particles", str(config.init_particles_path)])

    return _execute(command, "kfr", params, opts, executable_name="kfr_cli")


def run_many_benchmarks(
    configs: list[BenchmarkRunConfig],
    options: RunOptions | None = None,
) -> list[RunResult]:
    opts = options or RunOptions()
    results: list[RunResult] = []
    for idx, config in enumerate(configs):
        label = opts.label or f"benchmark_{idx:02d}"
        local_opts = RunOptions(**{**asdict(opts), "label": label})
        results.append(run_benchmark(config, local_opts))
    return results


def run_many_cli(
    configs: list[CliRunConfig],
    options: RunOptions | None = None,
) -> list[RunResult]:
    opts = options or RunOptions()
    results: list[RunResult] = []
    for idx, config in enumerate(configs):
        label = opts.label or f"cli_{idx:02d}"
        local_opts = RunOptions(**{**asdict(opts), "label": label})
        results.append(run_cli(config, local_opts))
    return results
