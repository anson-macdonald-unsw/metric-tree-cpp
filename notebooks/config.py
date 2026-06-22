from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CliRunConfig:
    tree: str = "vptree"
    n: int = 1000
    d: int = 8
    theta: float = 1.0
    approximate: bool = True
    seed: int = 42

    def to_params(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkRunConfig:
    n_values: tuple[int, ...] = (100, 300, 1000)
    theta_values: tuple[float, ...] = (0.8, 1.0, 1.3)
    d: int = 8
    repeats: int = 5
    approximate: bool = True

    def to_params(self) -> dict[str, Any]:
        data = asdict(self)
        data["n_values"] = list(self.n_values)
        data["theta_values"] = list(self.theta_values)
        return data


@dataclass(frozen=True)
class SvgdRunConfig:
    interaction_mode: str = "tree"
    budget_mode: str = "steps"
    duration_sec: float = 0.0
    max_steps_for_duration: int = 0
    tree: str = "vptree"
    n: int = 200
    d: int = 2
    steps: int = 250
    step_size: float = 0.03
    theta: float = 1.0
    target_sparsity: float = 0.0
    approximate: bool = True
    snapshot_count: int = 20
    reference_samples: int = 2000
    seed: int = 42
    init_seed: int = 31415
    mode_count: int = 4
    weights: tuple[float, ...] | None = None
    means: tuple[float, ...] | None = None
    variances: tuple[float, ...] | None = None
    projection_dims: tuple[int, int] = (0, 1)
    progress: bool = True
    progress_every: int = 1
    kernel: str = "imq"
    kernel_bandwidth: float = 0.0
    target_name: str = "gaussian_mixture"
    target_prior_sigma: float = 1.0
    target_ystar: float = 0.0
    target_sigma_eps: float = 1.0

    def to_params(self) -> dict[str, Any]:
        data = asdict(self)
        if self.weights is not None:
            data["weights"] = list(self.weights)
        if self.means is not None:
            data["means"] = list(self.means)
        if self.variances is not None:
            data["variances"] = list(self.variances)
        data["projection_dims"] = list(self.projection_dims)
        return data


@dataclass(frozen=True)
class KfrRunConfig:
    interaction_mode: str = "tree"
    budget_mode: str = "steps"
    duration_sec: float = 0.0
    max_steps_for_duration: int = 0
    tree: str = "vptree"
    n: int = 200
    d: int = 2
    steps: int = 250
    step_size: float = 0.02
    theta: float = 1.0
    approximate: bool = True
    snapshot_count: int = 20
    reference_samples: int = 2000
    seed: int = 42
    init_seed: int = 31415
    mode_count: int = 4
    weights: tuple[float, ...] | None = None
    means: tuple[float, ...] | None = None
    variances: tuple[float, ...] | None = None
    projection_dims: tuple[int, int] = (0, 1)
    progress: bool = True
    progress_every: int = 1
    kernel: str = "imq"
    kernel_bandwidth: float = 0.0
    target_name: str = "gaussian_mixture"
    target_prior_sigma: float = 1.0
    target_ystar: float = 0.0
    target_sigma_eps: float = 1.0
    solver: str = "cg"
    solver_max_iters: int = 500
    solver_tol: float = 1e-6
    solver_diag_shift: float = 1e-6
    solver_jacobi: bool = True
    init_particles_path: str = ""  # if set, read initial particles from this CSV (Julia format)

    def to_params(self) -> dict[str, Any]:
        data = asdict(self)
        if self.weights is not None:
            data["weights"] = list(self.weights)
        if self.means is not None:
            data["means"] = list(self.means)
        if self.variances is not None:
            data["variances"] = list(self.variances)
        data["projection_dims"] = list(self.projection_dims)
        data.pop("init_particles_path", None)  # passed via --init-particles, not as a plain param
        return data


@dataclass(frozen=True)
class RunOptions:
    preset: str | None = None
    build_before_run: bool = True
    out_root: Path = Path("out/runs")
    overwrite: bool = False
    label: str | None = None
    verbose: bool = True
    env: dict[str, str] = field(default_factory=dict)
