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
class RunOptions:
    preset: str | None = None
    build_before_run: bool = True
    out_root: Path = Path("out/runs")
    overwrite: bool = False
    label: str | None = None
    verbose: bool = True
    env: dict[str, str] = field(default_factory=dict)
