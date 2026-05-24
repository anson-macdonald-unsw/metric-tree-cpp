from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_manifest(out_root: Path | str = ROOT / "out" / "runs") -> pd.DataFrame:
    out_root = Path(out_root)
    manifest_path = out_root / "manifest.jsonl"
    if not manifest_path.exists():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.sort_values("started_at_utc").reset_index(drop=True)


def filter_manifest(
    df: pd.DataFrame,
    kind: str | None = None,
    status: str | None = "success",
) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    if kind is not None:
        out = out[out["kind"] == kind]
    if status is not None:
        out = out[out["status"] == status]
    return out.reset_index(drop=True)


def load_benchmark_tables(benchmark_runs: pd.DataFrame) -> pd.DataFrame:
    if benchmark_runs.empty:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for _, row in benchmark_runs.iterrows():
        csv_path = Path(row["run_dir"]) / "benchmark_results.csv"
        if not csv_path.exists():
            continue
        frame = pd.read_csv(csv_path)
        frame["run_id"] = row["run_id"]
        frame["started_at_utc"] = row["started_at_utc"]
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def summarize_cli_runs(cli_runs: pd.DataFrame) -> pd.DataFrame:
    if cli_runs.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for _, row in cli_runs.iterrows():
        metadata_path = Path(row["run_dir"]) / "run_metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": row["run_id"],
                "started_at_utc": row["started_at_utc"],
                "tree": metadata.get("tree", ""),
                "n": float(metadata.get("n", 0)),
                "d": float(metadata.get("d", 0)),
                "theta": float(metadata.get("theta", 0)),
                "num_nodes": float(metadata.get("num_nodes", 0)),
                "nnz": float(metadata.get("nnz", 0)),
                "median_sq": float(metadata.get("median_sq", 0)),
                "build_ms": float(metadata.get("build_ms", 0)),
                "interactions_ms": float(metadata.get("interactions_ms", 0)),
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def plot_benchmark_runtime(df: pd.DataFrame) -> None:
    if df.empty:
        print("No benchmark data to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for (tree, theta), grp in df.groupby(["tree", "theta"]):
        grp = grp.sort_values("n")
        label = f"{tree}, theta={theta}"
        ax.plot(grp["n"], grp["mean_total_ms"], marker="o", label=label)

    ax.set_xlabel("N")
    ax.set_ylabel("Mean total runtime (ms)")
    ax.set_title("Tree benchmark runtime")
    ax.grid(True, alpha=0.2)
    ax.legend()
    plt.show()


def plot_benchmark_nnz(df: pd.DataFrame) -> None:
    if df.empty:
        print("No benchmark data to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for (tree, theta), grp in df.groupby(["tree", "theta"]):
        grp = grp.sort_values("n")
        label = f"{tree}, theta={theta}"
        ax.plot(grp["n"], grp["mean_nnz"], marker="o", label=label)

    ax.set_xlabel("N")
    ax.set_ylabel("Mean nnz")
    ax.set_title("Interaction sparsity proxy")
    ax.grid(True, alpha=0.2)
    ax.legend()
    plt.show()
