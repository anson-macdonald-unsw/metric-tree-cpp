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


def find_run_by_id(manifest: pd.DataFrame, run_id: str) -> pd.Series:
    if manifest.empty:
        raise ValueError("Manifest is empty")
    rows = manifest[manifest["run_id"] == run_id]
    if rows.empty:
        raise ValueError(f"Run id not found: {run_id}")
    return rows.iloc[-1]


def load_svgd_tables_from_run_dir(run_dir: Path | str) -> dict[str, pd.DataFrame]:
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "svgd_metrics.csv")
    initial = pd.read_csv(run_dir / "particles_initial.csv")
    final = pd.read_csv(run_dir / "particles_final.csv")
    snapshots = pd.read_csv(run_dir / "particle_snapshots.csv")
    reference = pd.read_csv(run_dir / "reference_samples.csv")
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return {
        "metrics": metrics,
        "initial": initial,
        "final": final,
        "snapshots": snapshots,
        "reference": reference,
        "metadata": pd.DataFrame([metadata]),
    }


def load_svgd_tables_by_run_id(
    run_id: str,
    out_root: Path | str = ROOT / "out" / "runs",
) -> dict[str, pd.DataFrame]:
    manifest = load_manifest(out_root)
    row = find_run_by_id(manifest, run_id)
    return load_svgd_tables_from_run_dir(Path(row["run_dir"]))


def load_kfr_tables_from_run_dir(run_dir: Path | str) -> dict[str, pd.DataFrame]:
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "kfr_metrics.csv")
    initial = pd.read_csv(run_dir / "particles_initial.csv")
    final = pd.read_csv(run_dir / "particles_final.csv")
    snapshots = pd.read_csv(run_dir / "particle_snapshots.csv")
    reference = pd.read_csv(run_dir / "reference_samples.csv")
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return {
        "metrics": metrics,
        "initial": initial,
        "final": final,
        "snapshots": snapshots,
        "reference": reference,
        "metadata": pd.DataFrame([metadata]),
    }


def load_kfr_tables_by_run_id(
    run_id: str,
    out_root: Path | str = ROOT / "out" / "runs",
) -> dict[str, pd.DataFrame]:
    manifest = load_manifest(out_root)
    row = find_run_by_id(manifest, run_id)
    return load_kfr_tables_from_run_dir(Path(row["run_dir"]))


def plot_svgd_w1(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        print("No SVGD metrics to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(metrics["step"], metrics["w1"], marker="o", markersize=2, linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Average 1D W1")
    ax.set_title("SVGD W1 over time")
    ax.grid(True, alpha=0.2)
    plt.show()


def plot_kfr_w1(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        print("No KFR metrics to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(metrics["step"], metrics["w1"], marker="o", markersize=2, linewidth=1.5)
    ax.set_xlabel("Step")
    ax.set_ylabel("Average 1D W1")
    ax.set_title("KFR W1 over time")
    ax.grid(True, alpha=0.2)
    plt.show()


def _to_xy(df: pd.DataFrame, dim_x: int, dim_y: int) -> pd.DataFrame:
    piv = df.pivot_table(index="particle", columns="dim", values="value", aggfunc="first")
    if dim_x not in piv.columns or dim_y not in piv.columns:
        raise ValueError(f"Projection dims ({dim_x}, {dim_y}) not available in this data")
    return pd.DataFrame({"x": piv[dim_x], "y": piv[dim_y]})


def plot_svgd_initial_final(
    initial: pd.DataFrame,
    final: pd.DataFrame,
    reference: pd.DataFrame,
    dim_x: int = 0,
    dim_y: int = 1,
) -> None:
    if initial.empty or final.empty or reference.empty:
        print("Missing SVGD particles data to plot.")
        return

    init_xy = _to_xy(initial, dim_x, dim_y)
    final_xy = _to_xy(final, dim_x, dim_y)
    ref_xy = _to_xy(reference, dim_x, dim_y)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(ref_xy["x"], ref_xy["y"], s=6, alpha=0.15, label="reference")
    ax.scatter(init_xy["x"], init_xy["y"], s=10, alpha=0.55, label="initial")
    ax.scatter(final_xy["x"], final_xy["y"], s=10, alpha=0.75, label="final")
    ax.set_xlabel(f"dim {dim_x}")
    ax.set_ylabel(f"dim {dim_y}")
    ax.set_title("SVGD particle projection")
    ax.legend()
    ax.grid(True, alpha=0.2)
    plt.show()


def plot_svgd_snapshot(
    snapshots: pd.DataFrame,
    snapshot_index: int,
    dim_x: int = 0,
    dim_y: int = 1,
) -> None:
    if snapshots.empty:
        print("No SVGD snapshots to plot.")
        return

    snap = snapshots[snapshots["snapshot_index"] == snapshot_index]
    if snap.empty:
        raise ValueError(f"Snapshot index not found: {snapshot_index}")
    step = int(snap["step"].iloc[0])
    xy = _to_xy(snap, dim_x, dim_y)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(xy["x"], xy["y"], s=10, alpha=0.8)
    ax.set_xlabel(f"dim {dim_x}")
    ax.set_ylabel(f"dim {dim_y}")
    ax.set_title(f"SVGD snapshot {snapshot_index} (step={step})")
    ax.grid(True, alpha=0.2)
    plt.show()
