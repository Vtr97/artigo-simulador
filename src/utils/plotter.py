from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_RESULTS_DIR = Path(__file__).parent.parent / "results"
_PLOTS_DIR = _RESULTS_DIR / "plots"

_ALGORITHMS = ["bellman_ford", "beme", "dijkstra", "ecssn"]
_ALGO_LABELS = {
    "bellman_ford": "Bellman-Ford",
    "beme": "BEME",
    "dijkstra": "Dijkstra",
    "ecssn": "ECSSN",
}
_ALGO_COLORS = {
    "bellman_ford": "#4C72B0",
    "beme": "#DD8452",
    "dijkstra": "#8172B3",
    "ecssn": "#55A868",
}

_METRICS: dict[str, str] = {
    "tet": "TET (ticks)",
    "mce": "MCE (agents)",
    "aps": "APS (steps)",
    "avg_path_risk": "Avg Path Risk",
    "exec_time_total_s": "Exec Time Total (s)",
    "exec_time_mean_s": "Exec Time Mean (s)",
}


def plot_group(df: pd.DataFrame, group: str) -> None:
    """Generates one bar-chart per metric comparing the algorithms."""
    group_df = df[df["group"] == group].copy()
    if group_df.empty:
        return

    _PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = sorted(group_df["scenario_id"].unique())
    x_pos = list(range(len(scenarios)))

    present_algos = [a for a in _ALGORITHMS if a in group_df["algorithm"].values]
    if not present_algos:
        present_algos = _ALGORITHMS

    bar_width = 0.8 / max(len(present_algos), 1)
    offsets = [(i - (len(present_algos) - 1) / 2) * bar_width for i in range(len(present_algos))]

    for metric, ylabel in _METRICS.items():
        if group_df[metric].isna().all():
            continue

        fig, ax = plt.subplots(figsize=(max(8, len(scenarios) * 2), 5))

        for algo, offset in zip(present_algos, offsets):
            values = [
                group_df.loc[
                    (group_df["scenario_id"] == s) & (group_df["algorithm"] == algo),
                    metric,
                ].mean()
                for s in scenarios
            ]
            ax.bar(
                [xi + offset for xi in x_pos],
                values,
                bar_width,
                label=_ALGO_LABELS.get(algo, algo),
                color=_ALGO_COLORS.get(algo, "#888888"),
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(scenarios, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Group {group.upper()} — {ylabel}")
        ax.legend()
        fig.tight_layout()

        out = _PLOTS_DIR / f"group_{group}_{metric}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  Saved: {out}")


def plot_all(csv_path: str | Path | None = None) -> None:
    """Reads the benchmark CSV and generates comparison charts for every group."""
    path = Path(csv_path) if csv_path else _RESULTS_DIR / "benchmark.csv"
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")

    df = pd.read_csv(path)
    for group in sorted(df["group"].unique()):
        print(f"Plotting group {group}...")
        plot_group(df, group)


_ALGO_MARKERS = {"bellman_ford": "o", "beme": "s", "dijkstra": "D", "ecssn": "^"}
_N_AGENTS_RE = re.compile(r"_n(\d+)$")


def plot_lines_from_csv(csv_path: str | Path, output_dir: str | Path | None = None) -> None:
    """For a single benchmark CSV generates one line-chart per metric.

    Each chart has x = number of agents (parsed from scenario_id) and one
    line per algorithm.  Output is saved to:
        results/plots/lines/<csv_stem>/<metric>.png (or output_dir if specified)
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Extract n_agents from scenario_id (e.g. "h_large_even_v1_n400" → 400)
    def _n_agents(sid: str) -> int | None:
        m = _N_AGENTS_RE.search(sid)
        return int(m.group(1)) if m else None

    df["n_agents"] = df["scenario_id"].map(_n_agents)
    df = df.dropna(subset=["n_agents"])
    df["n_agents"] = df["n_agents"].astype(int)

    n_values = sorted(df["n_agents"].unique())
    if not n_values:
        print(f"  No n_agents found in {csv_path.name}, skipping.")
        return

    out_dir = Path(output_dir) if output_dir else _PLOTS_DIR / "lines" / csv_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    group_name = df["group"].iloc[0] if "group" in df.columns else csv_path.stem

    for metric, ylabel in _METRICS.items():
        if metric not in df.columns or df[metric].isna().all():
            continue

        fig, ax = plt.subplots(figsize=(8, 5))

        for algo in _ALGORITHMS:
            algo_sub = df[df["algorithm"] == algo]
            if algo_sub.empty:
                continue
            algo_df = algo_sub.groupby("n_agents")[metric].mean()
            std_df = algo_sub.groupby("n_agents")[metric].std()
            xs = [n for n in n_values if n in algo_df.index]
            if not xs:
                continue
            ys = [algo_df[n] for n in xs]
            color = _ALGO_COLORS.get(algo, "#888888")
            ax.plot(
                xs,
                ys,
                marker=_ALGO_MARKERS.get(algo, "o"),
                color=color,
                label=_ALGO_LABELS.get(algo, algo),
                linewidth=2,
                markersize=6,
            )
            # Add error band if multiple repetitions exist
            if not std_df.isna().all():
                std_vals = [std_df.get(n, 0.0) for n in xs]
                if any(pd.notna(s) and s > 0 for s in std_vals):
                    ys_arr = np.array(ys, dtype=float)
                    std_arr = np.array([0.0 if pd.isna(s) else s for s in std_vals], dtype=float)
                    ax.fill_between(xs, ys_arr - std_arr, ys_arr + std_arr, color=color, alpha=0.15)

        ax.set_xlabel("Number of Agents")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{group_name} — {ylabel}")
        ax.set_xticks(n_values)
        ax.legend()
        fig.tight_layout()

        out = out_dir / f"{metric}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"  Saved: {out}")


def plot_lines_all(pattern: str) -> None:
    """Runs plot_lines_from_csv for every CSV file matched by *pattern* (glob)."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"No files matched: {pattern}")
        return
    for p in paths:
        print(f"Processing {Path(p).name} ...")
        plot_lines_from_csv(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark plotter")
    sub = parser.add_subparsers(dest="cmd")

    bars_p = sub.add_parser("bars", help="Bar charts (original behaviour)")
    bars_p.add_argument("csv", nargs="?", help="Path to benchmark CSV")

    lines_p = sub.add_parser("lines", help="Line charts per CSV")
    lines_p.add_argument(
        "pattern",
        nargs="?",
        default=str(_RESULTS_DIR / "h_large_*_benchmark.csv"),
        help="Glob pattern for benchmark CSVs (default: results/h_large_*_benchmark.csv)",
    )

    args = parser.parse_args()

    if args.cmd == "bars":
        plot_all(args.csv)
    elif args.cmd == "lines":
        plot_lines_all(args.pattern)
    else:
        parser.print_help()
