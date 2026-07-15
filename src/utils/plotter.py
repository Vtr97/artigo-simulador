from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import pandas as pd

_RESULTS_DIR = Path(__file__).parent.parent / "results"
_PLOTS_DIR = _RESULTS_DIR / "plots"

_ALGORITHMS = ["bellman_ford", "beme", "ecssn"]
_ALGO_LABELS = {"bellman_ford": "Bellman-Ford", "beme": "BEME", "ecssn": "ECSSN"}
_ALGO_COLORS = {"bellman_ford": "#4C72B0", "beme": "#DD8452", "ecssn": "#55A868"}

_METRICS: dict[str, str] = {
    "tet": "TET (ticks)",
    "mce": "MCE (agents)",
    "aps": "APS (ratio)",
    "avg_path_risk": "Avg Path Risk",
    "exec_time_total_s": "Execution Time (s)",
}


def plot_group(df: pd.DataFrame, group: str) -> None:
    """Generates one bar-chart per metric comparing the three algorithms."""
    group_df = df[df["group"] == group].copy()
    if group_df.empty:
        return

    _PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = sorted(group_df["scenario_id"].unique())
    x_pos = list(range(len(scenarios)))
    bar_width = 0.25

    for metric, ylabel in _METRICS.items():
        if group_df[metric].isna().all():
            continue

        fig, ax = plt.subplots(figsize=(max(8, len(scenarios) * 2), 5))
        offsets = [-bar_width, 0.0, bar_width]

        for algo, offset in zip(_ALGORITHMS, offsets):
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
