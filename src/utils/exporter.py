from __future__ import annotations

import csv
from pathlib import Path

_RESULTS_DIR = Path(__file__).parent.parent / "results"
_MASTER_CSV = _RESULTS_DIR / "benchmark.csv"
_FIELDNAMES = [
    "scenario_id",
    "group",
    "algorithm",
    "seed",
    "tet",
    "mce",
    "aps",
    "avg_path_risk",
    "exec_time_total_s",
    "exec_time_mean_s",
    "finalized",
]


def export_results(
    results: dict,
    scenario_id: str,
    group: str,
    algorithm: str,
    seed: int,
) -> Path:
    """Appends one result row to the master benchmark CSV and returns its path."""
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    exec_time = results.get("execution_time") or {}
    avg_risk = results.get("average_path_risk")

    row = {
        "scenario_id": scenario_id,
        "group": group,
        "algorithm": algorithm,
        "seed": seed,
        "tet": results.get("tet"),
        "mce": results.get("mce"),
        "aps": round(float(results.get("aps") or 0.0), 6),
        "avg_path_risk": round(float(avg_risk), 6) if avg_risk is not None else None,
        "exec_time_total_s": round(float(exec_time.get("total") or 0.0), 6),
        "exec_time_mean_s": round(float(exec_time.get("mean_per_tick") or 0.0), 8),
        "finalized": results.get("finalized"),
    }

    write_header = not _MASTER_CSV.exists()
    with _MASTER_CSV.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return _MASTER_CSV
