#!/usr/bin/env python3
"""Executa todos os cenários de Shopping e Escola com os 3 algoritmos
e gera os gráficos comparativos (gráficos de linha por contagem de agentes e gráficos de barras).
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

# Garante que src/ está no path
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BellmanFordAlgorithm, BEMEAlgorithm, ECSSNAlgorithm
from config.schema import load_scenario, build_simulation
from core.simulation_engine import SimulationEngine
from utils.exporter import export_results
from utils.plotter import plot_lines_from_csv, plot_group
import pandas as pd

SCENARIOS_DIR = SRC_DIR / "config" / "scenarios"
RESULTS_DIR = SRC_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "bellman_ford": BellmanFordAlgorithm,
    "beme": BEMEAlgorithm,
    "ecssn": ECSSNAlgorithm,
}

SHOPPING_SCENARIOS = [f"shopping_n{n}" for n in range(100, 2001, 100)]
SCHOOL_SCENARIOS = [f"school_n{n}" for n in range(100, 301, 20)]

FIELDNAMES = [
    "scenario_id", "group", "algorithm", "seed", "tet", "mce", "aps",
    "avg_path_risk", "exec_time_total_s", "exec_time_mean_s", "finalized"
]


def run_one(scenario_name: str, algo_name: str) -> dict:
    scenario_path = SCENARIOS_DIR / f"{scenario_name}.yaml"
    config = load_scenario(scenario_path)
    grid, agents, exits, hazards, obstacles = build_simulation(config)
    algo_cls = ALGORITHMS[algo_name]
    engine = SimulationEngine(grid, algo_cls(), agents, exits, hazards, obstacles)
    results = engine.run(max_ticks=config.max_ticks)

    # Salva no benchmark.csv mestre
    export_results(
        results,
        scenario_id=config.scenario_id,
        group=config.group,
        algorithm=algo_name,
        seed=config.agents.seed,
    )

    exec_time = results.get("execution_time") or {}
    avg_risk = results.get("average_path_risk")
    return {
        "scenario_id": config.scenario_id,
        "group": config.group,
        "algorithm": algo_name,
        "seed": config.agents.seed,
        "tet": results.get("tet"),
        "mce": results.get("mce"),
        "aps": round(float(results.get("aps") or 0.0), 6),
        "avg_path_risk": round(float(avg_risk), 6) if avg_risk is not None else 0.0,
        "exec_time_total_s": round(float(exec_time.get("total") or 0.0), 6),
        "exec_time_mean_s": round(float(exec_time.get("mean_per_tick") or 0.0), 8),
        "finalized": results.get("finalized"),
    }


def execute_group(group_name: str, scenarios: list[str]) -> list[dict]:
    total_runs = len(scenarios) * len(ALGORITHMS)
    print(f"\n{'='*70}")
    print(f"  Iniciando Grupo {group_name.upper()} ({len(scenarios)} cenários x 3 algoritmos = {total_runs} execuções)")
    print(f"{'='*70}")

    rows = []
    run_idx = 0
    t_start = time.perf_counter()

    for sid in scenarios:
        for algo_name in ALGORITHMS:
            run_idx += 1
            t0 = time.perf_counter()
            row = run_one(sid, algo_name)
            dt = time.perf_counter() - t0
            rows.append(row)
            print(
                f"[{run_idx:02d}/{total_runs:02d}] {sid:18s} | {algo_name:12s} | "
                f"TET={row['tet']:4d} | MCE={row['mce']:4d} | APS={row['aps']:.4f} | "
                f"Tempo={dt:.2f}s"
            )

    elapsed = time.perf_counter() - t_start
    print(f"\nGrupo {group_name} finalizado em {elapsed:.1f}s.")

    # Exporta CSV específico do grupo
    group_csv = RESULTS_DIR / f"{group_name}_benchmark.csv"
    with group_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV do grupo salvo em: {group_csv}")

    # Gera gráficos
    print(f"Gerando gráficos de linhas e barras para {group_name}...")
    plot_lines_from_csv(group_csv)
    df = pd.read_csv(group_csv)
    plot_group(df, group_name)

    return rows


def main() -> None:
    print("======================================================================")
    print("  Benchmark de Evacuação: Shopping Center e Escola")
    print("  Comparação entre Bellman-Ford, BEME e ECSSN")
    print("======================================================================")

    # 1. Grupo Escola (11 cenários: 100 a 300 agentes)
    execute_group("school", SCHOOL_SCENARIOS)

    # 2. Grupo Shopping (20 cenários: 100 a 2000 agentes)
    execute_group("shopping", SHOPPING_SCENARIOS)

    print("\n======================================================================")
    print("  Todas as simulações e gráficos foram gerados com sucesso!")
    print("  Diretório de gráficos: src/results/plots/")
    print("======================================================================")


if __name__ == "__main__":
    main()
