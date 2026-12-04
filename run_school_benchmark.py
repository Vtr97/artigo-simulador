#!/usr/bin/env python3
"""Executa todos os cenários de Escola com os algoritmos BEME, ECSSN e Dijkstra
(excluindo Bellman-Ford) 50 vezes por cenário para mitigar o não-determinismo
do desempate estocástico, calculando os valores médios e gerando os gráficos de linha
em src/results/plots/lines/school/.
"""
from __future__ import annotations

import concurrent.futures
import csv
import os
import sys
import time
from pathlib import Path

import pandas as pd

# Garante que src/ está no path
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BEMEAlgorithm, DijkstraAlgorithm, ECSSNAlgorithm
from config.schema import load_scenario, build_simulation
from core.simulation_engine import SimulationEngine
from utils.exporter import export_results
from utils.plotter import plot_lines_from_csv

SCENARIOS_DIR = SRC_DIR / "config" / "scenarios"
RESULTS_DIR = SRC_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = RESULTS_DIR / "plots" / "lines" / "school"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "beme": BEMEAlgorithm,
    "ecssn": ECSSNAlgorithm,
    "dijkstra": DijkstraAlgorithm,
}

SCHOOL_SCENARIOS = [f"school_n{n}" for n in range(100, 301, 20)]
NUM_REPETITIONS = 50

FIELDNAMES = [
    "scenario_id", "group", "algorithm", "seed", "rep", "tet", "mce", "aps",
    "avg_path_risk", "exec_time_total_s", "exec_time_mean_s", "finalized"
]


def _worker_simulation(task: tuple[str, str, int, int]) -> dict:
    scenario_name, algo_name, rep_idx, sim_seed = task
    scenario_path = SCENARIOS_DIR / f"{scenario_name}.yaml"
    config = load_scenario(scenario_path)

    # Mantém o posicionamento inicial reprodutível pelo seed do cenário,
    # enquanto sim_seed controla a semente estocástica da arbitragem de conflitos.
    grid, agents, exits, hazards, obstacles = build_simulation(config)
    algo_cls = ALGORITHMS[algo_name]
    engine = SimulationEngine(
        grid, algo_cls(), agents, exits, hazards, obstacles, seed=sim_seed
    )
    results = engine.run(max_ticks=config.max_ticks)

    exec_time = results.get("execution_time") or {}
    avg_risk = results.get("average_path_risk")
    return {
        "scenario_id": config.scenario_id,
        "group": config.group,
        "algorithm": algo_name,
        "seed": sim_seed,
        "rep": rep_idx,
        "tet": results.get("tet"),
        "mce": results.get("mce"),
        "aps": round(float(results.get("aps") or 0.0), 6),
        "avg_path_risk": round(float(avg_risk), 6) if avg_risk is not None else 0.0,
        "exec_time_total_s": round(float(exec_time.get("total") or 0.0), 6),
        "exec_time_mean_s": round(float(exec_time.get("mean_per_tick") or 0.0), 8),
        "finalized": results.get("finalized"),
    }


def main() -> None:
    total_runs = len(SCHOOL_SCENARIOS) * len(ALGORITHMS) * NUM_REPETITIONS
    workers = min(12, os.cpu_count() or 4)

    print("=" * 80)
    print("  Benchmark de Evacuação Estocástica: Escola (100 a 300 agentes)")
    print(f"  Algoritmos: {', '.join(ALGORITHMS.keys())} (sem Bellman-Ford)")
    print(f"  Repetições por cenário: {NUM_REPETITIONS}")
    print(f"  Total de simulações: {total_runs}  |  Processos paralelos: {workers}")
    print("=" * 80)

    # Monta lista de tarefas
    tasks: list[tuple[str, str, int, int]] = []
    for sid in SCHOOL_SCENARIOS:
        for algo_name in ALGORITHMS:
            for rep in range(NUM_REPETITIONS):
                sim_seed = 42 + rep * 1000 + 7
                tasks.append((sid, algo_name, rep, sim_seed))

    t_start = time.perf_counter()
    rows: list[dict] = []
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        # Mapeia execução paralela
        futures = {executor.submit(_worker_simulation, task): task for task in tasks}

        for future in concurrent.futures.as_completed(futures):
            completed += 1
            row = future.result()
            rows.append(row)
            if completed % 100 == 0 or completed == total_runs:
                pct = completed / total_runs * 100
                elapsed = time.perf_counter() - t_start
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"  Progresso: [{completed:4d}/{total_runs:4d}] ({pct:5.1f}%) — {rate:.1f} sim/s")

    elapsed = time.perf_counter() - t_start
    print(f"\nTodas as {total_runs} simulações concluídas em {elapsed:.1f}s.")

    # Ordena linhas por cenário, algoritmo e repetição
    rows.sort(key=lambda r: (r["scenario_id"], r["algorithm"], r["rep"]))

    # Salva todos os dados individuais em school_benchmark.csv
    group_csv = RESULTS_DIR / "school_benchmark.csv"
    with group_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV com todas as 1650 execuções salvo em: {group_csv}")

    # Calcula médias e desvios padrão
    df = pd.DataFrame(rows)
    df["n_agents"] = df["scenario_id"].str.extract(r"_n(\d+)").astype(int)

    summary_df = df.groupby(["scenario_id", "n_agents", "algorithm"]).agg(
        tet_mean=("tet", "mean"),
        tet_std=("tet", "std"),
        mce_mean=("mce", "mean"),
        mce_std=("mce", "std"),
        aps_mean=("aps", "mean"),
        aps_std=("aps", "std"),
        avg_risk_mean=("avg_path_risk", "mean"),
        exec_time_mean=("exec_time_total_s", "mean"),
    ).reset_index()

    summary_csv = RESULTS_DIR / "school_benchmark_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Resumo com médias (50 repetições) salvo em: {summary_csv}")

    # Exibe tabela resumo comparativa
    print("\n" + "=" * 90)
    print("  Valores Médios Consolidados (50 Repetições por Densidade)")
    print("=" * 90)
    print(f"{'Cenário':14s} | {'Algoritmo':10s} | {'TET (médio ± std)':20s} | {'MCE (médio)':12s} | {'APS (médio)':12s} | {'CPU (s)':8s}")
    print("-" * 90)
    for _, row in summary_df.iterrows():
        tet_str = f"{row['tet_mean']:5.1f} ± {row['tet_std']:3.1f}"
        print(
            f"{row['scenario_id']:14s} | {row['algorithm']:10s} | {tet_str:20s} | "
            f"{row['mce_mean']:12.1f} | {row['aps_mean']:12.4f} | {row['exec_time_mean']:8.3f}"
        )
    print("=" * 90)

    # Gera gráficos de linhas comparando os valores médios
    print(f"\nGerando gráficos de linhas (com valores médios e bandas de desvio) em: {PLOTS_DIR} ...")
    plot_lines_from_csv(group_csv, output_dir=PLOTS_DIR)

    print("\n" + "=" * 80)
    print("  Todos os gráficos de linha com as médias foram gerados com sucesso!")
    print(f"  Diretório dos gráficos: {PLOTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
