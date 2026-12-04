#!/usr/bin/env python3
"""Experimento: Cenário Escola (160 pedestres) executado 100 vezes com
Bellman-Ford, Dijkstra e BEME.

Gera dados estatísticos completos, gráficos analíticos e validação de hipóteses.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BellmanFordAlgorithm, BEMEAlgorithm, DijkstraAlgorithm
from config.schema import build_simulation, load_scenario
from core.simulation_engine import SimulationEngine
from utils.graph_plotter import generate_path_image

SCENARIO_ID = "school_n160"
SCENARIO_PATH = SRC_DIR / "config" / "scenarios" / f"{SCENARIO_ID}.yaml"
RESULTS_DIR = SRC_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = RESULTS_DIR / "plots" / "school_n160_100runs"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "bellman_ford": ("Bellman-Ford", BellmanFordAlgorithm, "#4C72B0"),
    "dijkstra": ("Dijkstra", DijkstraAlgorithm, "#8172B3"),
    "beme": ("BEME", BEMEAlgorithm, "#DD8452"),
}

NUM_REPETITIONS = 100

FIELDNAMES = [
    "scenario_id",
    "group",
    "algorithm",
    "algo_label",
    "rep",
    "seed",
    "tet",
    "mce",
    "aps",
    "avg_path_risk",
    "exec_time_total_s",
    "exec_time_mean_s",
    "finalized",
    "west_exits_evacuated",
    "east_exits_evacuated",
]


def _worker_simulation(task: tuple[str, str, int, int]) -> dict:
    scenario_path_str, algo_name, rep_idx, sim_seed = task
    config = load_scenario(Path(scenario_path_str))
    grid, agents, exits, hazards, obstacles = build_simulation(config)
    algo_cls = ALGORITHMS[algo_name][1]
    algo_inst = algo_cls()
    engine = SimulationEngine(
        grid, algo_inst, agents, exits, hazards, obstacles, seed=sim_seed
    )
    results = engine.run(max_ticks=config.max_ticks)

    exec_time = results.get("execution_time") or {}
    avg_risk = results.get("average_path_risk")

    # Exits: pos[0] == 0 -> Oeste, pos[0] == 41 -> Leste
    west_evac = sum(e.total_evacuated for e in exits if e.pos[0] == 0)
    east_evac = sum(e.total_evacuated for e in exits if e.pos[0] == 41)

    evac_ticks = list(engine._metrics._evacuation_ticks.values())

    return {
        "scenario_id": config.scenario_id,
        "group": config.group,
        "algorithm": algo_name,
        "algo_label": ALGORITHMS[algo_name][0],
        "rep": rep_idx,
        "seed": sim_seed,
        "tet": int(results.get("tet") or 0),
        "mce": int(results.get("mce") or 0),
        "aps": round(float(results.get("aps") or 0.0), 6),
        "avg_path_risk": round(float(avg_risk), 6) if avg_risk is not None else 0.0,
        "exec_time_total_s": round(float(exec_time.get("total") or 0.0), 6),
        "exec_time_mean_s": round(float(exec_time.get("mean_per_tick") or 0.0), 8),
        "finalized": bool(results.get("finalized")),
        "west_exits_evacuated": west_evac,
        "east_exits_evacuated": east_evac,
        "evacuation_ticks": evac_ticks,
    }


def run_experiment() -> tuple[pd.DataFrame, list[dict]]:
    total_runs = len(ALGORITHMS) * NUM_REPETITIONS
    workers = min(12, os.cpu_count() or 4)

    print("=" * 80)
    print("  EXPERIMENTO: ESCOLA COM 160 PEDESTRES (100 REPETIÇÕES POR ALGORITMO)")
    print(f"  Algoritmos: {', '.join(k for k in ALGORITHMS.keys())}")
    print(f"  Repetições por algoritmo: {NUM_REPETITIONS} (Total: {total_runs})")
    print(f"  Processos paralelos: {workers}")
    print("=" * 80)

    tasks: list[tuple[str, str, int, int]] = []
    for algo_name in ALGORITHMS:
        for rep in range(NUM_REPETITIONS):
            sim_seed = 42 + rep * 1000 + 7
            tasks.append((str(SCENARIO_PATH), algo_name, rep, sim_seed))

    t_start = time.perf_counter()
    raw_results: list[dict] = []
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(_worker_simulation, task): task for task in tasks}
        for future in concurrent.futures.as_completed(future_map):
            completed += 1
            res = future.result()
            raw_results.append(res)
            if completed % 25 == 0 or completed == total_runs:
                pct = completed / total_runs * 100
                elapsed = time.perf_counter() - t_start
                rate = completed / elapsed if elapsed > 0 else 0
                print(f"  Progresso: [{completed:3d}/{total_runs:3d}] ({pct:5.1f}%) — {rate:.1f} sim/s")

    elapsed_total = time.perf_counter() - t_start
    print(f"\nTodas as {total_runs} simulações concluídas em {elapsed_total:.2f}s!")

    # Ordena resultados
    raw_results.sort(key=lambda r: (r["algorithm"], r["rep"]))

    # Salva CSV com dados de cada execução
    csv_file = RESULTS_DIR / "school_n160_100runs.csv"
    with csv_file.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for r in raw_results:
            row_copy = {k: r[k] for k in FIELDNAMES}
            writer.writerow(row_copy)
    print(f"Dados brutos (300 linhas) salvos em: {csv_file}")

    # DataFrame pandas
    df = pd.DataFrame([{k: r[k] for k in FIELDNAMES} for r in raw_results])
    return df, raw_results


def generate_representative_paths():
    """Gera visualização das rotas no grid para cada algoritmo (seed=42)."""
    print("\nGerando mapas de trajetórias representativas no grid da escola...")
    config = load_scenario(SCENARIO_PATH)
    for algo_key, (algo_label, algo_cls, _) in ALGORITHMS.items():
        grid, agents, exits, hazards, obstacles = build_simulation(config)
        engine = SimulationEngine(
            grid, algo_cls(), agents, exits, hazards, obstacles, seed=42
        )
        engine.run(max_ticks=config.max_ticks)
        out_img = generate_path_image(
            config,
            agents,
            exits,
            hazards,
            obstacles,
            algo_key,
            output_dir=PLOTS_DIR,
            suffix="_rep0",
        )
        print(f"  Trajetória [{algo_label}] salva em: {out_img}")


def generate_plots_and_analysis(df: pd.DataFrame, raw_results: list[dict]):
    sns.set_theme(style="whitegrid", palette="muted")
    palette = {ALGORITHMS[k][0]: ALGORITHMS[k][2] for k in ALGORITHMS}
    algo_order = [ALGORITHMS[k][0] for k in ALGORITHMS]

    # 1. Gráficos de Distribuição (Boxplot + Violinplot combinados)
    metrics_info = [
        ("tet", "TET — Tempo Total de Evacuação (ticks)", "01_tet_distribution.png", "Menor é melhor"),
        ("mce", "MCE — Pico Máximo de Aglomeração na Saída (agentes)", "02_mce_distribution.png", "Menor é melhor"),
        ("aps", "APS — Alongamento Médio do Caminho (Path Stretch)", "03_aps_distribution.png", "Próximo de 1.0 é melhor"),
        ("exec_time_total_s", "Tempo de Execução CPU do Algoritmo (s)", "04_cpu_time_distribution.png", "Menor é melhor"),
    ]

    for col, title, fname, note in metrics_info:
        fig, (ax_box, ax_hist) = plt.subplots(
            1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.2, 1]}
        )

        # Boxplot com stripplot (jitter de pontos individuais)
        sns.boxplot(
            data=df,
            x="algo_label",
            y=col,
            order=algo_order,
            palette=palette,
            ax=ax_box,
            width=0.45,
            fliersize=3,
            boxprops=dict(alpha=0.85),
        )
        sns.stripplot(
            data=df,
            x="algo_label",
            y=col,
            order=algo_order,
            ax=ax_box,
            color="black",
            alpha=0.25,
            jitter=0.18,
            size=4,
        )
        ax_box.set_title(f"{title}\n({note})", fontsize=11, fontweight="bold")
        ax_box.set_xlabel("Algoritmo", fontweight="bold")
        ax_box.set_ylabel(col.upper())

        # Anotar médias no boxplot
        means = df.groupby("algo_label")[col].mean()
        stds = df.groupby("algo_label")[col].std()
        for i, algo in enumerate(algo_order):
            m = means[algo]
            s = stds[algo]
            fmt = f"μ={m:.3f}\nσ={s:.3f}" if col in ["aps", "exec_time_total_s"] else f"μ={m:.1f}\nσ={s:.2f}"
            ax_box.text(
                i,
                ax_box.get_ylim()[0] + (ax_box.get_ylim()[1] - ax_box.get_ylim()[0]) * 0.05,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8),
            )

        # Histograma / KDE
        for algo in algo_order:
            subset = df[df["algo_label"] == algo][col]
            sns.kdeplot(
                subset,
                ax=ax_hist,
                label=algo,
                color=palette[algo],
                fill=True,
                alpha=0.25,
                linewidth=2,
            )
        ax_hist.set_title(f"Densidade de Probabilidade (KDE)\nN=100 execuções", fontsize=11, fontweight="bold")
        ax_hist.set_xlabel(col.upper())
        ax_hist.set_ylabel("Densidade")
        ax_hist.legend(title="Algoritmo")

        fig.suptitle(f"Análise de Distribuição: {title} (Escola - 160 Pedestres)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        out_p = PLOTS_DIR / fname
        fig.savefig(out_p, dpi=150)
        plt.close(fig)
        print(f"  Salvo: {out_p}")

    # 2. Resumo Comparativo em Barras com Barras de Erro (Média ± Desvio Padrão)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes_flat = axes.flatten()

    for idx, (col, title, _, note) in enumerate(metrics_info):
        ax = axes_flat[idx]
        mean_s = df.groupby("algo_label")[col].mean().reindex(algo_order)
        std_s = df.groupby("algo_label")[col].std().reindex(algo_order)

        x_coords = np.arange(len(algo_order))
        bars = ax.bar(
            x_coords,
            mean_s.values,
            yerr=std_s.values,
            capsize=5,
            color=[palette[a] for a in algo_order],
            edgecolor="black",
            linewidth=0.8,
            width=0.55,
            alpha=0.9,
        )

        for bar, m, s in zip(bars, mean_s.values, std_s.values):
            fmt = f"{m:.3f}±{s:.3f}" if col in ["aps", "exec_time_total_s"] else f"{m:.1f}±{s:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + s + (max(mean_s.values) * 0.03),
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_xticks(x_coords)
        ax.set_xticklabels(algo_order, fontsize=10, fontweight="bold")
        ax.set_title(f"{title}", fontsize=10, fontweight="bold")
        ax.set_ylabel(col.upper())
        ax.set_ylim(0, (max(mean_s.values + std_s.values)) * 1.25)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    fig.suptitle("Desempenho Comparativo Médio ± Desvio Padrão (100 Repetições)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    bar_path = PLOTS_DIR / "05_metrics_summary_bars.png"
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {bar_path}")

    # 3. Dinâmica Temporal de Evacuação (Curva Média de Evacuação e Taxa de Vazão)
    # Reúne curvas de evacuação de cada run
    max_tet = int(df["tet"].max())
    ticks_grid = np.arange(max_tet + 2)

    curves_by_algo: dict[str, list[np.ndarray]] = {k: [] for k in ALGORITHMS}
    for item in raw_results:
        algo_k = item["algorithm"]
        evac_ticks = item["evacuation_ticks"]
        # Constrói array de contagem acumulada
        curve = np.zeros(max_tet + 2)
        for t in evac_ticks:
            if t <= max_tet:
                curve[t:] += 1
        curves_by_algo[algo_k].append(curve)

    fig, (ax_cum, ax_rate) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]}
    )

    for algo_k, (algo_lbl, _, colr) in ALGORITHMS.items():
        arr = np.array(curves_by_algo[algo_k])  # shape: (100, max_tet + 2)
        mean_curve = np.mean(arr, axis=0)
        std_curve = np.std(arr, axis=0)

        # Plot curva acumulada
        ax_cum.plot(ticks_grid, mean_curve, label=f"{algo_lbl} (TET médio={df[df['algorithm']==algo_k]['tet'].mean():.1f})", color=colr, linewidth=2.5)
        ax_cum.fill_between(
            ticks_grid,
            np.clip(mean_curve - std_curve, 0, 160),
            np.clip(mean_curve + std_curve, 0, 160),
            color=colr,
            alpha=0.18,
        )

        # Taxa de vazão instantânea (derivada média móvel)
        flow_rate = np.diff(mean_curve, prepend=0)
        # Suavização com janela de 5 ticks
        window = 5
        smoothed_flow = np.convolve(flow_rate, np.ones(window) / window, mode="same")
        ax_rate.plot(ticks_grid, smoothed_flow, label=algo_lbl, color=colr, linewidth=1.8)

    ax_cum.axhline(160, color="gray", linestyle=":", label="Total (160 pedestres)")
    ax_cum.set_ylabel("Pedestres Evacuados (Acumulado)", fontsize=11, fontweight="bold")
    ax_cum.set_title("Dinâmica de Evacuação Média ao Longo dos Ticks (100 Repetições)", fontsize=13, fontweight="bold")
    ax_cum.grid(True, linestyle="--", alpha=0.5)
    ax_cum.legend(loc="lower right", fontsize=10)

    ax_rate.set_xlabel("Passos de Tempo (Ticks)", fontsize=11, fontweight="bold")
    ax_rate.set_ylabel("Vazão Média (ped/tick)", fontsize=10, fontweight="bold")
    ax_rate.grid(True, linestyle="--", alpha=0.5)
    ax_rate.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    dynamics_path = PLOTS_DIR / "06_evacuation_dynamics.png"
    fig.savefig(dynamics_path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {dynamics_path}")

    # 4. Gráfico de Balanceamento de Carga entre Portas (Saída Oeste vs Saída Leste)
    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = np.arange(len(algo_order))
    width = 0.35

    west_means = [df[df["algo_label"] == a]["west_exits_evacuated"].mean() for a in algo_order]
    west_stds = [df[df["algo_label"] == a]["west_exits_evacuated"].std() for a in algo_order]
    east_means = [df[df["algo_label"] == a]["east_exits_evacuated"].mean() for a in algo_order]
    east_stds = [df[df["algo_label"] == a]["east_exits_evacuated"].std() for a in algo_order]

    r1 = ax.bar(x_pos - width / 2, west_means, width, yerr=west_stds, capsize=4, label="Porta Oeste (x=0)", color="#2b5c8f", edgecolor="black", linewidth=0.7)
    r2 = ax.bar(x_pos + width / 2, east_means, width, yerr=east_stds, capsize=4, label="Porta Leste (x=41)", color="#e07a5f", edgecolor="black", linewidth=0.7)

    for r, vals in zip([r1, r2], [west_means, east_means]):
        for bar, val in zip(r, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                f"{val:.1f}\n({val/160*100:.1f}%)",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(algo_order, fontsize=11, fontweight="bold")
    ax.set_ylabel("Média de Pedestres Evacuados", fontsize=11, fontweight="bold")
    ax.set_title("Balanceamento de Evacuação por Porta: Oeste vs Leste", fontsize=13, fontweight="bold")
    ax.axhline(80, color="gray", linestyle="--", alpha=0.7, label="Ideal Balanceado (50% = 80)")
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    exit_path = PLOTS_DIR / "07_exit_load_balancing.png"
    fig.savefig(exit_path, dpi=150)
    plt.close(fig)
    print(f"  Salvo: {exit_path}")

    # 5. Geração de Tabela Resumo com Estatísticas Descritivas e Testes de Hipótese
    summary_rows = []
    for algo_k, (algo_lbl, _, _) in ALGORITHMS.items():
        sub = df[df["algorithm"] == algo_k]
        for metric in ["tet", "mce", "aps", "avg_path_risk", "exec_time_total_s", "west_exits_evacuated", "east_exits_evacuated"]:
            s = sub[metric]
            ci95 = stats.sem(s) * stats.t.ppf((1 + 0.95) / 2, len(s) - 1) if len(s) > 1 else 0.0
            summary_rows.append({
                "algorithm": algo_k,
                "algo_label": algo_lbl,
                "metric": metric,
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "median": round(float(s.median()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "ci95_half": round(float(ci95), 4),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = RESULTS_DIR / "school_n160_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Tabela resumo salva em: {summary_csv}")

    # Realiza Testes Estatísticos (ANOVA / Kruskal-Wallis)
    print("\n" + "=" * 80)
    print("  TESTES DE HIPÓTESE ESTATÍSTICA (N=100)")
    print("=" * 80)
    test_results = {}
    for metric in ["tet", "mce", "aps", "exec_time_total_s"]:
        samples = [df[df["algorithm"] == a][metric].values for a in ALGORITHMS]
        # Kruskal-Wallis (não-paramétrico)
        kw_stat, kw_p = stats.kruskal(*samples)
        # ANOVA
        f_stat, f_p = stats.f_oneway(*samples)
        test_results[metric] = {
            "kw_stat": kw_stat,
            "kw_p": kw_p,
            "f_stat": f_stat,
            "f_p": f_p,
        }
        print(f"  Métrica: {metric.upper():18s} | Kruskal-Wallis H={kw_stat:8.2f} (p={kw_p:.2e}) | ANOVA F={f_stat:8.2f} (p={f_p:.2e})")

    # Testes pareados de Mann-Whitney U entre pares de algoritmos para TET
    print("\n  Testes pareados post-hoc (Mann-Whitney U) para TET:")
    algo_keys = list(ALGORITHMS.keys())
    for i in range(len(algo_keys)):
        for j in range(i + 1, len(algo_keys)):
            a1, a2 = algo_keys[i], algo_keys[j]
            s1 = df[df["algorithm"] == a1]["tet"]
            s2 = df[df["algorithm"] == a2]["tet"]
            u_stat, u_p = stats.mannwhitneyu(s1, s2, alternative="two-sided")
            print(f"    {ALGORITHMS[a1][0]:12s} vs {ALGORITHMS[a2][0]:12s}: U={u_stat:6.1f}, p-valor={u_p:.3e}")

    return summary_df, test_results


def main():
    df, raw_results = run_experiment()
    generate_representative_paths()
    summary_df, test_results = generate_plots_and_analysis(df, raw_results)
    print("\n" + "=" * 80)
    print("  Experimento Escola (160 pedestres x 100 repetições) concluído com sucesso!")
    print(f"  Gráficos salvos em: {PLOTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
