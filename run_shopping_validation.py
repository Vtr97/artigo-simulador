#!/usr/bin/env python3
"""Validação de cenário de alta densidade de Shopping Center (shopping_n2000: 2000 agentes, 100x100).
Executa os algoritmos Dijkstra, BEME e ECSSN, coleta métricas detalhadas de evacuação temporal,
distribuição de saídas e trajetórias, gerando gráficos para validação.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BEMEAlgorithm, DijkstraAlgorithm, ECSSNAlgorithm
from config.schema import load_scenario, build_simulation
from core.simulation_engine import SimulationEngine
from utils.graph_plotter import generate_path_image

PLOTS_DIR = SRC_DIR / "results" / "plots" / "shopping_validation"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "dijkstra": ("Dijkstra", DijkstraAlgorithm(), "#8172B3", "D"),
    "beme": ("BEME", BEMEAlgorithm(), "#DD8452", "s"),
    "ecssn": ("ECSSN", ECSSNAlgorithm(), "#55A868", "^"),
}


def run_shopping_scenario(scenario_id: str = "shopping_n2000", seed: int = 42) -> dict:
    scenario_path = SRC_DIR / "config" / "scenarios" / f"{scenario_id}.yaml"
    config = load_scenario(scenario_path)

    results_data: dict[str, dict] = {}

    print("=" * 80)
    print(f"  Executando Validação de Alta Densidade: {scenario_id}")
    print(f"  Malha: {config.grid_width}x{config.grid_height} | Agentes: {config.agents.count} | Saídas: {len(config.exits)}")
    print("=" * 80)

    for algo_key, (algo_label, algo_inst, color, marker) in ALGORITHMS.items():
        print(f"\n--- Executando {algo_label} ---")
        grid, agents, exits, hazards, obstacles = build_simulation(config)
        engine = SimulationEngine(
            grid, algo_inst, agents, exits, hazards, obstacles, seed=seed
        )

        t0 = time.perf_counter()
        summary = engine.run(max_ticks=config.max_ticks)
        elapsed_wall = time.perf_counter() - t0

        # Coleta curva de evacuação acumulada no tempo
        evac_ticks = engine._metrics._evacuation_ticks
        tet = summary["tet"] or 0
        curve = [0] * (tet + 1)
        for tick in evac_ticks.values():
            if tick <= tet:
                curve[tick] += 1

        # Acumula curva
        cumulative = np.cumsum(curve).tolist()

        # Coleta contagem por saída
        exit_counts = [exit_obj.total_evacuated for exit_obj in exits]
        exit_labels = [f"S{i+1}\n({exit_obj.pos[0]},{exit_obj.pos[1]})" for i, exit_obj in enumerate(exits)]

        # Gera mapa de trajetórias
        path_img = generate_path_image(
            config, agents, exits, hazards, obstacles, algo_key, output_dir=PLOTS_DIR
        )

        results_data[algo_key] = {
            "label": algo_label,
            "color": color,
            "marker": marker,
            "summary": summary,
            "elapsed_wall": elapsed_wall,
            "cumulative": cumulative,
            "tet": tet,
            "mce": summary["mce"],
            "aps": summary["aps"],
            "cpu_time": summary["execution_time"].get("total", 0.0),
            "exit_counts": exit_counts,
            "exit_labels": exit_labels,
            "path_img": path_img,
        }

        print(f"  Finalizado: TET={tet} ticks | MCE={summary['mce']} | APS={summary['aps']:.4f} | CPU={results_data[algo_key]['cpu_time']:.3f}s (Wall={elapsed_wall:.2f}s)")

    # 1. Gráfico da Curva Temporal de Evacuação (Agentes Evacuados vs Ticks)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1]})

    for algo_key, data in results_data.items():
        xs = list(range(len(data["cumulative"])))
        ys = data["cumulative"]
        ax1.plot(xs, ys, label=f"{data['label']} (TET = {data['tet']})", color=data["color"], linewidth=2.5)

        # Taxa de evacuação instantânea (suavizada com média móvel janela 10)
        diff = np.diff([0] + ys)
        window = 10
        smoothed = np.convolve(diff, np.ones(window)/window, mode="same")
        ax2.plot(xs, smoothed, label=data["label"], color=data["color"], linewidth=1.5, alpha=0.85)

    ax1.set_ylabel("Pedestres Evacuados (Acumulado)", fontsize=11, fontweight="bold")
    ax1.set_title(f"Dinâmica de Evacuação Temporal — {scenario_id.upper()} (N = {config.agents.count})", fontsize=13, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.axhline(config.agents.count, color="gray", linestyle=":", label=f"Total ({config.agents.count})")
    ax1.legend(loc="lower right", fontsize=10)

    ax2.set_xlabel("Passos de Tempo (Ticks)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Vazão (pedestres/tick)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    curve_path = PLOTS_DIR / f"{scenario_id}_evacuation_dynamics.png"
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    print(f"\nSalvo gráfico da dinâmica temporal: {curve_path}")

    # 2. Gráfico Comparativo de Métricas (Barras)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    metrics_to_plot = [
        ("tet", "TET (ticks) — Menor é melhor", axes[0, 0]),
        ("mce", "MCE (agentes pico) — Menor é melhor", axes[0, 1]),
        ("aps", "APS (alongamento médio) — Próximo de 1.0 é melhor", axes[1, 0]),
        ("cpu_time", "Tempo de Execução CPU (s) — Menor é melhor", axes[1, 1]),
    ]

    algo_names = [d["label"] for d in results_data.values()]
    algo_colors = [d["color"] for d in results_data.values()]

    for key, title, ax in metrics_to_plot:
        vals = [d[key] for d in results_data.values()]
        bars = ax.bar(algo_names, vals, color=algo_colors, width=0.5, edgecolor="black", linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        # Anota valores em cima das barras
        for bar, val in zip(bars, vals):
            fmt = f"{val:.4f}" if key == "aps" else (f"{val:.3f}s" if key == "cpu_time" else f"{val:.0f}")
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(vals)*0.02),
                    fmt, ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)

    fig.suptitle(f"Comparativo de Desempenho — {scenario_id.upper()} ({config.agents.count} agentes)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    metrics_path = PLOTS_DIR / f"{scenario_id}_metrics_comparison.png"
    fig.savefig(metrics_path, dpi=150)
    plt.close(fig)
    print(f"Salvo gráfico comparativo de métricas: {metrics_path}")

    # 3. Distribuição de Evacuação por Saída (Balanceamento de Carga)
    fig, ax = plt.subplots(figsize=(10, 5))
    x_indices = np.arange(len(exits))
    width = 0.25

    for i, (algo_key, data) in enumerate(results_data.items()):
        offset = (i - 1) * width
        rects = ax.bar(
            x_indices + offset, data["exit_counts"], width,
            label=data["label"], color=data["color"], edgecolor="black", linewidth=0.7
        )
        for rect in rects:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2, h + 15,
                    f"{int(h)}", ha="center", va="bottom", fontsize=8, rotation=0)

    ax.set_ylabel("Pedestres Evacuados", fontsize=11, fontweight="bold")
    ax.set_title(f"Balanceamento de Carga entre as 6 Saídas — {scenario_id.upper()}", fontsize=13, fontweight="bold")
    ax.set_xticks(x_indices)
    ax.set_xticklabels(results_data["dijkstra"]["exit_labels"], fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(max(d["exit_counts"]) for d in results_data.values()) * 1.18)
    fig.tight_layout()
    exit_path = PLOTS_DIR / f"{scenario_id}_exit_distribution.png"
    fig.savefig(exit_path, dpi=150)
    plt.close(fig)
    print(f"Salvo gráfico de balanceamento de saídas: {exit_path}")

    print("\n" + "=" * 80)
    print("  Validação Concluída com Sucesso!")
    print(f"  Diretório dos Gráficos: {PLOTS_DIR}")
    print("=" * 80)

    return results_data


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else "shopping_n2000"
    run_shopping_scenario(scenario)
