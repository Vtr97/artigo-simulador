#!/usr/bin/env python3
"""Experimento de Simulação no Cenário de Shopping Center (Cenário 2) com Variação de Densidade.

Avalia o desempenho dos algoritmos de evacuação sob 11 níveis de população
(300 a 1.300 pedestres) em 50 repetições por combinação, calculando Média,
Desvio Padrão (s), Erro Padrão (SE), Margem de Erro (ME) e Intervalo de Confiança
de 95% (IC 95%) para as 3 métricas essenciais:
  - TTE: Tempo Total de Evacuação (segundos)
  - LMS: Lotação Máxima nas Saídas (pedestres)
  - Tempo Total de CPU: Tempo de processamento da CPU (segundos)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import math
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import scipy.stats as stats

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BEMEAlgorithm, DijkstraAlgorithm, ECSSNAlgorithm
from config.schema import build_simulation, load_scenario
from core.simulation_engine import SimulationEngine

SCENARIOS_DIR = SRC_DIR / "config" / "scenarios"
RESULTS_DIR = SRC_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALGORITMOS = {
    "dijkstra": ("Dijkstra", DijkstraAlgorithm),
    "beme": ("BEME", BEMEAlgorithm),
    "ecssn": ("ECSSN", ECSSNAlgorithm),
}

CENARIOS_SHOPPING_PADRAO = [f"shopping_n{n}" for n in range(300, 1301, 100)]

COLUNAS_BRUTAS = [
    "cenario_id",
    "n_pedestres",
    "algoritmo",
    "rotulo_algoritmo",
    "rep",
    "semente",
    "tte_s",
    "lms_pedestres",
    "ttc_cpu_s",
    "evacuacao_concluida",
]


def _worker_simulacao(tarefa: tuple[str, str, int, int]) -> dict:
    """Executa uma única simulação individual (trabalhador multiprocesso)."""
    nome_cenario, chave_algo, rep_idx, semente_sim = tarefa
    caminho_cenario = SCENARIOS_DIR / f"{nome_cenario}.yaml"
    config = load_scenario(caminho_cenario)

    grid, agents, exits, hazards, obstacles = build_simulation(config)
    classe_algo = ALGORITMOS[chave_algo][1]
    motor = SimulationEngine(
        grid, classe_algo(), agents, exits, hazards, obstacles, seed=semente_sim
    )
    resultado = motor.run(max_ticks=config.max_ticks)

    tempo_exec = resultado.get("execution_time") or {}
    m_agentes = re.search(r"_n(\d+)$", nome_cenario)
    n_ped = int(m_agentes.group(1)) if m_agentes else len(agents)

    return {
        "cenario_id": nome_cenario,
        "n_pedestres": n_ped,
        "algoritmo": chave_algo,
        "rotulo_algoritmo": ALGORITMOS[chave_algo][0],
        "rep": rep_idx,
        "semente": semente_sim,
        "tte_s": int(resultado.get("tet") or 0),
        "lms_pedestres": int(resultado.get("mce") or 0),
        "ttc_cpu_s": round(float(tempo_exec.get("total") or 0.0), 6),
        "evacuacao_concluida": bool(resultado.get("finalized")),
    }


def executar_experimento(
    cenarios: list[str],
    algoritmos: list[str],
    num_repeticoes: int,
    num_processos: int,
) -> tuple[pd.DataFrame, list[dict]]:
    total_tarefas = len(cenarios) * len(algoritmos) * num_repeticoes
    print("=" * 85)
    print("  SIMULAÇÃO NO CENÁRIO 2 (SHOPPING CENTER): VARIAÇÃO DE POPULAÇÃO (300 A 1300)")
    print(f"  Cenários: {len(cenarios)} ({cenarios[0]} até {cenarios[-1]})")
    print(f"  Algoritmos: {', '.join(ALGORITMOS[a][0] for a in algoritmos)}")
    print(f"  Repetições por combinação: {num_repeticoes} (Total: {total_tarefas})")
    print(f"  Processadores paralelos: {num_processos}")
    print("=" * 85)

    tarefas = []
    for cenario in cenarios:
        for algo in algoritmos:
            for rep in range(num_repeticoes):
                semente_sim = 42 + rep * 1000 + 7
                tarefas.append((cenario, algo, rep, semente_sim))

    t_inicio = time.perf_counter()
    linhas_brutas = []
    concluidas = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processos) as executor:
        futuros = {executor.submit(_worker_simulacao, t): t for t in tarefas}
        for f in concurrent.futures.as_completed(futuros):
            concluidas += 1
            res = f.result()
            linhas_brutas.append(res)
            if concluidas % 50 == 0 or concluidas == total_tarefas:
                pct = concluidas / total_tarefas * 100
                elapsed = time.perf_counter() - t_inicio
                taxa = concluidas / elapsed if elapsed > 0 else 0
                print(f"  Progresso: [{concluidas:4d}/{total_tarefas:4d}] ({pct:5.1f}%) — {taxa:.1f} sim/s")

    tempo_total = time.perf_counter() - t_inicio
    print(f"\nTodas as {total_tarefas} simulações concluídas em {tempo_total:.2f} segundos!")

    linhas_brutas.sort(key=lambda r: (r["n_pedestres"], r["algoritmo"], r["rep"]))

    csv_bruto = RESULTS_DIR / "shopping_densidade_dados_brutos.csv"
    with csv_bruto.open("w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_BRUTAS)
        escritor.writeheader()
        escritor.writerows(linhas_brutas)
    print(f"Dados brutos exportados para: {csv_bruto}")

    df = pd.DataFrame(linhas_brutas)
    return df, linhas_brutas


def calcular_sumario(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estatísticas descritivas e inferenciais a 95% de confiança."""
    metricas = [
        ("tte_s", "Tempo Total de Evacuação (s)"),
        ("lms_pedestres", "Lotação Máxima nas Saídas (pedestres)"),
        ("ttc_cpu_s", "Tempo Total de CPU (s)"),
    ]

    linhas_sumario = []
    grupos = df.groupby(["cenario_id", "n_pedestres", "algoritmo", "rotulo_algoritmo"])

    for (cenario, n_ped, algo, rotulo_algo), sub in grupos:
        n_amostras = len(sub)
        t_crit = stats.t.ppf(0.975, df=n_amostras - 1) if n_amostras > 1 else 1.96

        for col_m, nome_m in metricas:
            serie = sub[col_m].astype(float)
            media = float(serie.mean())
            std = float(serie.std(ddof=1)) if n_amostras > 1 else 0.0
            sem = std / math.sqrt(n_amostras) if n_amostras > 0 else 0.0
            me95 = t_crit * sem
            inf95 = media - me95
            sup95 = media + me95
            cv = (std / media * 100.0) if media > 0 else 0.0

            linhas_sumario.append({
                "cenario_id": cenario,
                "n_pedestres": n_ped,
                "algoritmo": algo,
                "rotulo_algoritmo": rotulo_algo,
                "metrica": col_m,
                "nome_metrica": nome_m,
                "n_repeticoes": n_amostras,
                "media": round(media, 4),
                "desvio_padrao": round(std, 4),
                "erro_padrao": round(sem, 4),
                "margem_erro_95": round(me95, 4),
                "ic95_inferior": round(inf95, 4),
                "ic95_superior": round(sup95, 4),
                "cv_percentual": round(cv, 2),
            })

    df_sumario = pd.DataFrame(linhas_sumario)
    csv_sumario = RESULTS_DIR / "shopping_densidade_sumario_estatistico.csv"
    df_sumario.to_csv(csv_sumario, index=False, encoding="utf-8")
    print(f"Sumário estatístico salvo em: {csv_sumario}")
    return df_sumario


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulação no Shopping Center (Cenário 2)")
    parser.add_argument("--repetitions", type=int, default=50, help="Repetições por combinação (padrão: 50)")
    parser.add_argument("--algorithms", type=str, default="dijkstra,beme,ecssn", help="Algoritmos a avaliar")
    parser.add_argument("--densities", type=str, default=None, help="Cenários específicos (padrão: n300 a n1300)")
    parser.add_argument("--workers", type=int, default=None, help="Número de processos paralelos")
    args = parser.parse_args()

    algos = [a.strip() for a in args.algorithms.split(",") if a.strip() in ALGORITMOS]
    cenarios = [c.strip() for c in args.densities.split(",")] if args.densities else CENARIOS_SHOPPING_PADRAO
    workers = args.workers or min(12, os.cpu_count() or 4)

    df, _ = executar_experimento(cenarios, algos, args.repetitions, workers)
    calcular_sumario(df)
    print("\nExecução experimental do Shopping Center concluída com sucesso!")


if __name__ == "__main__":
    main()
