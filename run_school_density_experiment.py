#!/usr/bin/env python3
"""Experimento de Simulação no Ambiente Escola com Variação de Densidade Populacional.

Avalia o desempenho dos algoritmos de evacuação sob diferentes níveis de densidade
populacional (100 a 300 pedestres), com rigor estatístico:
  - TTE: Tempo Total de Evacuação (segundos)
  - LMS: Lotação Máxima nas Saídas (pedestres)
  - TTC: Tempo Total de Execução Computacional da CPU (segundos)

Calcula Média, Desvio Padrão (s), Erro Padrão (SE), Margem de Erro (ME) a 95%,
Intervalo de Confiança (IC 95%), Coeficiente de Variação (CV) e realiza estudo
metodológico sobre o uso de sementes aleatórias (seeds).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from algorithms import BellmanFordAlgorithm, BEMEAlgorithm, DijkstraAlgorithm, ECSSNAlgorithm
from config.schema import build_simulation, load_scenario
from core.simulation_engine import SimulationEngine

SCENARIOS_DIR = SRC_DIR / "config" / "scenarios"
RESULTS_DIR = SRC_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = RESULTS_DIR / "plots" / "escola_densidade2"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Definição dos algoritmos suportados e suas cores de exibição
ALGORITMOS_DISPONIVEIS = {
    "dijkstra": ("Dijkstra", DijkstraAlgorithm, "#8172B3"),
    "beme": ("BEME", BEMEAlgorithm, "#DD8452"),
    "ecssn": ("ECSSN", ECSSNAlgorithm, "#55A868"),
    "bellman_ford": ("Bellman-Ford", BellmanFordAlgorithm, "#4C72B0"),
}

CENARIOS_ESCOLA_PADRAO = [f"school_n{n}" for n in range(100, 301, 20)]

COLUNAS_DADOS_BRUTOS = [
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


def _executar_tarefa_simulacao(tarefa: tuple[str, str, int, int]) -> dict:
    """Executa uma única simulação individual (trabalhador concorrente)."""
    nome_cenario, chave_algo, rep_idx, semente_sim = tarefa
    caminho_cenario = SCENARIOS_DIR / f"{nome_cenario}.yaml"
    config = load_scenario(caminho_cenario)

    # O posicionamento inicial dos alunos é mantido constante pelo seed estrutural do cenário (seed=42),
    # enquanto semente_sim governa o desempate estocástico de colisões de movimento (MovementArbitrator).
    grid, agents, exits, hazards, obstacles = build_simulation(config)
    classe_algo = ALGORITMOS_DISPONIVEIS[chave_algo][1]
    instancia_algo = classe_algo()

    motor = SimulationEngine(
        grid, instancia_algo, agents, exits, hazards, obstacles, seed=semente_sim
    )
    resultado = motor.run(max_ticks=config.max_ticks)

    tempo_exec = resultado.get("execution_time") or {}
    m_agentes = re.search(r"_n(\d+)$", nome_cenario)
    n_ped = int(m_agentes.group(1)) if m_agentes else len(agents)

    # 1 tick = 1 segundo de tempo físico de evacuação
    tte_s = int(resultado.get("tet") or 0)
    lms_ped = int(resultado.get("mce") or 0)
    ttc_cpu_s = round(float(tempo_exec.get("total") or 0.0), 6)
    concluida = bool(resultado.get("finalized"))

    return {
        "cenario_id": nome_cenario,
        "n_pedestres": n_ped,
        "algoritmo": chave_algo,
        "rotulo_algoritmo": ALGORITMOS_DISPONIVEIS[chave_algo][0],
        "rep": rep_idx,
        "semente": semente_sim,
        "tte_s": tte_s,
        "lms_pedestres": lms_ped,
        "ttc_cpu_s": ttc_cpu_s,
        "evacuacao_concluida": concluida,
    }


def executar_experimento_densidade(
    cenarios: list[str],
    algoritmos: list[str],
    num_repeticoes: int,
    num_processos: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Executa a varredura completa de simulações em paralelo."""
    total_tarefas = len(cenarios) * len(algoritmos) * num_repeticoes
    print("=" * 85)
    print("  SIMULAÇÃO NO AMBIENTE ESCOLA: VARIAÇÃO DE DENSIDADE POPULACIONAL")
    print(f"  Cenários avaliados: {len(cenarios)} ({cenarios[0]} até {cenarios[-1]})")
    print(f"  Algoritmos: {', '.join(ALGORITMOS_DISPONIVEIS[a][0] for a in algoritmos)}")
    print(f"  Repetições por combinação: {num_repeticoes}")
    print(f"  Total de execuções: {total_tarefas}  |  Processadores paralelos: {num_processos}")
    print("=" * 85)

    tarefas: list[tuple[str, str, int, int]] = []
    for cenario in cenarios:
        for algo in algoritmos:
            for rep in range(num_repeticoes):
                # Sequência de sementes pseudo-aleatórias reproduzíveis
                semente_sim = 42 + rep * 1000 + 7
                tarefas.append((cenario, algo, rep, semente_sim))

    t_inicio = time.perf_counter()
    linhas_brutas: list[dict] = []
    concluidas = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processos) as executor:
        mapa_futuros = {executor.submit(_executar_tarefa_simulacao, t): t for t in tarefas}
        for futuro in concurrent.futures.as_completed(mapa_futuros):
            concluidas += 1
            res = futuro.result()
            linhas_brutas.append(res)
            if concluidas % 50 == 0 or concluidas == total_tarefas:
                pct = concluidas / total_tarefas * 100
                tempo_decorrido = time.perf_counter() - t_inicio
                taxa = concluidas / tempo_decorrido if tempo_decorrido > 0 else 0
                print(f"  Progresso: [{concluidas:4d}/{total_tarefas:4d}] ({pct:5.1f}%) — {taxa:.1f} sim/s")

    tempo_total = time.perf_counter() - t_inicio
    print(f"\nTodas as {total_tarefas} simulações concluídas com sucesso em {tempo_total:.2f} segundos!")

    # Ordena resultados
    linhas_brutas.sort(key=lambda r: (r["n_pedestres"], r["algoritmo"], r["rep"]))

    # Salva CSV de dados brutos
    caminho_csv_bruto = RESULTS_DIR / "escola_densidade_dados_brutos.csv"
    with caminho_csv_bruto.open("w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_DADOS_BRUTOS)
        escritor.writeheader()
        escritor.writerows(linhas_brutas)
    print(f"Dados brutos individuais exportados para: {caminho_csv_bruto}")

    df = pd.DataFrame(linhas_brutas)
    return df, linhas_brutas


def calcular_estatisticas_inferenciais(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estatísticas descritivas e inferenciais completas (IC 95%, ME, SE, s, N*)."""
    metricas = [
        ("tte_s", "Tempo Total de Evacuação (s)", 1.0),
        ("lms_pedestres", "Lotação Máxima nas Saídas (pedestres)", 0.5),
        ("ttc_cpu_s", "Tempo Total de Execução da CPU (s)", 0.05),
    ]

    linhas_sumario: list[dict] = []
    grupos = df.groupby(["cenario_id", "n_pedestres", "algoritmo", "rotulo_algoritmo"])

    for (cenario, n_ped, algo, rotulo_algo), sub in grupos:
        n_amostras = len(sub)
        graus_liberdade = n_amostras - 1
        t_crit = stats.t.ppf(0.975, df=graus_liberdade) if graus_liberdade > 0 else 1.96

        for col_metrica, nome_metrica, erro_alvo in metricas:
            serie = sub[col_metrica].astype(float)
            media = float(serie.mean())
            desvio_padrao = float(serie.std(ddof=1)) if n_amostras > 1 else 0.0
            variancia = float(serie.var(ddof=1)) if n_amostras > 1 else 0.0
            erro_padrao = desvio_padrao / math.sqrt(n_amostras) if n_amostras > 0 else 0.0
            margem_erro_95 = t_crit * erro_padrao
            ic95_inferior = media - margem_erro_95
            ic95_superior = media + margem_erro_95
            cv_percentual = (desvio_padrao / media * 100.0) if media > 0 else 0.0

            # Tamanho amostral ótimo recomendado para a margem de erro alvo E
            amostra_otima = (
                math.ceil(((t_crit * desvio_padrao) / erro_alvo) ** 2)
                if erro_alvo > 0 and desvio_padrao > 0
                else n_amostras
            )

            # Teste de normalidade de Shapiro-Wilk (se n >= 3)
            p_shapiro = None
            if n_amostras >= 3 and desvio_padrao > 0:
                try:
                    _, p_shapiro = stats.shapiro(serie)
                except Exception:
                    p_shapiro = None

            linhas_sumario.append({
                "cenario_id": cenario,
                "n_pedestres": n_ped,
                "algoritmo": algo,
                "rotulo_algoritmo": rotulo_algo,
                "metrica": col_metrica,
                "nome_metrica": nome_metrica,
                "n_repeticoes": n_amostras,
                "media": round(media, 4),
                "desvio_padrao": round(desvio_padrao, 4),
                "variancia": round(variancia, 4),
                "erro_padrao": round(erro_padrao, 4),
                "t_critico_95": round(t_crit, 4),
                "margem_erro_95": round(margem_erro_95, 4),
                "ic95_inferior": round(ic95_inferior, 4),
                "ic95_superior": round(ic95_superior, 4),
                "cv_percentual": round(cv_percentual, 2),
                "mediana": round(float(serie.median()), 4),
                "q25": round(float(serie.quantile(0.25)), 4),
                "q75": round(float(serie.quantile(0.75)), 4),
                "minimo": round(float(serie.min()), 4),
                "maximo": round(float(serie.max()), 4),
                "shapiro_p_valor": round(p_shapiro, 5) if p_shapiro is not None else np.nan,
                "amostra_otima_recomendada": amostra_otima,
            })

    df_sumario = pd.DataFrame(linhas_sumario)
    caminho_csv_sumario = RESULTS_DIR / "escola_densidade_sumario_estatistico.csv"
    df_sumario.to_csv(caminho_csv_sumario, index=False, encoding="utf-8")
    print(f"Sumário estatístico inferencial exportado para: {caminho_csv_sumario}")
    return df_sumario


def executar_estudo_de_sementes(algoritmos: list[str], num_processos: int) -> pd.DataFrame:
    """Executa experimento comparativo entre regime de semente fixa vs sementes pseudo-aleatórias."""
    print("\n" + "=" * 85)
    print("  SUB-EXPERIMENTO: AVALIAÇÃO DO REGIME DE SEMENTES ALEATÓRIAS (N=160)")
    print("  Comparação: Semente Fixa Idêntica (seed=42) vs Sementes Pseudo-Aleatórias")
    print("=" * 85)

    cenario = "school_n160"
    n_reps = 30
    tarefas: list[tuple[str, str, int, int, str]] = []

    for algo in algoritmos:
        # Regime 1: Semente Fixa Idêntica
        for rep in range(n_reps):
            tarefas.append((cenario, algo, rep, 42, "Semente Fixa (seed=42)"))
        # Regime 2: Sementes Variáveis Controladas
        for rep in range(n_reps):
            sim_seed = 42 + rep * 1000 + 7
            tarefas.append((cenario, algo, rep, sim_seed, "Sementes Pseudo-Aleatórias"))

    linhas_estudo = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processos) as executor:
        futuros = {
            executor.submit(_executar_tarefa_simulacao, (t[0], t[1], t[2], t[3])): t
            for t in tarefas
        }
        for f, meta in futuros.items():
            res = f.result()
            res["regime_semente"] = meta[4]
            linhas_estudo.append(res)

    df_sementes = pd.DataFrame(linhas_estudo)
    caminho_csv_sem = RESULTS_DIR / "escola_densidade_estudo_sementes.csv"
    df_sementes.to_csv(caminho_csv_sem, index=False, encoding="utf-8")
    print(f"Dados do estudo de sementes salvos em: {caminho_csv_sem}")
    return df_sementes


def gerar_graficos_analiticos(
    df: pd.DataFrame,
    df_sumario: pd.DataFrame,
    algoritmos: list[str],
    df_sementes: pd.DataFrame | None = None,
) -> None:
    """Gera visualizações estatísticas em alta resolução com legendas em português."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    cores = {ALGORITMOS_DISPONIVEIS[k][0]: ALGORITMOS_DISPONIVEIS[k][2] for k in algoritmos}
    rotulos = [ALGORITMOS_DISPONIVEIS[k][0] for k in algoritmos]
    marcadores = {"Dijkstra": "D", "BEME": "s", "ECSSN": "^", "Bellman-Ford": "o"}

    n_valores = sorted(df["n_pedestres"].unique())

    # -------------------------------------------------------------------------
    # Gráfico 1: TTE (s) vs Densidade Populacional com IC 95% e Desvio Padrão
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    sub_tte = df_sumario[df_sumario["metrica"] == "tte_s"]

    for rotulo in rotulos:
        dados_algo = sub_tte[sub_tte["rotulo_algoritmo"] == rotulo].sort_values("n_pedestres")
        xs = dados_algo["n_pedestres"].values
        medias = dados_algo["media"].values
        stds = dados_algo["desvio_padrao"].values
        ic_inf = dados_algo["ic95_inferior"].values
        ic_sup = dados_algo["ic95_superior"].values
        cor = cores[rotulo]

        # Linha da Média com marcadores
        ax.plot(
            xs,
            medias,
            label=f"{rotulo} (Média)",
            color=cor,
            marker=marcadores.get(rotulo, "o"),
            linewidth=2.4,
            markersize=7,
        )
        # Faixa sombreada do Intervalo de Confiança de 95%
        ax.fill_between(
            xs,
            ic_inf,
            ic_sup,
            color=cor,
            alpha=0.22,
            label=f"IC 95% ({rotulo})",
        )
        # Barras de erro discretas para o Desvio Padrão (s)
        ax.errorbar(
            xs,
            medias,
            yerr=stds,
            fmt="none",
            ecolor=cor,
            elinewidth=1.0,
            capsize=4,
            alpha=0.6,
        )

    ax.set_title(
        "Tempo Total de Evacuação (TTE) sob Variação de Densidade Populacional\n"
        "(Ambiente Escola — Malha 42×50 m — Intervalo de Confiança 95% e Desvio Padrão)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Número de Pedestres no Edifício (N)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Tempo Total de Evacuação — TTE (segundos)", fontweight="bold", fontsize=11)
    ax.set_xticks(n_valores)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Algoritmo de Roteamento", loc="upper left", framealpha=0.9)
    fig.tight_layout()

    out_tte = PLOTS_DIR / "01_tte_vs_densidade_ic95.png"
    fig.savefig(out_tte, dpi=200)
    plt.close(fig)
    print(f"  Gráfico salvo: {out_tte}")

    # -------------------------------------------------------------------------
    # Gráfico 2: LMS (pedestres) vs Densidade Populacional com IC 95%
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    sub_lms = df_sumario[df_sumario["metrica"] == "lms_pedestres"]

    for rotulo in rotulos:
        dados_algo = sub_lms[sub_lms["rotulo_algoritmo"] == rotulo].sort_values("n_pedestres")
        xs = dados_algo["n_pedestres"].values
        medias = dados_algo["media"].values
        stds = dados_algo["desvio_padrao"].values
        ic_inf = dados_algo["ic95_inferior"].values
        ic_sup = dados_algo["ic95_superior"].values
        cor = cores[rotulo]

        ax.plot(
            xs,
            medias,
            label=f"{rotulo} (Média)",
            color=cor,
            marker=marcadores.get(rotulo, "o"),
            linewidth=2.4,
            markersize=7,
        )
        ax.fill_between(xs, ic_inf, ic_sup, color=cor, alpha=0.22, label=f"IC 95% ({rotulo})")
        ax.errorbar(xs, medias, yerr=stds, fmt="none", ecolor=cor, elinewidth=1.0, capsize=4, alpha=0.6)

    ax.set_title(
        "Lotação Máxima nas Saídas de Emergência (LMS) vs. População\n"
        "(Pico Instantâneo de Aglomeração nas Portas Leste e Oeste)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Número de Pedestres no Edifício (N)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Lotação Máxima nas Saídas — LMS (pedestres)", fontweight="bold", fontsize=11)
    ax.set_xticks(n_valores)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Algoritmo de Roteamento", loc="upper left", framealpha=0.9)
    fig.tight_layout()

    out_lms = PLOTS_DIR / "02_lms_vs_densidade_ic95.png"
    fig.savefig(out_lms, dpi=200)
    plt.close(fig)
    print(f"  Gráfico salvo: {out_lms}")

    # -------------------------------------------------------------------------
    # Gráfico 3: TTC (s) vs Densidade Populacional com IC 95%
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    sub_ttc = df_sumario[df_sumario["metrica"] == "ttc_cpu_s"]

    for rotulo in rotulos:
        dados_algo = sub_ttc[sub_ttc["rotulo_algoritmo"] == rotulo].sort_values("n_pedestres")
        xs = dados_algo["n_pedestres"].values
        medias = dados_algo["media"].values
        ic_inf = dados_algo["ic95_inferior"].values
        ic_sup = dados_algo["ic95_superior"].values
        cor = cores[rotulo]

        ax.plot(
            xs,
            medias,
            label=f"{rotulo} (Média)",
            color=cor,
            marker=marcadores.get(rotulo, "o"),
            linewidth=2.4,
            markersize=7,
        )
        ax.fill_between(xs, ic_inf, ic_sup, color=cor, alpha=0.22)

    ax.set_title(
        "Tempo Total de Execução Computacional (TTC da CPU) vs. População\n"
        "(Custo de Processamento Total por Simulação Completa)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Número de Pedestres no Edifício (N)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Tempo de Execução Computacional — TTC (segundos)", fontweight="bold", fontsize=11)
    ax.set_xticks(n_valores)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(title="Algoritmo de Roteamento", loc="upper left", framealpha=0.9)
    fig.tight_layout()

    out_ttc = PLOTS_DIR / "03_ttc_cpu_vs_densidade_ic95.png"
    fig.savefig(out_ttc, dpi=200)
    plt.close(fig)
    print(f"  Gráfico salvo: {out_ttc}")

    # -------------------------------------------------------------------------
    # Gráfico 4: Convergência da Margem de Erro vs Número de Repetições
    # -------------------------------------------------------------------------
    # Avalia analiticamente para o cenário padrão N=160
    fig, ax = plt.subplots(figsize=(10, 6))
    sub_160 = df[df["n_pedestres"] == 160]

    reps_range = np.arange(5, 101, 1)

    for rotulo in rotulos:
        serie_tte = sub_160[sub_160["rotulo_algoritmo"] == rotulo]["tte_s"]
        if len(serie_tte) > 1:
            s_estimado = float(serie_tte.std(ddof=1))
        else:
            s_estimado = 2.0  # fallback

        # Margem de erro ME = t_crit * (s / sqrt(n))
        curva_me = [
            stats.t.ppf(0.975, df=n - 1) * (s_estimado / math.sqrt(n)) for n in reps_range
        ]
        cor = cores[rotulo]
        ax.plot(
            reps_range,
            curva_me,
            label=f"{rotulo} (s = {s_estimado:.2f} s)",
            color=cor,
            linewidth=2.5,
        )

    ax.axvline(30, color="gray", linestyle=":", label="Limiar Central do Limite (N=30)")
    ax.axvline(50, color="red", linestyle="--", label="Amostragem Adotada (N=50)")
    ax.set_title(
        "Convergência da Margem de Erro a 95% do TTE em Função de N_rep\n"
        "(Comportamento Assintótico do Erro Amostral — Cenário Escola com 160 Pedestres)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Número de Repetições Independentes (N_rep)", fontweight="bold", fontsize=11)
    ax.set_ylabel("Margem de Erro a 95% — ME (segundos)", fontweight="bold", fontsize=11)
    ax.set_xlim(5, 100)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    out_me = PLOTS_DIR / "04_margem_de_erro_vs_repeticoes.png"
    fig.savefig(out_me, dpi=200)
    plt.close(fig)
    print(f"  Gráfico salvo: {out_me}")

    # -------------------------------------------------------------------------
    # Gráfico 5: Comparativo do Estudo de Regime de Sementes
    # -------------------------------------------------------------------------
    if df_sementes is not None and not df_sementes.empty:
        fig, (ax_box, ax_scatter) = plt.subplots(1, 2, figsize=(13, 5))

        sns.boxplot(
            data=df_sementes,
            x="rotulo_algoritmo",
            y="tte_s",
            hue="regime_semente",
            palette={"Semente Fixa (seed=42)": "#4C72B0", "Sementes Pseudo-Aleatórias": "#E07A5F"},
            ax=ax_box,
            width=0.55,
        )
        ax_box.set_title("Dispersão do TTE por Regime de Semente\n(Boxplot)", fontsize=11, fontweight="bold")
        ax_box.set_xlabel("Algoritmo", fontweight="bold")
        ax_box.set_ylabel("Tempo Total de Evacuação — TTE (s)", fontweight="bold")
        ax_box.legend(title="Regime de Semente")

        sns.stripplot(
            data=df_sementes,
            x="rotulo_algoritmo",
            y="tte_s",
            hue="regime_semente",
            dodge=True,
            jitter=0.2,
            size=6,
            palette={"Semente Fixa (seed=42)": "#4C72B0", "Sementes Pseudo-Aleatórias": "#E07A5F"},
            ax=ax_scatter,
            alpha=0.75,
        )
        ax_scatter.set_title("Observações Individuais (Amostras)\n(Evidencia s=0 na Semente Fixa)", fontsize=11, fontweight="bold")
        ax_scatter.set_xlabel("Algoritmo", fontweight="bold")
        ax_scatter.set_ylabel("Tempo Total de Evacuação — TTE (s)", fontweight="bold")
        ax_scatter.legend(title="Regime de Semente")

        fig.suptitle(
            "Impacto Metodológico do Uso de Sementes Aleatórias (Escola — 160 Pedestres)\n"
            "Demonstração do Falso Determinismo (Semente Repetida) vs. Variabilidade Real Amostrada",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        out_sem = PLOTS_DIR / "05_estudo_regime_sementes.png"
        fig.savefig(out_sem, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  Gráfico salvo: {out_sem}")

    # -------------------------------------------------------------------------
    # Gráfico 6: Painel 3x3 de Boxplots por Faixa de Densidade
    # -------------------------------------------------------------------------
    densidades_selecionadas = [100, 160, 300]
    nomes_faixas = {100: "Baixa (N=100)", 160: "Moderada (N=160)", 300: "Saturação (N=300)"}

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharey="row")
    metricas_painel = [
        ("tte_s", "TTE (segundos)"),
        ("lms_pedestres", "LMS (pedestres)"),
        ("ttc_cpu_s", "TTC CPU (segundos)"),
    ]

    for col_idx, n_p in enumerate(densidades_selecionadas):
        sub_faixa = df[df["n_pedestres"] == n_p]
        for row_idx, (col_m, rotulo_m) in enumerate(metricas_painel):
            ax = axes[row_idx, col_idx]
            sns.boxplot(
                data=sub_faixa,
                x="rotulo_algoritmo",
                y=col_m,
                order=rotulos,
                hue="rotulo_algoritmo",
                legend=False,
                palette=cores,
                ax=ax,
                width=0.45,
                boxprops=dict(alpha=0.85),
            )
            sns.stripplot(
                data=sub_faixa,
                x="rotulo_algoritmo",
                y=col_m,
                order=rotulos,
                color="black",
                alpha=0.25,
                jitter=0.15,
                size=4,
                ax=ax,
            )
            if row_idx == 0:
                ax.set_title(f"Densidade {nomes_faixas[n_p]}", fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(rotulo_m, fontweight="bold")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("")

    fig.suptitle(
        "Distribuições Estatísticas das Métricas nas Faixas de Densidade Baixa, Moderada e Saturação\n"
        "(Boxplots com Jitter das Amostras Individuais)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out_box = PLOTS_DIR / "06_distribuicao_densidades_boxplots.png"
    fig.savefig(out_box, dpi=200)
    plt.close(fig)
    print(f"  Gráfico salvo: {out_box}")


def exibir_tabela_resumo_console(df_sumario: pd.DataFrame) -> None:
    """Imprime tabela resumo legível no terminal para conferência imediata."""
    print("\n" + "=" * 105)
    print("  RESUMO ESTATÍSTICO CONSOLIDADO: MÉDIA ± DESVIO PADRÃO e INTERVALO DE CONFIANÇA 95%")
    print("=" * 105)
    cabecalho = (
        f"{'Cenário':12s} | {'N':4s} | {'Algoritmo':10s} | "
        f"{'TTE Médio ± s (s)':18s} | {'IC 95% TTE (s)':16s} | "
        f"{'LMS Média ± s':15s} | {'TTC CPU (s)':12s}"
    )
    print(cabecalho)
    print("-" * 105)

    sub_tte = df_sumario[df_sumario["metrica"] == "tte_s"].set_index(["cenario_id", "rotulo_algoritmo"])
    sub_lms = df_sumario[df_sumario["metrica"] == "lms_pedestres"].set_index(["cenario_id", "rotulo_algoritmo"])
    sub_ttc = df_sumario[df_sumario["metrica"] == "ttc_cpu_s"].set_index(["cenario_id", "rotulo_algoritmo"])

    cenarios_ordenados = sorted(
        df_sumario["cenario_id"].unique(),
        key=lambda c: int(re.search(r"_n(\d+)$", c).group(1)),
    )
    algos_ordenados = df_sumario["rotulo_algoritmo"].unique()

    for cid in cenarios_ordenados:
        n_val = int(re.search(r"_n(\d+)$", cid).group(1))
        for algo in algos_ordenados:
            chave = (cid, algo)
            if chave in sub_tte.index and chave in sub_lms.index and chave in sub_ttc.index:
                r_tte = sub_tte.loc[chave]
                r_lms = sub_lms.loc[chave]
                r_ttc = sub_ttc.loc[chave]

                str_tte = f"{r_tte['media']:5.1f} ± {r_tte['desvio_padrao']:3.2f}"
                str_ic = f"[{r_tte['ic95_inferior']:5.1f}, {r_tte['ic95_superior']:5.1f}]"
                str_lms = f"{r_lms['media']:4.1f} ± {r_lms['desvio_padrao']:3.2f}"
                str_ttc = f"{r_ttc['media']:6.3f}s"

                print(
                    f"{cid:12s} | {n_val:4d} | {algo:10s} | {str_tte:18s} | {str_ic:16s} | "
                    f"{str_lms:15s} | {str_ttc:12s}"
                )
        print("-" * 105)


def realizar_testes_de_hipotese(df: pd.DataFrame) -> None:
    """Executa testes de Kruskal-Wallis e ANOVA para avaliar significância estatística."""
    print("\n" + "=" * 85)
    print("  TESTES DE HIPÓTESE ESTATÍSTICA: INFLUÊNCIA DA DENSIDADE E DO ALGORITMO")
    print("=" * 85)
    algos = df["rotulo_algoritmo"].unique()

    for metrica, nome_metrica in [
        ("tte_s", "Tempo Total de Evacuação (TTE)"),
        ("lms_pedestres", "Lotação Máxima nas Saídas (LMS)"),
        ("ttc_cpu_s", "Tempo de Execução da CPU (TTC)"),
    ]:
        amostras_por_algo = [df[df["rotulo_algoritmo"] == a][metrica].values for a in algos]
        kw_stat, kw_p = stats.kruskal(*amostras_por_algo)
        f_stat, f_p = stats.f_oneway(*amostras_por_algo)

        print(f"\n  Métrica: {nome_metrica}")
        print(f"    Kruskal-Wallis: H = {kw_stat:8.2f} (p-valor = {kw_p:.3e})")
        print(f"    ANOVA 1-Way:    F = {f_stat:8.2f} (p-valor = {f_p:.3e})")
        if kw_p < 0.05:
            print(f"    -> Conclusão: Diferença estatisticamente significante entre algoritmos (p < 0.05).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulação do Ambiente Escola com Variação de Densidade Populacional"
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=50,
        help="Número de repetições estocásticas por combinação de cenário e algoritmo (padrão: 50)",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default="dijkstra,beme,ecssn",
        help="Lista de algoritmos separados por vírgula (opções: dijkstra, beme, ecssn, bellman_ford)",
    )
    parser.add_argument(
        "--densities",
        type=str,
        default=None,
        help="Lista de cenários separados por vírgula (padrão: school_n100 até school_n300)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de processos paralelos (padrão: número de núcleos de CPU disponíveis)",
    )
    parser.add_argument(
        "--seed-study",
        action="store_true",
        default=True,
        help="Executa o sub-experimento comparativo de sementes (padrão: True)",
    )

    args = parser.parse_args()

    algos = [a.strip() for a in args.algorithms.split(",") if a.strip() in ALGORITMOS_DISPONIVEIS]
    if not algos:
        raise ValueError(f"Nenhum algoritmo válido fornecido. Opções: {list(ALGORITMOS_DISPONIVEIS.keys())}")

    if args.densities:
        cenarios = [c.strip() for c in args.densities.split(",") if c.strip()]
    else:
        cenarios = CENARIOS_ESCOLA_PADRAO

    workers = args.workers or min(12, os.cpu_count() or 4)

    # 1. Executa o experimento principal de densidade
    df, raw_results = executar_experimento_densidade(
        cenarios=cenarios,
        algoritmos=algos,
        num_repeticoes=args.repetitions,
        num_processos=workers,
    )

    # 2. Calcula as estatísticas inferenciais (IC 95%, ME, SE, s, CV)
    df_sumario = calcular_estatisticas_inferenciais(df)

    # 3. Sub-experimento de estudo de sementes (se ativado)
    df_sementes = None
    if args.seed_study:
        df_sementes = executar_estudo_de_sementes(algoritmos=algos, num_processos=workers)

    # 4. Gera gráficos analíticos em alta resolução com legendas em português
    print("\nGerando gráficos estatísticos analíticos com legendas e siglas em português...")
    gerar_graficos_analiticos(df, df_sumario, algoritmos=algos, df_sementes=df_sementes)

    # 5. Exibe tabela consolidada no console e testes de hipótese
    exibir_tabela_resumo_console(df_sumario)
    realizar_testes_de_hipotese(df)

    print("\n" + "=" * 85)
    print("  Experimento concluído com sucesso!")
    print(f"  CSVs salvos em:     {RESULTS_DIR}")
    print(f"  Gráficos salvos em: {PLOTS_DIR}")
    print("=" * 85)


if __name__ == "__main__":
    main()
