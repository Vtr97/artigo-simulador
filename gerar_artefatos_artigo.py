#!/usr/bin/env python3
"""Gera tabelas consolidadas (CSV, LaTeX, Markdown) e figuras prontas para publicação

(PNG 300 DPI e PDF vetorial) para o artigo científico a partir dos dados brutos
das 1.650 simulações no ambiente escola.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "src" / "results"
ARTIGO_DIR = RESULTS_DIR / "artigo"
ARTIGO_DIR.mkdir(parents=True, exist_ok=True)

CSV_BRUTO = RESULTS_DIR / "escola_densidade_dados_brutos.csv"

CORES_ALGO = {
    "Dijkstra": "#8172B3",   # Roxo suave
    "ECSSN": "#2CA02C",      # Verde consistente
    "BEME": "#D95F02",       # Laranja/terracota
}
MARCADORES = {"Dijkstra": "D", "ECSSN": "^", "BEME": "s"}
ORDEM_ALGOS = ["Dijkstra", "ECSSN", "BEME"]


def processar_estatisticas(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula médias, desvios padrão e intervalos de confiança (95%)."""
    linhas_long = []
    linhas_resumo = []

    cenarios_ord = sorted(df["cenario_id"].unique(), key=lambda c: int(c.split("_n")[1]))

    for cenario in cenarios_ord:
        sub_c = df[df["cenario_id"] == cenario]
        n_ped = int(sub_c["n_pedestres"].iloc[0])

        for algo in ORDEM_ALGOS:
            sub = sub_c[sub_c["rotulo_algoritmo"] == algo]
            n_obs = len(sub)
            if n_obs == 0:
                continue

            t_crit = stats.t.ppf(0.975, df=n_obs - 1) if n_obs > 1 else 1.96

            # TTE (s)
            s_tte = sub["tte_s"].astype(float)
            m_tte, std_tte = float(s_tte.mean()), float(s_tte.std(ddof=1))
            me_tte = t_crit * (std_tte / math.sqrt(n_obs))
            inf_tte, sup_tte = m_tte - me_tte, m_tte + me_tte

            # LMS (pedestres)
            s_lms = sub["lms_pedestres"].astype(float)
            m_lms, std_lms = float(s_lms.mean()), float(s_lms.std(ddof=1))
            me_lms = t_crit * (std_lms / math.sqrt(n_obs))
            inf_lms, sup_lms = m_lms - me_lms, m_lms + me_lms

            # TTC CPU (s)
            s_ttc = sub["ttc_cpu_s"].astype(float)
            m_ttc, std_ttc = float(s_ttc.mean()), float(s_ttc.std(ddof=1))
            me_ttc = t_crit * (std_ttc / math.sqrt(n_obs))
            inf_ttc, sup_ttc = m_ttc - me_ttc, m_ttc + me_ttc

            # Linha consolidada por métrica
            linhas_long.extend([
                {
                    "cenario_id": cenario,
                    "n_pedestres": n_ped,
                    "algoritmo": algo,
                    "metrica": "tte_s",
                    "nome_metrica": "Tempo Total de Evacuação (s)",
                    "media": m_tte,
                    "desvio": std_tte,
                    "margem_erro_95": me_tte,
                    "ic95_inf": inf_tte,
                    "ic95_sup": sup_tte,
                },
                {
                    "cenario_id": cenario,
                    "n_pedestres": n_ped,
                    "algoritmo": algo,
                    "metrica": "lms_pedestres",
                    "nome_metrica": "Lotação Máxima nas Saídas (pedestres)",
                    "media": m_lms,
                    "desvio": std_lms,
                    "margem_erro_95": me_lms,
                    "ic95_inf": inf_lms,
                    "ic95_sup": sup_lms,
                },
                {
                    "cenario_id": cenario,
                    "n_pedestres": n_ped,
                    "algoritmo": algo,
                    "metrica": "ttc_cpu_s",
                    "nome_metrica": "Tempo Total de CPU (s)",
                    "media": m_ttc,
                    "desvio": std_ttc,
                    "margem_erro_95": me_ttc,
                    "ic95_inf": inf_ttc,
                    "ic95_sup": sup_ttc,
                },
            ])

            # Linha formato wide para tabelas do artigo
            linhas_resumo.append({
                "Cenario": cenario,
                "N_Pedestres": n_ped,
                "Algoritmo": algo,
                "TTE_Media_Desvio": f"{m_tte:.1f} ± {std_tte:.2f}",
                "TTE_IC95": f"[{inf_tte:.1f}; {sup_tte:.1f}]",
                "LMS_Media_Desvio": f"{m_lms:.1f} ± {std_lms:.2f}",
                "LMS_IC95": f"[{inf_lms:.1f}; {sup_lms:.1f}]",
                "TTC_CPU_Media_Desvio": f"{m_ttc:.3f} ± {std_ttc:.3f}",
                "TTC_CPU_IC95": f"[{inf_ttc:.3f}; {sup_ttc:.3f}]",
                # Valores numéricos brutos
                "TTE_Media": round(m_tte, 3),
                "TTE_Desvio": round(std_tte, 3),
                "TTE_ME": round(me_tte, 3),
                "TTE_IC95_Inf": round(inf_tte, 3),
                "TTE_IC95_Sup": round(sup_tte, 3),
                "LMS_Media": round(m_lms, 3),
                "LMS_Desvio": round(std_lms, 3),
                "LMS_ME": round(me_lms, 3),
                "LMS_IC95_Inf": round(inf_lms, 3),
                "LMS_IC95_Sup": round(sup_lms, 3),
                "TTC_Media": round(m_ttc, 4),
                "TTC_Desvio": round(std_ttc, 4),
                "TTC_ME": round(me_ttc, 4),
                "TTC_IC95_Inf": round(inf_ttc, 4),
                "TTC_IC95_Sup": round(sup_ttc, 4),
            })

    df_long = pd.DataFrame(linhas_long)
    df_resumo = pd.DataFrame(linhas_resumo)
    return df_long, df_resumo


def exportar_tabelas(df_resumo: pd.DataFrame) -> None:
    """Gera CSV, Markdown e código LaTeX da tabela consolidada."""
    # 1. CSV Consolidado
    csv_out = ARTIGO_DIR / "tabela_artigo_consolidada.csv"
    df_resumo.to_csv(csv_out, index=False, encoding="utf-8")
    print(f"Tabela CSV consolidada salva em: {csv_out}")

    # 2. Markdown
    md_out = ARTIGO_DIR / "tabela_artigo.md"
    colunas_visuais = [
        "N_Pedestres", "Algoritmo", "TTE_Media_Desvio", "TTE_IC95",
        "LMS_Media_Desvio", "LMS_IC95", "TTC_CPU_Media_Desvio"
    ]
    sub_vis = df_resumo[colunas_visuais].copy()
    sub_vis.columns = [
        "N (Pedestres)", "Algoritmo", "TTE Médio ± s (s)", "IC 95% TTE (s)",
        "LMS Média ± s (ped)", "IC 95% LMS (ped)", "TTC CPU Médio ± s (s)"
    ]

    with md_out.open("w", encoding="utf-8") as fh:
        fh.write("# Tabela de Desempenho Experimental para o Artigo\n\n")
        fh.write("*Valores expressos como Média ± Desvio Padrão ($s$) e Intervalo de Confiança a 95% ($IC_{95\\%}$) para $N_{\\text{rep}} = 50$ repetições independentes.*\n\n")
        
        headers = list(sub_vis.columns)
        fh.write("| " + " | ".join(headers) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for _, r in sub_vis.iterrows():
            fh.write("| " + " | ".join(str(r[c]) for c in headers) + " |\n")
        fh.write("\n")
    print(f"Tabela Markdown salva em: {md_out}")

    # 3. Código LaTeX com booktabs
    tex_out = ARTIGO_DIR / "tabela_artigo.tex"
    with tex_out.open("w", encoding="utf-8") as fh:
        fh.write("% Tabela formatada para o artigo (Requer \\usepackage{booktabs})\n")
        fh.write("\\begin{table*}[t]\n")
        fh.write("  \\centering\n")
        fh.write("  \\small\n")
        fh.write("  \\caption{Desempenho comparativo de evacuação no Cenário 1 sob diferentes densidades populacionais (Média $\\pm$ Desvio Padrão e Intervalo de Confiança a 95\\%, $N_{\\text{rep}} = 50$).}\n")
        fh.write("  \\label{tab:resultados_escola_densidade}\n")
        fh.write("  \\begin{tabular}{ccccccc}\n")
        fh.write("    \\toprule\n")
        fh.write("    \\textbf{População ($N$)} & \\textbf{Algoritmo} & \\textbf{TTE (s)} & \\textbf{IC 95\\% TTE (s)} & \\textbf{LMS (ped)} & \\textbf{IC 95\\% LMS (ped)} & \\textbf{TTC CPU (s)} \\\\\n")
        fh.write("    \\midrule\n")

        ped_anterior = None
        for _, row in df_resumo.iterrows():
            n_p = row["N_Pedestres"]
            if ped_anterior is not None and n_p != ped_anterior:
                fh.write("    \\midrule\n")
            ped_anterior = n_p

            algo_str = f"\\textbf{{{row['Algoritmo']}}}" if row["Algoritmo"] == "Dijkstra" else row["Algoritmo"]
            fh.write(
                f"    {n_p} & {algo_str} & ${row['TTE_Media_Desvio']}$ & ${row['TTE_IC95']}$ & "
                f"${row['LMS_Media_Desvio']}$ & ${row['LMS_IC95']}$ & ${row['TTC_CPU_Media_Desvio']}$ \\\\\n"
            )

        fh.write("    \\bottomrule\n")
        fh.write("  \\end{tabular}\n")
        fh.write("\\end{table*}\n")
    print(f"Snippet LaTeX salvo em: {tex_out}")


def gerar_graficos_publicacao(df_long: pd.DataFrame) -> None:
    """Gera figuras prontas para publicação (300 DPI PNG e PDF vetorial)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10.5,
        "figure.titlesize": 14,
    })

    densidades = sorted(df_long["n_pedestres"].unique())

    figuras = [
        (
            "tte_s",
            "Tempo Total de Evacuação (s)",
            "fig1_tte_vs_densidade_ic95",
            "Tempo Total de Evacuação (TTE) vs. Densidade Populacional",
            "TTE (segundos)",
        ),
        (
            "lms_pedestres",
            "Lotação Máxima nas Saídas (pedestres)",
            "fig2_lms_vs_densidade_ic95",
            "Lotação Máxima nas Saídas (LMS) vs. Densidade Populacional",
            "LMS (pedestres)",
        ),
        (
            "ttc_cpu_s",
            "Tempo Total de CPU (s)",
            "fig3_ttc_cpu_vs_densidade_ic95",
            "Tempo Total de CPU vs. Densidade Populacional",
            "Tempo Total de CPU (segundos)",
        ),
    ]

    for cod_m, _, prefixo_arq, titulo_graf, rotulo_y in figuras:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        sub_m = df_long[df_long["metrica"] == cod_m]

        for algo in ORDEM_ALGOS:
            dados_a = sub_m[sub_m["algoritmo"] == algo].sort_values("n_pedestres")
            xs = dados_a["n_pedestres"].values
            medias = dados_a["media"].values
            inf = dados_a["ic95_inf"].values
            sup = dados_a["ic95_sup"].values
            cor = CORES_ALGO[algo]
            marcador = MARCADORES[algo]

            # Curva da média
            ax.plot(
                xs, medias,
                label=algo,
                color=cor,
                marker=marcador,
                linewidth=2.2,
                markersize=6.5,
            )
            # Faixa sombreada do IC 95% (sem legenda conforme solicitado)
            ax.fill_between(
                xs, inf, sup,
                color=cor,
                alpha=0.18,
            )

        ax.set_title(f"{titulo_graf}\n(Cenário 1 — Intervalo de Confiança de 95%, N=50)", fontweight="bold", pad=10)
        ax.set_xlabel("Número de Pedestres no Edifício (N)", fontweight="bold")
        ax.set_ylabel(rotulo_y, fontweight="bold")
        ax.set_xticks(densidades)
        ax.grid(True, linestyle="--", alpha=0.55)
        ax.legend(title="Algoritmo", loc="upper left", framealpha=0.92, facecolor="white")
        fig.tight_layout()

        # Salva em PNG 300 DPI e PDF vetorial
        png_path = ARTIGO_DIR / f"{prefixo_arq}.png"
        pdf_path = ARTIGO_DIR / f"{prefixo_arq}.pdf"
        fig.savefig(png_path, dpi=300)
        fig.savefig(pdf_path)
        plt.close(fig)
        print(f"Figura gerada: {png_path} e {pdf_path}")


def main() -> None:
    if not CSV_BRUTO.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {CSV_BRUTO}")

    print("Carregando dados das 1.650 simulações...")
    df = pd.read_csv(CSV_BRUTO)

    print("Calculando médias, desvios e intervalos de confiança (95%)...")
    df_long, df_resumo = processar_estatisticas(df)

    print("Exportando tabelas para o artigo (CSV, Markdown, LaTeX)...")
    exportar_tabelas(df_resumo)

    print("Gerando figuras de alta resolução (300 DPI PNG e PDF vetorial)...")
    gerar_graficos_publicacao(df_long)

    print("\nTodos os artefatos para o artigo foram gerados com sucesso em:", ARTIGO_DIR)


if __name__ == "__main__":
    main()
