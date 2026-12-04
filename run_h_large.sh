#!/usr/bin/env bash
# run_h_large.sh
# Executa todos os cenários h_large, exporta dados CSV e gera todos os plots:
#   1. Imagens do estado inicial (plot-initial)
#   2. Simulação + exportação CSV + trajetórias finais (run --plot-paths)
#   3. Gráficos comparativos por métrica (plot)
#
# Uso:  bash run_h_large.sh
# Saída de dados : src/results/h_large_benchmark.csv
# Saída de plots : src/results/plots/h_large/

set -euo pipefail

PYTHON=".venv/bin/python"
SCENARIOS_DIR="src/config/scenarios"
INITIAL_OUT="src/results/plots/h_large/initial"
PATHS_OUT="src/results/plots/h_large/paths"
H_LARGE_CSV="src/results/h_large_benchmark.csv"
ALGORITHMS=("bellman_ford" "beme" "ecssn")

SCENARIOS=(
    h_large_even_v1
    h_large_even_v2
    h_large_even_v3
    h_large_even_v4
    h_large_ne_v1
    h_large_ne_v2
    h_large_ne_v3
    h_large_ne_v4
)

mkdir -p "$INITIAL_OUT" "$PATHS_OUT" "$(dirname "$H_LARGE_CSV")"

# Marca o número de linhas atuais no benchmark.csv antes das novas execuções
MASTER_CSV="src/results/benchmark.csv"
LINES_BEFORE=0
[[ -f "$MASTER_CSV" ]] && LINES_BEFORE=$(wc -l < "$MASTER_CSV")

# ── 1. Estado inicial ──────────────────────────────────────────────────────
echo "================================================================"
echo "  1/3  Estado INICIAL dos 8 cenários"
echo "================================================================"
for scenario in "${SCENARIOS[@]}"; do
    echo ""
    echo "--- Inicial: $scenario ---"
    $PYTHON src/main.py plot-initial \
        "$SCENARIOS_DIR/${scenario}.yaml" \
        --output-dir "$INITIAL_OUT"
done

# ── 2. Simulação + CSV + trajetórias ──────────────────────────────────────
echo ""
echo "================================================================"
echo "  2/3  Simulação + exportação CSV + trajetórias finais"
echo "  (8 cenários × 3 algoritmos = 24 execuções)"
echo "================================================================"
for scenario in "${SCENARIOS[@]}"; do
    for algo in "${ALGORITHMS[@]}"; do
        echo ""
        echo "--- $scenario / $algo ---"
        $PYTHON src/main.py run \
            "$SCENARIOS_DIR/${scenario}.yaml" \
            -a "$algo" \
            --plot-paths \
            --plot-output-dir "$PATHS_OUT"
    done
done

# ── 3. Extrai CSV isolado para h_large e gera gráficos comparativos ──────
echo ""
echo "================================================================"
echo "  3/3  Extraindo CSV h_large e gerando gráficos comparativos"
echo "================================================================"

$PYTHON - <<'PYEOF'
import csv, sys
from pathlib import Path

master = Path("src/results/benchmark.csv")
out    = Path("src/results/h_large_benchmark.csv")

if not master.exists():
    print("benchmark.csv não encontrado.", file=sys.stderr)
    sys.exit(1)

FIELDNAMES = [
    "scenario_id", "group", "algorithm", "seed", "tet", "mce", "aps",
    "avg_path_risk", "exec_time_total_s", "exec_time_mean_s", "finalized",
]
n_fields = len(FIELDNAMES)

# O benchmark.csv pode misturar linhas antigas (sep=;) com novas (sep=,).
# Lê linha a linha: aceita apenas linhas iniciadas por "h_large" e com n_fields
# campos separados por vírgula (formato do exporter atual).
seen: dict[tuple, dict] = {}
with master.open(newline="") as fh:
    for raw in fh:
        line = raw.strip()
        if not line.startswith("h_large"):
            continue
        parts = line.split(",")
        if len(parts) != n_fields:
            continue
        row = dict(zip(FIELDNAMES, parts))
        key = (row["scenario_id"], row["algorithm"])
        seen[key] = row  # mantém a última execução em caso de duplicatas

with out.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
    writer.writeheader()
    writer.writerows(seen.values())

print(f"  h_large_benchmark.csv: {len(seen)} linhas → {out}")
PYEOF

$PYTHON src/main.py plot --csv "$H_LARGE_CSV"

echo ""
echo "================================================================"
echo "  Concluído!"
echo "  Dados CSV      : $H_LARGE_CSV"
echo "  Iniciais       : $INITIAL_OUT"
echo "  Trajetórias    : $PATHS_OUT"
echo "  Comparativos   : src/results/plots/"
echo "================================================================"
