#!/usr/bin/env bash
# run_h_large_100_nagents.sh
# Benchmark de escalabilidade: cenários h_large_100_nagents (100×100)
# com 200, 400, 800, 1600 e 3200 agentes — layouts even e ne.
#
# Etapas:
#   1. Imagens do estado inicial
#   2. Simulação + exportação CSV + trajetórias (30 execuções: 10 × 3 algoritmos)
#   3. Extração do CSV isolado + gráficos comparativos
#
# Uso:  bash run_h_large_100_nagents.sh
# Dados : src/results/h_large_100_nagents_benchmark.csv
# Plots : src/results/plots/h_large_100/

set -euo pipefail

PYTHON=".venv/bin/python"
SCENARIOS_DIR="src/config/scenarios"
INITIAL_OUT="src/results/plots/h_large_100/initial"
PATHS_OUT="src/results/plots/h_large_100/paths"
H100_CSV="src/results/h_large_100_nagents_benchmark.csv"
MASTER_CSV="src/results/benchmark.csv"
ALGORITHMS=("bellman_ford" "beme" "ecssn")
NAGENTS=(200 400 800 1600 3200)

SCENARIOS=()
for n in "${NAGENTS[@]}"; do
    SCENARIOS+=("h_large_100_even_n${n}" "h_large_100_ne_n${n}")
done

mkdir -p "$INITIAL_OUT" "$PATHS_OUT" "$(dirname "$H100_CSV")"

# ── 1. Estado inicial ──────────────────────────────────────────────────────
echo "================================================================"
echo "  1/3  Estado INICIAL dos ${#SCENARIOS[@]} cenários"
echo "================================================================"
for scenario in "${SCENARIOS[@]}"; do
    echo ""
    echo "--- Inicial: $scenario ---"
    $PYTHON src/main.py plot-initial \
        "$SCENARIOS_DIR/${scenario}.yaml" \
        --output-dir "$INITIAL_OUT"
done

# ── 2. Benchmark: simulação + CSV + trajetórias ───────────────────────────
echo ""
echo "================================================================"
echo "  2/3  Benchmark: ${#SCENARIOS[@]} cenários × ${#ALGORITHMS[@]} algoritmos = $((${#SCENARIOS[@]} * ${#ALGORITHMS[@]})) execuções"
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

# ── 3. CSV isolado + gráficos comparativos ────────────────────────────────
echo ""
echo "================================================================"
echo "  3/3  Extraindo CSV h_large_100_nagents e gerando gráficos"
echo "================================================================"

$PYTHON - <<'PYEOF'
import csv, sys
from pathlib import Path

master = Path("src/results/benchmark.csv")
out    = Path("src/results/h_large_100_nagents_benchmark.csv")

if not master.exists():
    print("benchmark.csv não encontrado.", file=sys.stderr)
    sys.exit(1)

FIELDNAMES = [
    "scenario_id", "group", "algorithm", "seed", "tet", "mce", "aps",
    "avg_path_risk", "exec_time_total_s", "exec_time_mean_s", "finalized",
]
n_fields = len(FIELDNAMES)

seen: dict[tuple, dict] = {}
with master.open(newline="") as fh:
    for raw in fh:
        line = raw.strip()
        if not line.startswith("h_large_100"):
            continue
        parts = line.split(",")
        if len(parts) != n_fields:
            continue
        row = dict(zip(FIELDNAMES, parts))
        key = (row["scenario_id"], row["algorithm"])
        seen[key] = row

with out.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
    writer.writeheader()
    writer.writerows(seen.values())

print(f"  h_large_100_nagents_benchmark.csv: {len(seen)} linhas → {out}")
PYEOF

$PYTHON src/main.py plot --csv "$H100_CSV"

echo ""
echo "================================================================"
echo "  Concluído!"
echo "  Dados CSV      : $H100_CSV"
echo "  Iniciais       : $INITIAL_OUT"
echo "  Trajetórias    : $PATHS_OUT"
echo "  Comparativos   : src/results/plots/"
echo "================================================================"
