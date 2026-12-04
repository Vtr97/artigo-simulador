#!/usr/bin/env bash
# run_h_large_groups.sh
# Benchmark dos 8 grupos h_large_* em 100x100 com variação de agentes.
#
# Etapas:
#   1/3  Imagens do estado inicial (32 cenários)
#   2/3  Simulações + exportação CSV (96 runs: 32 × 3 algoritmos)
#   3/3  Para cada grupo: extração CSV isolado + gráficos comparativos
#
# Uso:
#   bash run_h_large_groups.sh                   # tudo
#   bash run_h_large_groups.sh --skip-initial    # pula etapa 1
#   bash run_h_large_groups.sh --skip-sim        # pula etapa 2
#
# Saída:
#   Iniciais    : src/results/plots/h_large_groups/initial/
#   CSVs        : src/results/{layout}_benchmark.csv
#   Gráficos    : src/results/plots/group_{layout}_{metric}.png

set -euo pipefail

PYTHON=".venv/bin/python"
SCENARIOS_DIR="src/config/scenarios"
INITIAL_OUT="src/results/plots/h_large_groups/initial"
RESULTS_DIR="src/results"
ALGORITHMS=("bellman_ford" "beme" "ecssn")
NAGENTS=(200 400 800 1600)

H_LARGE_LAYOUTS=(
    h_large_even_v1
    h_large_even_v2
    h_large_even_v3
    h_large_even_v4
    h_large_ne_v1
    h_large_ne_v2
    h_large_ne_v3
    h_large_ne_v4
)

SCENARIOS=()
for layout in "${H_LARGE_LAYOUTS[@]}"; do
    for n in "${NAGENTS[@]}"; do
        SCENARIOS+=("${layout}_n${n}")
    done
done

SKIP_INITIAL=false
SKIP_SIM=false
for arg in "$@"; do
    [[ "$arg" == "--skip-initial" ]] && SKIP_INITIAL=true
    [[ "$arg" == "--skip-sim"     ]] && SKIP_SIM=true
done

mkdir -p "$INITIAL_OUT" "$RESULTS_DIR"

TOTAL_RUNS=$(( ${#SCENARIOS[@]} * ${#ALGORITHMS[@]} ))

# ── 1. Estado inicial ──────────────────────────────────────────────────────
if [[ "$SKIP_INITIAL" == false ]]; then
    echo "================================================================"
    echo "  1/3  Estado INICIAL — ${#SCENARIOS[@]} cenários"
    echo "================================================================"
    for scenario in "${SCENARIOS[@]}"; do
        echo ""
        echo "--- Inicial: $scenario ---"
        $PYTHON src/main.py plot-initial \
            "$SCENARIOS_DIR/${scenario}.yaml" \
            --output-dir "$INITIAL_OUT"
    done
else
    echo "[SKIP] Etapa 1/3 (--skip-initial)"
fi

# ── 2. Simulações + CSV ────────────────────────────────────────────────────
if [[ "$SKIP_SIM" == false ]]; then
    echo ""
    echo "================================================================"
    echo "  2/3  Simulações — ${#SCENARIOS[@]} cenários × ${#ALGORITHMS[@]} algoritmos = ${TOTAL_RUNS} runs"
    echo "================================================================"
    run=0
    for scenario in "${SCENARIOS[@]}"; do
        for algo in "${ALGORITHMS[@]}"; do
            run=$(( run + 1 ))
            echo ""
            echo "--- [${run}/${TOTAL_RUNS}] $scenario / $algo ---"
            $PYTHON src/main.py run \
                "$SCENARIOS_DIR/${scenario}.yaml" \
                -a "$algo"
        done
    done
else
    echo "[SKIP] Etapa 2/3 (--skip-sim)"
fi

# ── 3. CSV por grupo + gráficos ───────────────────────────────────────────
echo ""
echo "================================================================"
echo "  3/3  CSV por grupo + gráficos (${#H_LARGE_LAYOUTS[@]} grupos)"
echo "================================================================"

MASTER_CSV="$RESULTS_DIR/benchmark.csv"
FIELDNAMES="scenario_id,group,algorithm,seed,tet,mce,aps,avg_path_risk,exec_time_total_s,exec_time_mean_s,finalized"
N_FIELDS=11

for layout in "${H_LARGE_LAYOUTS[@]}"; do
    echo ""
    echo "--- Grupo: $layout ---"
    GROUP_CSV="$RESULTS_DIR/${layout}_benchmark.csv"

    $PYTHON - "$layout" "$GROUP_CSV" "$MASTER_CSV" "$N_FIELDS" <<'PYEOF'
import csv, sys
from pathlib import Path

group      = sys.argv[1]
out_path   = Path(sys.argv[2])
master     = Path(sys.argv[3])
n_fields   = int(sys.argv[4])
prefix     = group + "_n"

FIELDNAMES = [
    "scenario_id", "group", "algorithm", "seed", "tet", "mce", "aps",
    "avg_path_risk", "exec_time_total_s", "exec_time_mean_s", "finalized",
]

if not master.exists():
    print(f"  [WARN] {master} não encontrado.", file=sys.stderr)
    sys.exit(0)

seen: dict[tuple, dict] = {}
with master.open(newline="") as fh:
    for raw in fh:
        line = raw.strip()
        if not line.startswith(prefix):
            continue
        parts = line.split(",")
        if len(parts) != n_fields:
            continue
        row = dict(zip(FIELDNAMES, parts))
        key = (row["scenario_id"], row["algorithm"])
        seen[key] = row

with out_path.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
    writer.writeheader()
    writer.writerows(seen.values())

print(f"  {out_path.name}: {len(seen)} linhas")
PYEOF

    $PYTHON src/main.py plot --csv "$GROUP_CSV"
done

echo ""
echo "================================================================"
echo "  Concluído!"
echo "  Iniciais    : $INITIAL_OUT"
echo "  CSVs        : $RESULTS_DIR/{layout}_benchmark.csv"
echo "  Gráficos    : $RESULTS_DIR/plots/group_h_large_*_{metric}.png"
echo "================================================================"
