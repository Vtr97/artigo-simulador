#!/usr/bin/env bash
# run_large_visualizations.sh
# Gera imagens iniciais e finais (trajetórias) para os 8 cenários h_large,
# executando cada um com os 3 algoritmos disponíveis.
#
# Uso:  bash run_large_visualizations.sh
# Saída: src/results/plots/h_large/initial/  e  src/results/plots/h_large/paths/

set -euo pipefail

PYTHON=".venv/bin/python"
SCENARIOS_DIR="src/config/scenarios"
INITIAL_OUT="src/results/plots/h_large/initial"
PATHS_OUT="src/results/plots/h_large/paths"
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

mkdir -p "$INITIAL_OUT" "$PATHS_OUT"

echo "================================================================"
echo "  Gerando imagens do estado INICIAL dos 8 cenários h_large"
echo "================================================================"
for scenario in "${SCENARIOS[@]}"; do
    echo ""
    echo "--- Inicial: $scenario ---"
    $PYTHON src/main.py plot-initial \
        "$SCENARIOS_DIR/${scenario}.yaml" \
        --output-dir "$INITIAL_OUT"
done

echo ""
echo "================================================================"
echo "  Executando simulações e gerando imagens de TRAJETÓRIAS"
echo "  (8 cenários × 3 algoritmos = 24 execuções)"
echo "================================================================"
for scenario in "${SCENARIOS[@]}"; do
    for algo in "${ALGORITHMS[@]}"; do
        echo ""
        echo "--- Trajetórias: $scenario / $algo ---"
        $PYTHON src/main.py plot-paths \
            "$SCENARIOS_DIR/${scenario}.yaml" \
            -a "$algo" \
            --output-dir "$PATHS_OUT"
    done
done

echo ""
echo "================================================================"
echo "  Concluído!"
echo "  Imagens iniciais : $INITIAL_OUT"
echo "  Imagens de paths : $PATHS_OUT"
echo "================================================================"
