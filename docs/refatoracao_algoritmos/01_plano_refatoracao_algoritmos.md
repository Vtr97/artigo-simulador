# Plano de Refatoração: Fidelidade aos Algoritmos e Dinâmica de Movimento

## 1. Visão Geral e Justificativa

Este plano formaliza a refatoração simplificada e direta dos três algoritmos avaliados no artigo (**Dijkstra**, **BEME** e **ECSSN**), estabelecendo o alinhamento estrito com os pseudocódigos e com o ciclo síncrono de autômatos celulares descrito na **Seção 2 do artigo em LaTeX**.

### O Conceito Central:
Em vez de introduzir DTOs intermediários pesados, os três algoritmos mantêm a assinatura universal unificada:
```python
def compute_next_moves(
    self,
    grid: GridManager,
    agents: list[Agent],
    exits: list[Exit],
    hazards: list[Hazard],
) -> dict[Agent, tuple[int, int]]:
    """Calcula a rota e retorna a próxima célula desejada v' para cada pedestre."""
```

### O que muda conceitualmente:
1. **Fim da "Evasão Antecipada" no Algoritmo (Premissa de Fluxo Livre):**
   - No **Dijkstra** e no **BEME**, o algoritmo não deve bisbilhotar `grid.is_cell_occupied` para desviar de colegas. Ele assume **fluxo livre de rota**: identifica o vizinho que minimiza a distância até a saída (global no Dijkstra, alocada no BEME) e devolve essa célula como o **Desejo de Movimento** do pedestre.
2. **Ambiente Celular Cuida da Física (Passo 3 do Artigo):**
   - Toda retenção em fila indiana, disputa simultânea por célula e avanço em esteira (*conveyor belt*) é tratado pelo [`MovementArbitrator`](file:///home/vitin/ufabc/tcc/sim/src/core/movement_arbitrator.py) da malha.
3. **ECSSN com Níveis Ilimitados e Cascata Natural:**
   - O ECSSN já formaliza em seu Estágio 3 a escolha de $v'$ via cascata de 3 níveis.
   - O "vizinho não bloqueado" passa a ser estritamente o nó não obstáculo do grafo (sem pré-filtrar outros pedestres).
   - O `safeMap` passa a expandir camadas concêntricas **por toda a malha** (`num_safety_layers = None` por padrão), removendo o teto fixo de 4 camadas.

---

## 2. User Review Required

> [!IMPORTANT]
> **Remoção da Evasão Lateral Ativa dos Algoritmos:**
> Ao remover a verificação `if grid.is_cell_occupied: continue` de dentro de `dijkstra.py`, `beme.py` e `ecssn.py`, os pedestres expressarão o desejo do caminho ótimo puro.
> - Se dois pedestres caminharem em fila no corredor, o pedestre de trás tentará a célula da frente. Se o da frente avançar no mesmo tick, ambos avançam juntos (avanço em cadeia via `MovementArbitrator`). Se o da frente parar, o de trás aguarda na fila.
> - Isso elimina a discrepância conceitual identificada no artigo ("assume fluxo livre de pedestres, ignorando o congestionamento").

> [!NOTE]
> **ECSSN com Camadas Ilimitadas:**
> A classe [`ECSSNAlgorithm`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/ecssn.py) aceitará `num_safety_layers: int | None = None`. Quando `None`, o MBFS preenche todo o grafo conectado com níveis $0, 1, 2, \dots, k$. Testes unitários que passam explicitamente `num_safety_layers=1` ou `3` continuarão funcionando normalmente.

---

## 3. Funcionamento por Algoritmo

```mermaid
flowchart LR
    subgraph S1["Passo 1 & 2: Algoritmos sob Teste"]
        D["Dijkstra\n(distMap super-nó)"] -->|argmin dist| DES["Desejo de Movimento\n{Agent: v'}"]
        B["BEME\n(Alocação CL + distMap_e)"] -->|argmin dist_e| DES
        E["ECSSN\n(distMap + safeMap ilimitado + crowdMap)"] -->|Cascata 3 Níveis| DES
    end

    subgraph S2["Passo 3: Ambiente Celular"]
        DES --> ARB["MovementArbitrator\n- Validação de exclusão mútua\n- Sorteio estocástico uniforme\n- Avanço em cadeia"]
    end

    subgraph S3["Passo 4: Atualização"]
        ARB --> SIM["SimulationEngine\n- Atualiza posições\n- Evacua em t+1"]
    end
```

---

## 4. Proposed Changes

### Componente: Algoritmos de Evacuação

#### [MODIFY] `src/algorithms/dijkstra.py`
- Em `_get_next_hop`:
  - Remover a verificação `if grid.is_cell_occupied(neighbor) and neighbor != assigned_exit.pos: continue`.
  - Manter o anti-backtracking (`if neighbor == backtrack_node: continue`).
  - Selecionar o vizinho transitável no grafo com menor `dist_map[neighbor]` que seja estritamente menor que a distância atual.
- Em `compute_next_moves`:
  - Retorna o dicionário de desejos `{agent: next_hop}`.

```python
# Trecho refatorado em dijkstra.py:
for neighbor in grid.get_neighbors(current_pos):
    if neighbor == backtrack_node:
        continue
    neighbor_dist = dist_map.get(neighbor, math.inf)
    if neighbor_dist < best_dist - 1e-9:
        best_dist = neighbor_dist
        best_neighbor = neighbor

return best_neighbor if best_neighbor is not None else current_pos
```

#### [MODIFY] `src/algorithms/beme.py`
- Em `_get_next_hop`:
  - Remover a verificação `if grid.is_cell_occupied(neighbor) and neighbor != assigned_exit.pos: continue`.
  - Manter anti-backtracking.
  - Selecionar o vizinho que minimiza a distância em direção à saída alocada pelo GSDL (`dist_map.get(neighbor)`).
- Em `compute_next_moves`:
  - Retorna o dicionário de desejos `{agent: next_hop}`.

```python
# Trecho refatorado em beme.py:
for neighbor in grid.get_neighbors(current_pos):
    if neighbor == backtrack_node:
        continue
    neighbor_dist = dist_map.get(neighbor, math.inf)
    if neighbor_dist < best_dist:
        best_dist = neighbor_dist
        best_neighbor = neighbor

return best_neighbor if best_neighbor is not None else current_pos
```

#### [MODIFY] `src/algorithms/ecssn.py`
- No `__init__`:
  ```python
  def __init__(self, num_safety_layers: int | None = None) -> None:
      self.num_safety_layers = num_safety_layers
  ```
- Em `_build_safety_level_map`:
  - Alterar a condição de propagação do MBFS para:
    ```python
    if self.num_safety_layers is None or level < self.num_safety_layers:
    ```
- Em `compute_next_moves`:
  - Remover a checagem de ocupação de pedestres dos vizinhos candidatos (linhas 299–302):
    ```python
    # Vizinhos não bloqueados = nós transitáveis no grafo (não obstáculos)
    neighbors = list(grid.get_neighbors(current_pos))
    ```
  - Executar `_find_next_move` (cascata de 3 passagens) sobre esses vizinhos.

---

### Componente: Testes Unitários

#### [MODIFY] `src/tests/test_dijkstra.py`
- Atualizar `test_avoids_occupied_cell_except_exit` para refletir a nova premissa: o Dijkstra expressa o desejo de rota sem espiar a ocupação (o teste agora confirma que o algoritmo indica o menor caminho, e o `MovementArbitrator` é quem gerencia o bloqueio).

#### [MODIFY] `src/tests/test_beme.py`
- Atualizar `test_skips_occupied_non_exit_cell` analogamente.

#### [MODIFY] `algoritmos.md`
- Atualizar a documentação técnica consolidando a implementação fiel aos Algoritmos 1, 2 e 3 do artigo.

---

## 5. Plano de Verificação

### 1. Testes Automatizados
Executar a suíte completa de testes:
```bash
.venv/bin/pytest
```
Garantir 100% de aprovação (todos os 324 testes passando).

### 2. Validação Experimental no Cenário Escola (`school_n160`)
Executar simulação de teste com os três algoritmos sob a nova dinâmica:
```bash
.venv/bin/python -c '
import sys
sys.path.insert(0, "src")
from algorithms import DijkstraAlgorithm, BEMEAlgorithm, ECSSNAlgorithm
from config.schema import load_scenario, build_simulation
from core.simulation_engine import SimulationEngine

for algo, name in [(DijkstraAlgorithm(), "Dijkstra"), (BEMEAlgorithm(), "BEME"), (ECSSNAlgorithm(), "ECSSN")]:
    cfg = load_scenario("src/config/scenarios/school_n160.yaml")
    g, ag, ex, hz, ob = build_simulation(cfg)
    eng = SimulationEngine(g, algo, ag, ex, hz, ob, seed=42)
    res = eng.run(max_ticks=cfg.max_ticks)
    print(f"{name:10s}: TET={res.get(\"tet\")} MCE={res.get(\"mce\")} APS={res.get(\"aps\"):.4f} Fin={res.get(\"finalized\")}")
'
```

### 3. Registro dos Resultados
Apresentar os novos números de TET, MCE e APS para o usuário comparar com a versão anterior e confirmar o comportamento puro dos autômatos celulares.
