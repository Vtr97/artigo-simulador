# Plano de Desenvolvimento — Simulador Comparativo de Algoritmos de Evacuação

> Última atualização: 2026-07-14 (Fase 3 — BEMEAlgorithm + 54 testes concluído)

---

## Legenda de Status

| Símbolo | Significado |
| :---: | :--- |
| ✅ | Concluído |
| 🚧 | Em progresso |
| ⬜ | Não iniciado |

---

## Ordem de Desenvolvimento

### Fase 1 — Fundação (Entidades + Grafo)

Módulos sem dependências internas; devem ser implementados primeiro.

| # | Módulo | Arquivo | Status | Observações |
|---|--------|---------|:------:|-------------|
| 1.1 | `Entity` (ABC) | `src/entities/Entity.py` | ✅ | Classe base com `pos: tuple[int, int]` |
| 1.2 | `Obstacle` | `src/entities/Obstacle.py` | ✅ | Apenas herda `Entity` |
| 1.3 | `Exit` | `src/entities/Exit.py` | ✅ | `width`, `total_evacuated`, `evacuate()` |
| 1.4 | `Hazard` | `src/entities/Hazard.py` | ✅ | BFS via `get_affected_nodes()` |
| 1.5 | `Agent` | `src/entities/Agent.py` | ✅ | `path_history`, `next_move`, `update_position()`, property `is_evacuated` |
| 1.6 | `GridManager` | `src/core/grid_manager.py` | ✅ | `nx.DiGraph` 8-direcional, pesos base/risco, `update_risk_map()` |

**Testes da Fase 1**

| # | Arquivo de Teste | Status | Cobertura |
|---|-----------------|:------:|-----------|
| T1.1 | `src/tests/test_entities.py` | ✅ | `Entity`, `Agent`, `Exit`, `Hazard`, `Obstacle` |
| T1.2 | `src/tests/test_grid_manager.py` | ✅ | Init, pesos, obstáculos, ocupação, `update_risk_map` |

---

### Fase 2 — Núcleo de Movimento

Depende de: `GridManager`, `Agent`, `Exit`.

| # | Módulo | Arquivo (a criar) | Status | Observações |
|---|--------|-------------------|:------:|-------------|
| 2.1 | `MovementArbitrator` | `src/core/movement_arbitrator.py` | ✅ | Resolve conflitos de destino por tick; prioridade por `agent.id`; respeita ocupação via `GridManager.is_cell_occupied()` |

**Testes da Fase 2**

| # | Arquivo de Teste | Status | Casos prioritários |
|---|-----------------|:------:|--------------------|
| T2.1 | `src/tests/test_movement_arbitrator.py` | ✅ | Conflito 2 agentes → 1 célula; célula livre → movimento autorizado; agente na saída → evacuado |

---

### Fase 3 — Interface e Algoritmos de Evacuação

Depende de: `GridManager`, `Agent`, `Exit`, `Hazard`.

| # | Módulo | Arquivo (a criar) | Status | Observações |
|---|--------|-------------------|:------:|-------------|
| 3.1 | `IEvacuationAlgorithm` | `src/algorithms/base.py` | ✅ | ABC com `compute_next_moves(grid, agents, exits, hazards)`; exportado em `src/algorithms/__init__.py` |
| 3.2 | `BellmanFordAlgorithm` | `src/algorithms/bellman_ford.py` | ✅ | Implementação própria do Bellman-Ford (sem NetworkX nativo), com checagem de ciclo negativo e regra anti-backtracking |
| 3.3 | `BEMEAlgorithm` | `src/algorithms/beme.py` | ✅ | Fases 1-2 do Kurdi et al. (2021): LSDL + GSDL com lazy deletion; reatribui `assigned_exit` dinamicamente |
| 3.4 | `ECSSNAlgorithm` | `src/algorithms/ecssn.py` | ✅ | Dijkstra por saída → mapas de distância e segurança via MBFS → 3-pass cascaded path planning com crowd-balancing |

**Testes da Fase 3**

| # | Arquivo de Teste | Status | Casos prioritários |
|---|-----------------|:------:|--------------------|
| T3.1 | `src/tests/test_bellman_ford.py` | ✅ | Caminho simples, desvio de risco, sem caminho, anti-backtracking, detecção de ciclo negativo |
| T3.2 | `src/tests/test_ecssn.py` | ✅ | 44 testes unitários: `_build_per_exit_maps`, `_build_safety_level_map`, `_best_neighbor`, `_find_next_move`, `compute_next_moves` |
| T3.3 | `src/tests/test_ecssn_integration.py` | ✅ | 22 testes integração: evacuação básica, evitar nível-1, multi-agent sem colisão, paridade vs BellmanFord |
| T3.4 | `src/tests/test_beme.py` | ✅ | 30 testes unitários: `_build_per_exit_dist`, `_assign_exits`, `_get_next_hop`, `compute_next_moves` |
| T3.5 | `src/tests/test_beme_integration.py` | ✅ | 24 testes integração: evacuação básica, balanceamento, resolução de conflitos, paridade vs BellmanFord |

---

### Fase 4 — Coleta de Métricas

Depende de: `Agent`, `Exit`, `GridManager`.

| # | Módulo | Arquivo (a criar) | Status | Observações |
|---|--------|-------------------|:------:|-------------|
| 4.1 | `MetricsCollector` | `src/utils/metrics_collector.py` | ✅ | `record_state`, `notify_evacuation`, `record_algorithm_time`, `calculate_tet/mce/aps/average_risk/execution_time`, `get_summary` |

**Testes da Fase 4**

| # | Arquivo de Teste | Status |
|---|-----------------|:------:|
| T4.1 | `src/tests/test_metrics_collector.py` | ✅ |

---

### Fase 5 — Engine de Simulação

Depende de: todas as fases anteriores.

| # | Módulo | Arquivo | Status | Observações |
|---|--------|---------|:------:|-------------|
| 5.1 | `SimulationEngine` | `src/core/simulation_engine.py` | ✅ | Loop tick: atualiza risco → calcula intenções → arbitra → executa movimentos → coleta métricas. Gerencia `currentTick` e condição de parada |

**Testes da Fase 5**

| # | Arquivo de Teste | Status | Casos prioritários |
|---|-----------------|:------:|--------------------|
| T5.1 | `src/tests/test_simulation_engine.py` | ✅ | 19 testes: cenário mínimo, TET ≤ Chebyshev, conflito de evacuação (1 agente/tick), sem colisões, fim-a-fim com obstáculos |

---

### Fase 6 — Configuração e Cenários

Depende de: `SimulationEngine`.

| # | Módulo | Arquivo (a criar) | Status | Observações |
|---|--------|-------------------|:------:|-------------|
| 6.1 | Schema de configuração | `src/config/schema.py` | ⬜ | Dataclass/Pydantic para parâmetros de cenário (grid size, nº agentes, hazards, exits, algoritmo) |
| 6.2 | Cenário mínimo | `src/config/scenario_small.yaml` | ⬜ | Grid 10×10, 10 agentes, 1 saída, 1 hazard |
| 6.3 | Cenário benchmark | `src/config/scenario_100x100.yaml` | ⬜ | Grid 100×100, 100–4096 agentes, múltiplas saídas e hazards |

---

### Fase 7 — Visualização e Utilitários

Depende de: `MetricsCollector`, `SimulationEngine`.

| # | Módulo | Arquivo (a criar) | Status | Observações |
|---|--------|-------------------|:------:|-------------|
| 7.1 | `Plotter` | `src/utils/plotter.py` | ⬜ | Heatmap de risco, animação de evacuação (`matplotlib`/`seaborn`), gráficos comparativos de métricas |
| 7.2 | Exportador de resultados | `src/utils/exporter.py` | ⬜ | Salva CSVs em `src/results/` com métricas por algoritmo/cenário |

---

### Fase 8 — Ponto de Entrada

Depende de: todas as fases anteriores.

| # | Módulo | Arquivo | Status | Observações |
|---|--------|---------|:------:|-------------|
| 8.1 | `main.py` | `src/main.py` | ⬜ | CLI: seleciona cenário e algoritmo, executa `SimulationEngine`, exibe/exporta resultados |

---

## Estrutura de Diretórios Alvo

```
src/
├── algorithms/
│   ├── __init__.py          ✅
│   ├── base.py              ✅
│   ├── bellman_ford.py      ✅
│   ├── beme.py              ⬜
│   └── ecssn.py             ✅
├── config/
│   ├── schema.py            ⬜
│   ├── scenario_small.yaml  ⬜
│   └── scenario_100x100.yaml ⬜
├── core/
│   ├── __init__.py          ✅
│   ├── grid_manager.py      ✅
│   ├── movement_arbitrator.py ✅
│   └── simulation_engine.py ✅
├── entities/
│   ├── __init__.py          ✅
│   ├── Entity.py            ✅
│   ├── Agent.py             ✅
│   ├── Exit.py              ✅
│   ├── Hazard.py            ✅
│   └── Obstacle.py          ✅
├── utils/
│   ├── __init__.py          ✅
│   ├── metrics_collector.py ✅
│   ├── plotter.py           ⬜
│   └── exporter.py          ⬜
├── results/                 ⬜  (gerado em runtime)
├── tests/
│   ├── __init__.py          ✅
│   ├── test_entities.py     ✅
│   ├── test_grid_manager.py ✅
│   ├── test_movement_arbitrator.py ✅
│   ├── test_bellman_ford.py ✅
│   ├── test_ecssn.py        ✅
│   ├── test_ecssn_integration.py ✅
│   ├── test_algorithms.py   ⬜
│   ├── test_metrics_collector.py ✅
│   └── test_simulation_engine.py ✅
└── main.py                  ⬜
```

---

## Resumo do Progresso

| Fase | Descrição | Módulos | Concluídos |
|------|-----------|:-------:|:----------:|
| 1 | Fundação (Entidades + Grafo) | 8 | **8 / 8** ✅ |
| 2 | Núcleo de Movimento | 2 | **2 / 2** ✅ |
| 3 | Interface + Algoritmos | 4 | **4 / 4** ✅ |
| 4 | Coleta de Métricas | 2 | **2 / 2** ✅ |
| 5 | Engine de Simulação | 2 | **2 / 2** ✅ |
| 6 | Configuração e Cenários | 3 | 0 / 3 ⬜ |
| 7 | Visualização e Utilitários | 2 | 0 / 2 ⬜ |
| 8 | Ponto de Entrada | 1 | 0 / 1 ⬜ |
| **Total** | | **24** | **19 / 24** |
