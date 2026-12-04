Este é o documento de especificação técnica (PRD) formatado para ser consumido por você ou por agentes de IA no desenvolvimento do projeto. Ele consolida os requisitos dos artigos (BEME, ECSSN e Bellman-Ford) com a arquitetura robusta que discutimos.

---

# Especificação do Projeto: Simulador Comparativo de Algoritmos de Evacuação

## 1. Visão Geral
O objetivo deste projeto é desenvolver um simulador de evacuação baseado em grafos para realizar uma análise comparativa entre três algoritmos principais: **BEME** (Balanced Evacuation), **ECSSN** (Clogging-Free with IoT) e **Bellman-Ford** (Shortest Path com pesos de risco). A simulação foca em métricas de tempo, congestionamento e exposição ao risco em ambientes complexos.

## 2. Requisitos Funcionais

### 2.1. Modelagem do Ambiente
*   **Malha (Grid):** Bidimensional de $100 \times 100$ metros.
*   **Grafo:** Cada nó representa $1 \times 1m$. Conectividade de 8 direções (Vizinhança de Moore).
*   **Entidades:** Cada nó pode conter apenas uma entidade por vez. Todas herdam da classe base abstrata `Entity(pos)`:
    *   **Obstáculo (`Obstacle`):** Nós intransponíveis (paredes/pilares). Armazenados no `occupancyMap` para visualização; seus nós são **removidos do grafo de roteamento**, tornando-os intransponíveis naturalmente para qualquer algoritmo.
    *   **Saída (`Exit`):** Nó de destino com largura configurável (`width`, padrão $1m$). Um agente que chega ao nó de saída **ocupa-o por `width` ticks** antes de ser evacuado — reflexo da velocidade de $1m/s$ atravessando uma abertura de $1m$. Não há fila explícita; a restrição de capacidade é reforçada pelo `MovementArbitrator` (1 agente por nó por tick). Rastreia `total_evacuated`.
    *   **Perigo (`Hazard`):** Zona de incêndio que emite risco por BFS até `risk_radius` nós vizinhos. O peso de risco de cada nó afetado é `intensity / distância`.
    *   **Pedestre (`Agent`):** Unidade móvel em evacuação. Mantém `path_history`, `next_move` e `assigned_exit`. O estado `is_evacuated` é uma propriedade derivada de `_evacuated`.

### 2.2. Algoritmos de Evacuação (Strategy Pattern)
1.  **Bellman-Ford:** Foca no caminho mais curto, utilizando pesos nas arestas que combinam distância e penalidades de risco.
2.  **BEME (Balanced Evacuation):** Foca no balanceamento da carga entre as saídas disponíveis para evitar o sobrecarregamento de uma única saída, mesmo que seja a mais próxima.
3.  **ECSSN (Clogging-Free):** Utiliza camadas de segurança (BFS) a partir das zonas de perigo para garantir rotas que evitem o fogo e minimizem o congestionamento (clogging).

### 2.3. Dinâmica dos Pedestres
*   **Velocidade:** Fixa em $1m/s$ (movimento cardinal consome $1{,}0\,\text{s}$ [1 tick], diagonal consome $\sqrt{2} \approx 1{,}414\,\text{s}$ [$\sqrt{2}$ ticks via acumulador temporal]).
*   **Movimento:** Direcionado à saída. Proibido o *backtracking* (voltar para o nó anterior).
*   **Escalabilidade:** Testar cenários de 100 a 4096 pedestres.

### 2.4. Modelagem de Pesos das Arestas

Os pesos das arestas determinam o **custo de roteamento** e são equivalentes aos **custos de movimento na simulação física**. O pedestre que se move na diagonal desloca $\sqrt{2}\,\text{m}$, consumindo proporcionalmente mais tempo na simulação via acumulador de débito/crédito temporal.

#### Pesos base (sem risco)

| Tipo de movimento | Distância real | Peso da aresta |
| :--- | :--- | :--- |
| Cardinal (N, S, L, O) | $1.0\,m$ | $1.0$ |
| Diagonal (NE, NO, SE, SO) | $\sqrt{2} \approx 1.414\,m$ | $\sqrt{2}$ |

#### Pesos com risco

Ao chamar `update_risk_map()`, o `GridManager` percorre cada `Hazard` via BFS e adiciona uma penalidade nas arestas de entrada de cada nó afetado:

$$w(A \rightarrow B) = \text{dist}(A,\,B) + \frac{\text{intensity}}{\text{dist}(B,\;\text{Hazard})}$$

**Exemplo:** `Hazard` em `(2,2)`, `intensity=10`, `risk_radius=2`

| Nó $B$ | $\text{dist}(B, H)$ | Risco | Peso da aresta cardinal de entrada |
| :--- | :--- | :--- | :--- |
| `(2,1)` | $1.0$ | $10.0$ | $1.0 + 10.0 = 11.0$ |
| `(1,1)` | $\sqrt{2}$ | $\approx 7.1$ | $\sqrt{2} + 7.1 \approx 8.5$ |
| `(0,2)` | $2.0$ | $5.0$ | $1.0 + 5.0 = 6.0$ |

#### Uso pelos algoritmos

| Algoritmo | Uso dos pesos |
| :--- | :--- |
| **Bellman-Ford** | Minimiza a soma dos pesos ao longo da rota — desvia naturalmente de nós com alta penalidade de risco. |
| **BEME** | Usa o peso base (distância) para estimar e balancear a carga entre saídas. |
| **ECSSN** | BFS por camadas de segurança a partir dos hazards — usa distância ao perigo como critério de exclusão, não os pesos das arestas diretamente. |

#### Hazard estático vs. dinâmico

No modo **estático** (padrão), `update_risk_map()` é chamado **uma única vez** na inicialização. Os pesos ficam gravados no grafo durante toda a simulação — apenas o `occupancyMap` muda por tick (posições dos agentes). No modo **dinâmico** (fogo se alastra), a engine adiciona novos `Hazard` por tick e chama `update_risk_map()` a cada iteração.

## 3. Arquitetura Técnica

### 3.1. Stack Tecnológica
*   **Linguagem:** Python 3.10+
*   **Grafos:** `networkx`
*   **Visualização:** `matplotlib`, `seaborn`, `pygraphviz`
*   **Testes:** `pytest`

### 3.2. Módulos do Sistema
*   **`Entity` (ABC):** Classe base abstrata com atributo `pos: tuple[int, int]`. Subclasses: `Agent`, `Exit`, `Hazard`, `Obstacle`.
*   **`SimulationEngine`:** Gerencia o loop principal, o relógio da simulação e a orquestração entre módulos.
*   **`GridManager`:** Responsável pela topologia do grafo (`nx.DiGraph`, direcionado para suportar pesos assimétricos de risco por aresta), gerenciamento de obstáculos (remove nós do grafo + armazena `Obstacle` no `occupancyMap`), cálculo de mapas de risco e verificação de ocupação. Métodos: `add_obstacle(obstacle)`, `place_entity(entity)`, `remove_entity(pos)`, `get_neighbors(node)`, `is_cell_occupied(node)`, `update_risk_map(hazards)`.
*   **`MovementArbitrator`:** Resolve conflitos de movimento quando dois ou mais pedestres tentam ocupar a mesma célula no mesmo tick. Garante implicitamente a restrição de vazão das saídas (1 agente/tick por nó).
*   **`MetricsCollector`:** Registra dados em tempo real para cálculo posterior das métricas. MCE é calculado contando agentes nos nós vizinhos a cada `Exit` por tick.
*   **`EvacuationStrategy` (Interface):** Define o contrato para os algoritmos de cálculo de rota.

## 4. Métricas de Performance

| Métrica | Descrição |
| :--- | :--- |
| **TET** (Total Evacuation Time) | Tempo total até que o último pedestre saia do prédio. |
| **MCE** (Max Crowd at Exit) | Maior número de pedestres em espera/fila em uma única saída. |
| **Execution Time** | Tempo de CPU necessário para o algoritmo calcular as rotas. |
| **APS** (Avg Path Stretch) | Razão entre o caminho real percorrido e o caminho ideal teórico. |
| **Average Path Risk** | Acúmulo de exposição ao risco (proximidade de Hazards) durante a rota. |

## 5. Lógica da Engine (Tick Cycle)

A simulação evolui em passos de tempo discretos e síncronos $t$, executando a seguinte sequência de eventos a cada intervalo $\Delta t = 1\,\text{s}$:
1.  **Remoção na Saída:** Pedestre que atingiu a saída no passo $t-1$ é removido da simulação no passo $t$ (`Exit.evacuate(agent)`), liberando a célula para novos pedestres no passo $t$.
2.  **Execução do Algoritmo:** O algoritmo sob teste calcula a rota de evacuação para cada pedestre pronto para mover.
3.  **Desejo de Movimento:** Cada pedestre consulta sua rota calculada e seleciona a célula correspondente. Pedestres completando trânsito diagonal permanecem retidos no nó atual.
4.  **Resolução de Conflito de Célula e Execução:** Se a célula estiver livre e apenas 1 pedestre a escolheu: o pedestre avança. Se dois ou mais disputarem a mesma célula, aplica-se desempate estocástico com probabilidade igual ($1/k$), enquanto os demais ficam retidos na origem. O avanço diagonal consome $\sqrt{2} \approx 1{,}414\,\text{s}$ no acumulador temporal.
5.  **Coleta:** O `MetricsCollector` registra o snapshot do estado atual.


## 6. Plano de Testes (Pytest)
*   **Cenário Mínimo:** Grid 5x5, 1 pedestre, 1 saída. Verificar se o TET corresponde à distância de Manhattan/Chebyshev.
*   **Cenário de Conflito:** 2 pedestres, 1 célula de destino. Verificar se apenas um se move.
*   **Cenário de Risco:** Verificar se o algoritmo Bellman-Ford desvia de um nó com peso infinito (fogo).

## 7. Estrutura de Diretórios Recomendada
```text
project_root/
│
├── src/
    ├── algorithms/      # Implementações BEME, ECSSN, Bellman-Ford
    ├── core/            # Engine, GridManager, Arbitrator
    ├── entities/        # Entity (base), Agent, Exit,      Hazard, Obstacle
    ├── utils/           # MetricsCollector, Plotter
    ├── tests/               # Testes unitários e de integração
    ├── results/            # CSVs e Imagens geradas
    ├── config/          # Arquivos YAML/JSON com cenários (100x100, etc)
    ├── main.py         # Ponto de entrada para execução
```

---
**Instruções para o Desenvolvimento:**
Ao implementar, priorize a imutabilidade do grafo base do ambiente e utilize o `occupancyMap` para estados dinâmicos. Garanta que a interface `EvacuationStrategy` receba uma cópia do grafo para evitar efeitos colaterais indesejados entre os algoritmos durante os benchmarks.