# Metodologia

## 1. Visão Geral

Este trabalho realiza uma análise comparativa entre três algoritmos de evacuação em emergências mediante simulação discreta baseada em grafos. O simulador foi desenvolvido em Python 3.10+, utilizando `networkx` para representação e manipulação do grafo do ambiente, `matplotlib`/`seaborn` para visualização e `pytest` para validação.

---

## 2. Modelagem do Ambiente

### 2.1 Representação em Grafo

O ambiente é modelado como uma malha bidimensional de $W \times H$ células, onde cada célula de $1\,\text{m} \times 1\,\text{m}$ corresponde a um nó de um grafo dirigido (`nx.DiGraph`). A opção por grafo dirigido permite atribuir pesos assimétricos por aresta, o que é necessário para modelar zonas de risco de forma direcional.

A conectividade adota a **vizinhança de Moore** (8 direções): os quatro movimentos cardinais (N, S, L, O) e os quatro movimentos diagonais (NE, NO, SE, SO). Os pesos base das arestas refletem a distância euclidiana real:

$$
w_{\text{base}}(A \to B) =
\begin{cases}
1{,}0 & \text{se movimento cardinal} \\
\sqrt{2} & \text{se movimento diagonal}
\end{cases}
$$

### 2.2 Entidades

Todas as entidades herdam de uma classe base abstrata `Entity(pos)`. As especializações são:

| Entidade | Descrição |
|---|---|
| `Agent` | Pedestre em evacuação. Mantém `path_history`, `assigned_exit` e a flag `is_evacuated`. |
| `Exit` | Saída do ambiente. Possui atributo `width` (largura em metros); um agente que alcança o nó de saída é evacuado no mesmo tick. |
| `Hazard` | Foco de risco (incêndio). Definido por `intensity` e `risk_radius`; propaga penalidades de risco às arestas de entrada dos nós vizinhos via BFS. |
| `Obstacle` | Célula intransponível (parede, pilar). Seu nó é **removido do grafo** de roteamento, tornando-o inacessível a qualquer algoritmo naturalmente. |

O estado dinâmico do ambiente é mantido em um `occupancyMap` (dicionário `pos → Entity`), separado do grafo de roteamento. Isso permite que as posições dos agentes mudem por tick sem alterar a topologia do grafo.

### 2.3 Mapa de Risco

O `GridManager` implementa `update_risk_map(hazards)`, que ajusta os pesos de todas as arestas do grafo de acordo com a posição e intensidade de cada `Hazard`. O método redefine os pesos ao valor base e, em seguida, executa BFS a partir de cada hazard, acumulando uma penalidade de risco nas arestas de entrada de cada nó afetado:

$$
w(A \to B) = w_{\text{base}}(A \to B) + \frac{\text{intensity}}{\text{dist}(B,\; \text{Hazard})}
$$

No modo **estático** adotado neste trabalho, `update_risk_map` é chamado uma única vez na inicialização. Os pesos permanecem constantes durante toda a simulação.

---

## 3. Algoritmos de Evacuação

Os três algoritmos são implementados sob o padrão de projeto **Strategy** (`IEvacuationAlgorithm`), que define a interface:

```python
def compute_next_moves(grid, agents, exits, hazards) -> dict[Agent, tuple[int,int]]
```

Todos os algoritmos recebem o estado atual do simulador e retornam um dicionário com o próximo nó desejado por cada agente ativo.

### 3.1 Bellman-Ford

Implementa o algoritmo de Bellman-Ford sobre o grafo revertido do ambiente — ou seja, calcula as distâncias mínimas de cada nó até cada saída. Cada agente é atribuído à saída de menor custo ponderado (distância + risco). A recomputação é feita uma única vez (na primeira chamada), pois o mapa de risco é estático; o resultado é cacheado para os ticks seguintes.

O movimento a cada tick é determinado pelo próximo nó no caminho de menor custo com anti-backtracking: o agente nunca retorna ao nó anterior. Caso o próximo nó preferido esteja ocupado, o algoritmo seleciona a melhor alternativa disponível no mapa de distâncias.

### 3.2 BEME — Balanced Evacuation for Multiple Exits

Baseado em Kurdi et al. (2021). O algoritmo opera em três etapas:

- **Fase 1 (LSDL):** Para cada saída, executa Dijkstra no grafo revertido usando pesos base (`base_weight`) e constrói uma lista ordenada por distância (Local Shortest Distance List) de todos os agentes. O mapa de distâncias geométricas por saída é cacheado, pois a geometria da malha é estática.
- **Fase 2 (GSDL):** Usa um heap mínimo para selecionar globalmente os pares (agente, saída) de menor distância, atribuindo agentes às saídas até que cada uma atinja sua capacidade ($\lceil N_{\text{agentes}} / N_{\text{saídas}} \rceil$). Essa alocação balanceada é calculada **uma única vez** no início da evacuação ($t=0$), fixando a meta de cada pedestre e prevenindo o redirecionamento dinâmico (*flapping*) no meio do trajeto.
- **Navegação (Fluxo Livre):** A cada tick, cada agente segue o menor caminho até sua saída alocada por seleção gulosa do vizinho com menor distância no mapa da saída correspondente, sem desvios arbitrários. Conflitos pontuais de células são delegados ao `MovementArbitrator`.

### 3.3 ECSSN — Emergency Evacuation System for Clogging-Free and Shortest-Safe Path Navigation

Baseado em Jindal et al. (2022). O algoritmo constrói três estruturas por chamada:

1. **Mapa de distâncias por saída:** Dijkstra por saída no grafo revertido (pesos base), mesma abordagem do BEME.
2. **Mapa de nível de segurança:** BFS multi-fonte a partir de todos os hazards. O nível 0 corresponde ao nó do hazard; o nível $k$ corresponde a $k$ saltos de distância BFS. Nós além do limite `num_safety_layers` (padrão: 4) são considerados seguros (nível $\infty$).
3. **Contagem de crowd por camada:** Iteração O(N) sobre todos os nós do grafo para contar agentes por nível de segurança.

A seleção do próximo movimento usa um planejamento em cascata de três passagens, com restrições progressivamente relaxadas:
- **Passagem 1:** Vizinho com menor distância à saída, seguro (nível > 1) e sem aumento de crowd na camada.
- **Passagem 2:** Relaxa a restrição de crowd — apenas exige segurança.
- **Passagem 3:** Relaxa todas as restrições — qualquer vizinho com distância menor que a atual.

---

## 4. Engine de Simulação

A `SimulationEngine` orquestra o laço de simulação em passos de tempo discretos e síncronos $t$, executando a seguinte sequência de eventos a cada intervalo $\Delta t = 1\,\text{s}$:

1. **Remoção na saída:** Ao atingir a célula de saída no passo $t-1$, o pedestre ocupa a saída durante o passo $t-1$ e é removido da simulação no passo $t$ (`Exit.evacuate(agent)`), liberando a célula de saída para novos pedestres no passo $t$.
2. **Execução do algoritmo:** O algoritmo sob teste é executado para obter a rota de evacuação de cada pedestre pronto para mover. O tempo de CPU desta etapa é registrado pelo `MetricsCollector`.
3. **Desejo de movimento:** Cada pedestre consulta sua rota calculada e seleciona a célula correspondente com intenção de avançar. Pedestres em trânsito diagonal (com débito de tempo remanescente) permanecem completando o deslocamento.
4. **Resolução de conflito de célula e execução:** Se a célula de destino estiver livre e apenas 1 pedestre a escolheu: o pedestre avança. Caso dois ou mais pedestres disputem simultaneamente a mesma célula $v'$, aplica-se um mecanismo de desempate estocástico: um pedestre é selecionado aleatoriamente com igual probabilidade para ocupar a célula $v'$ no passo $t$, enquanto os demais permanecem retidos na posição de origem sem atualizar seu `path_history`. Movimentos diagonais debitam $\sqrt{2} \approx 1{,}414\,\text{s}$ no acumulador de tempo do pedestre, enquanto cardinais debitam $1{,}0\,\text{s}$, garantindo que o custo físico na simulação seja equivalente aos pesos das arestas e caminhos dos algoritmos.
5. **Coleta:** O `MetricsCollector` registra um snapshot do estado para cálculo posterior das métricas.

A simulação termina quando todos os agentes são evacuados ou o limite `max_ticks` é atingido.

---

## 5. Métricas de Desempenho

| Métrica | Descrição | Cálculo |
|---|---|---|
| **TET** (Total Evacuation Time) | Tempo até o último agente evacuar | $\max(\text{tick de evacuação})$ |
| **MCE** (Max Crowd at Exit) | Pico de agentes atribuídos a uma única saída simultaneamente | $\max_t \max_e \lvert\{a : \text{assigned}(a)=e,\; t\}\rvert$ |
| **APS** (Avg Path Stretch) | Razão entre caminho real e caminho ideal | $\frac{1}{N}\sum_a \frac{\text{passos reais}_a}{d_{\text{teórica}}(a)}$ |
| **Avg Path Risk** | Exposição média ao risco acumulado ao longo das rotas | Soma de penalidades de risco nos nós visitados por cada agente |
| **Execution Time** | Tempo de CPU do algoritmo por tick e total | $\sum_t \Delta t_{\text{algo}}$ |

A distância teórica de referência para o APS é calculada via Dijkstra no grafo revertido com pesos base, antes de qualquer movimento, para cada agente a partir de sua posição inicial.

---

## 6. Cenários Experimentais

Os cenários são definidos em arquivos YAML e carregados pela classe `ScenarioConfig`. Estão organizados em 7 grupos temáticos, cada um variando sistematicamente um fator de influência enquanto mantém os demais fixos:

| Grupo | Fator variado | Cenários |
|---|---|---|
| **A** | Escalabilidade (número de agentes) | 128, 256, 512, 1024, 2048, 4096 agentes |
| **B** | Tamanho do grid | 100×100, 200×200 |
| **C** | Posição do hazard | Sem hazard, central, próximo à saída, diagonal, dois opostos, quatro cantos |
| **D** | Número e disposição de saídas | 1 saída até 12 saídas simétricas |
| **E** | Largura da saída (`width`) | 1, 2, 3 e 5 células |
| **F** | Topologia (obstáculos) | Sem obstáculos, corredor central, duplo corredor, planta baixa complexa |
| **G** | Distribuição inicial dos agentes | Uniforme, cluster no canto, cluster próximo ao hazard, disposição em anel |

Todos os cenários utilizam o mesmo seed (42) para posicionamento dos agentes, garantindo reproducibilidade. O cenário `base` serve de âncora: grid 100×100, 512 agentes distribuídos uniformemente, 4 saídas simétricas e 1 hazard central.

---

## 7. Arquitetura do Software

O simulador está organizado nos seguintes módulos:

```
src/
├── main.py                  # CLI: comandos run, run-all, plot
├── algorithms/
│   ├── base.py              # Interface IEvacuationAlgorithm (Strategy Pattern)
│   ├── bellman_ford.py      # Algoritmo Bellman-Ford com anti-backtracking
│   ├── beme.py              # BEME — balanceamento via LSDL/GSDL
│   └── ecssn.py             # ECSSN — segurança por camadas BFS
├── core/
│   ├── grid_manager.py      # Grafo dirigido, occupancyMap, mapa de risco
│   ├── simulation_engine.py # Laço de ticks, orquestração
│   └── movement_arbitrator.py # Resolução de conflitos de movimento
├── entities/
│   ├── Entity.py            # Classe base abstrata
│   ├── Agent.py, Exit.py, Hazard.py, Obstacle.py
├── config/
│   ├── schema.py            # Dataclasses de configuração + carregador YAML
│   └── scenarios/           # 37 arquivos YAML de cenários
├── utils/
│   ├── metrics_collector.py # TET, MCE, APS, risco, tempo de CPU
│   ├── exporter.py          # Exportação de resultados para CSV
│   └── plotter.py           # Gráficos comparativos (heatmaps, boxplots, linhas)
└── tests/                   # Testes unitários e de integração (pytest)
```

A interface de linha de comando (`main.py`) expõe três subcomandos: `run` (executa um único cenário com um algoritmo), `run-all` (varre todos os YAMLs de um diretório para todos os algoritmos) e `plot` (gera os gráficos comparativos a partir do `benchmark.csv` acumulado).

---

## 8. Reprodutibilidade e Validação

- O posicionamento de agentes é controlado por seed configurável, garantindo resultados idênticos em execuções repetidas do mesmo cenário.
- O conjunto de testes unitários e de integração (`src/tests/`) cobre as principais classes e algoritmos, incluindo casos de conflito de movimento, verificação de métricas e comportamento com hazards.
- Os resultados de cada execução são exportados automaticamente para `src/results/benchmark.csv`, que acumula todas as execuções e serve de entrada para o módulo de visualização.
