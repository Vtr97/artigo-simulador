# Auditoria e Arquitetura Consolidada: Especificação do Artigo vs. Simulador

Este documento consolida a auditoria técnico-científica e o alinhamento arquitetural entre a **especificação teórica formalizada no artigo (LaTeX)** e a **implementação computacional em Python** do simulador após a refatoração.

Garante-se a integridade metodológica e o rigor científico da pesquisa, comprovando a equivalência estrita entre os modelos matemáticos e a simulação de autômatos celulares.

---

## 1. Visão Geral do Escopo e Alinhamento

| Dimensão | Especificação Formal do Artigo (LaTeX) | Implementação no Simulador (Pós-Refatoração) | Situação / Diagnóstico |
|---|---|---|:---:|
| **Algoritmos Avaliados** | **3 algoritmos:** Dijkstra, BEME e ECSSN. | Dijkstra, BEME e ECSSN (com Bellman-Ford mantido apenas como baseline interno de engenharia). | ✅ *Alinhado*. |
| **Representação Espacial** | Malha bidimensional $M_{r \times c}$, $N = r \times c$ células de $1\,\text{m} \times 1\,\text{m}$. | [`GridManager`](file:///home/vitin/ufabc/tcc/sim/src/core/grid_manager.py) via `networkx.DiGraph`, nós $(x, y)$, vizinhança de Moore (8 direções: 1.0 cardinal, $\sqrt{2}$ diagonal). | ✅ *Alinhado*. |
| **Dinâmica de Atualização** | Autômatos Celulares síncronos discretos ($1$ passo = $1\,\text{s}$). | [`SimulationEngine.step()`](file:///home/vitin/ufabc/tcc/sim/src/core/simulation_engine.py), laço temporal discreto $\Delta t = 1\,\text{s}$. | ✅ *Alinhado*. |
| **Resolução de Conflitos** | Arbitragem estocástica com probabilidade uniforme se múltiplos agentes disputam a mesma célula livre. | [`MovementArbitrator.resolve_conflicts()`](file:///home/vitin/ufabc/tcc/sim/src/core/movement_arbitrator.py) com sorteio uniforme parametrizado por `seed`. | ✅ *Alinhado*. |
| **Separação de Camadas** | *Passo 1:* Rota do algoritmo $\to$ *Passo 2:* Desejo de movimento $\to$ *Passo 3:* Resolução de conflito no ambiente. | Os algoritmos calculam a rota pura e devolvem a próxima célula ideal `{Agent: (x, y)}`. Toda física e exclusão mútua residem no ambiente. | ✅ *Alinhado*. |
| **Avanço em Cadeia (*Conveyor Belt*)** | Pedestres em fila avançam simultaneamente se o líder avançar ou sair. | Execução em duas fases no [`SimulationEngine`](file:///home/vitin/ufabc/tcc/sim/src/core/simulation_engine.py): Fase 1 desocupa origens; Fase 2 aloca destinos. | ✅ *Alinhado*. |

---

## 2. Análise Detalhada dos Três Algoritmos do Artigo

---

### 2.1 Dijkstra com Super-Nó Destino

#### O que o Artigo Propõe (Seção 2 e Algoritmo 1)
- **Estratégia:** Menor caminho geométrico via busca gulosa sobre o grafo com pesos de deslocamento ($w(u, v) = 1{,}0$ cardinal, $\sqrt{2}$ diagonal).
- **Abordagem de Otimização:** **Dijkstra Reverso com Super-Nó Destino** ($\mathcal{O}(N \log N)$), conectando todas as saídas de emergência $E$ a um super-nó com distância inicial zero e expandindo a fronteira de menor custo em direção ao interior da malha.
- **Premissa Formal (Tabela 1 do Artigo):**
  > *"Assume fluxo livre de pedestres, ignorando o congestionamento e a formação de gargalos."*
- **Saída do Algoritmo 1:** Matriz global de menores distâncias $\texttt{distMap}$.

#### Implementação no Código ([`src/algorithms/dijkstra.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/dijkstra.py))
1. **Fase 1 (`run_dijkstra_super_node`):**
   - Executa a busca reversa com super-nó a partir de todas as saídas no tick 0 (cacheada como `_cached_dist_map`).
2. **Fase 2 (`_get_next_hop` — Desejo de Movimento):**
   - Implementa a descida pura de gradiente sobre o $\texttt{distMap}$ com proteção anti-retorno imediato (`anti-backtracking`):
     ```python
     for neighbor in grid.get_neighbors(current_pos):
         if neighbor == backtrack_node:
             continue
         neighbor_dist = dist_map.get(neighbor, math.inf)
         if neighbor_dist < best_dist - 1e-9:
             best_dist = neighbor_dist
             best_neighbor = neighbor
     return best_neighbor if best_neighbor is not None else current_pos
     ```
   - **Fidelidade ao Artigo:** A verificação proativa de ocupação (`is_cell_occupied`) foi **completamente removida**. O pedestre expressa seu desejo ótimo de menor caminho (fluxo livre). Caso a célula esteja ocupada por outro agente que não consiga se mover, o [`MovementArbitrator`](file:///home/vitin/ufabc/tcc/sim/src/core/movement_arbitrator.py) retém o pedestre na origem de forma puramente física.

---

### 2.2 BEME — Balanced Evacuation for Multiple Exits

#### O que o Artigo Propõe (Seção 2 e Algoritmo 2)
- **Estratégia:** Balanceamento global de tráfego por distribuição proporcional da capacidade entre as saídas, eliminando gargalos de acesso.
- **Estruturas de Dados:**
  1. $LSDL_e$: Lista local mantida por cada saída $e \in E_{ex}$ com a distância euclidiana/grafo até todos os $n$ pedestres, ordenada crescentemente.
  2. $CL_e$: Lista de capacidade de cada saída, com teto fixo $C_{\text{lim}} = \lceil NoP / NoE \rceil$.
  3. $GSDL$: Min-heap global com o topo de cada $LSDL_e$.
- **Funcionamento:** Extrai iterativamente $(p, e)$ de menor distância global. Se a saída $e$ tem vaga em $CL_e$, atribui $p \to e$ e remove $p$ de todas as demais $LSDL_{e'}$.
- **Cinemática de Movimento:** Conforme a premissa de fluxo livre, cada pedestre segue o menor caminho até a saída que lhe foi alocada pelo balanceador.

#### Implementação no Código ([`src/algorithms/beme.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/beme.py))
1. **Fase de Alocação (`_assign_exits`):**
   - Implementa $LSDL$, $GSDL$ e $CL$ usando `heapq`, respeitando $C_{\text{lim}} = \lceil \text{ativos} / |E| \rceil$.
   - **Alocação Estática Inicial Única:** Executada estritamente na partida dos agentes ($t=0$, ou quando `agent.assigned_exit is None`). Uma vez alocado, o pedestre mantém sua saída designada até o término da evacuação, eliminando completamente oscilações de rota (*flapping* e desvios arbitrários no meio do corredor) e garantindo estrita aderência ao teto de capacidade $C_{\text{lim}}$.
2. **Fase de Navegação Física (`_get_next_hop`):**
   - Cada agente consulta o mapa estático de distâncias para a sua saída alocada (`per_exit_dist[assigned_exit]`) e avança pela descida de gradiente puro até ela:
     ```python
     for neighbor in grid.get_neighbors(current_pos):
         if neighbor == backtrack_node:
             continue
         neighbor_dist = dist_map.get(neighbor, math.inf)
         if neighbor_dist < best_dist:
             best_dist = neighbor_dist
             best_neighbor = neighbor
     return best_neighbor if best_neighbor is not None else current_pos
     ```
   - **Fidelidade ao Artigo:** Elimina qualquer desvio evasivo arbitrário. O BEME foca estritamente na sua tese científica: **otimização de rotas via balanceamento global de capacidade das saídas**.

---

### 2.3 ECSSN — Zonas de Segurança e Planejamento em Cascata

#### O que o Artigo Propõe (Seção 2 e Algoritmo 3)
- **Estratégia:** Navegação local orientada ao desvio de zonas de perigo por meio de anéis de proteção concêntricos e relaxamento condicional em cascata.
- **Três Estágios Formais:**
  1. *Estágio 1:* $\texttt{distMap} \leftarrow \text{DijkstraReversoMultiFonte}(G, E)$ (menor distância estática à saída).
  2. *Estágio 2:* $\texttt{safeMap} \leftarrow \text{MBFS\_CamadasDeSeguranca}(G, F)$ (nível 0 no perigo, nível 1 adjacente, níveis crescentes $2, 3, \dots, k$ para nós mais distantes).
  3. *Estágio 3:* Planejamento microscópico para cada pedestre $p$ na posição $v$, escolhendo o próximo nó $u \in \text{ngb}(v)$ em três níveis de relaxamento:
     - **Nível 1 (Ideal):** $\texttt{distMap}[u] < minDist \land \texttt{safeMap}[u] > 1 \land \texttt{crowdMap}[u] \le \texttt{crowdMap}[v]$.
     - **Nível 2 (Relaxa Densidade):** $\texttt{distMap}[u] < minDist \land \texttt{safeMap}[u] > 1$.
     - **Nível 3 (Fallback de Distância):** $\texttt{distMap}[u] < minDist$.

#### Implementação no Código ([`src/algorithms/ecssn.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/ecssn.py))
1. **Camadas de Segurança Ilimitadas (`num_safety_layers: int | None = None`):**
   - Por padrão, o MBFS expande por toda a componente conexa do grafo, atribuindo níveis $0 \le k < \infty$ proporcionalmente à distância topológica do perigo.
2. **Candidatos Não Bloqueados e Evasão Local:**
   - No Estágio 3, conforme o modelo de Jindal et al., os "vizinhos não bloqueados" são avaliados filtrando células ocupadas por outros pedestres no instante $t$ (`not grid.is_cell_occupied(n) or n in exit_positions`). Isso induz o pedestre a buscar ativamente desvios e rotas alternativas.
   - *Alternância para Fluxo Livre Puro:* Caso se deseje executar o ECSSN em modo de fluxo livre (delegando filas exclusivamente ao `MovementArbitrator`, simétrico ao Dijkstra e BEME), basta utilizar `neighbors = list(grid.get_neighbors(current_pos))` em `ecssn.py`.
3. **Seleção Direta da Próxima Célula:**
   - A cascata de três níveis seleciona diretamente $v' = \text{argmin}_{u} (\texttt{distMap}[u])$, devolvendo `{agent: next_pos}` diretamente para o ciclo do simulador.

---

### 2.4 Bellman-Ford: Papel no Repositório

- **No Artigo (LaTeX):** Não participa da avaliação comparativa (tríade Dijkstra, BEME, ECSSN).
- **No Código:** Mantido na pasta `src/algorithms/bellman_ford.py` estritamente como benchmark técnico e teste de regressão interna de menor caminho.

---

## 3. Dinâmica do Ambiente Celular e Resolução de Conflitos

O simulador implementa rigorosamente o ciclo síncrono de 4 etapas formalizado na Subseção 2.3 do artigo:

```
                           CICLO TEMPORAL SÍNCRONO (Artigo & Código)
                           
        +--------------------------------------------------------------+
        | 1. Execução do Algoritmo                                     |
        |    Dijkstra, BEME ou ECSSN calculam rotas e mapas de estado. |
        +------------------------------┬-------------------------------+
                                       │
                                       ▼
        +--------------------------------------------------------------+
        | 2. Desejo de Movimento                                       |
        |    Cada pedestre i expressa sua intenção v'_i no grafo puro. |
        +------------------------------┬-------------------------------+
                                       │
                                       ▼
        +--------------------------------------------------------------+
        | 3. Resolução de Conflitos (MovementArbitrator)               |
        |    - Alvo livre e único: avanço concedido.                   |
        |    - Alvo disputado por >= 2: sorteio estocástico uniforme;  |
        |      vencedor avança, perdedores retidos na origem.          |
        |    - Alvo ocupado por pedestre que não sai: retido na origem.|
        |    - Avanço em cadeia (A -> B -> C): suportado plenamente.   |
        +------------------------------┬-------------------------------+
                                       │
                                       ▼
        +--------------------------------------------------------------+
        | 4. Execução em Duas Fases (SimulationEngine)                 |
        |    Fase 1: Desocupa posições de origem de todos que movem.   |
        |    Fase 2: Posiciona agentes nas novas células concedidas.   |
        |    Pedestres que atingem a saída são removidos em t + 1.     |
        +--------------------------------------------------------------+
```

### Resolução do Avanço em Cadeia (*Pedestrian Conveyor Belt*)
Na versão anterior, a atualização das posições dos pedestres no `SimulationEngine` ocorria de forma sequencial imediata (`remove_entity(old)` e `place_entity(new)` no mesmo laço). Se o Pedestre A queria ocupar a posição de B, e B queria desocupá-la avançando para C:
- Caso A fosse processado antes de B, o simulador lançava exceção de colisão in-place.
- A refatoração implementou a **atualização em duas fases atômicas**:
  1. **Fase 1 (Desocupação Coletiva):** Todas as posições antigas dos pedestres aprovados pelo `MovementArbitrator` são liberadas do mapa de ocupação.
  2. **Fase 2 (Alocação Coletiva):** Todas as novas posições são ocupadas simultaneamente.
Isso viabiliza o avanço simultâneo em cadeia com 100% de consistência física dos autômatos celulares.

---

## 4. Matriz Comparativa Consolidada

| Dimensão | Dijkstra | BEME | ECSSN |
|---|---|---|---|
| **Função Objetivo** | Minimização da distância estática via super-nó. | Minimização da distância com teto de capacidade $C_{\text{lim}}$. | Maximização da distância ao fogo + minimização da distância à saída + mitigação de densidade. |
| **Premissa de Tráfego** | Fluxo livre puro (Tabela 1 do artigo). | Fluxo livre puro em direção à saída alocada. | Fluxo livre direcionado por cascata de segurança em 3 níveis. |
| **Filtro de Ocupação no Algoritmo** | ❌ Não (removido). | ❌ Não (removido). | ✅ Sim (desvio local ativo de pedestres). |
| **Tratamento de Congestionamento** | Emergente da malha celular (Passo 3). | Emergente da malha celular (Passo 3). | Evita aglomeração no Nível 1 via `crowdMap`; filas físicas resolvidas no Passo 3. |
| **Anti-Backtracking** | Sim (`path_history[-2]`). | Sim (`path_history[-2]`). | Garantido pela descida estrita $\texttt{distMap}[u] < \texttt{distMap}[v]$. |
| **Níveis de Segurança** | N/A | N/A | Ilimitados ($0 \le k < \infty$) via MBFS completo. |

---

## 5. Validação Experimental e Resultados Comparativos

Simulação no cenário padrão **Escola com 160 pedestres** (`school_n160.yaml`, semente 42, $160$ agentes):

| Métrica | Dijkstra | BEME | ECSSN |
|---|:---:|:---:|:---:|
| **Tempo Total de Evacuação (TET)** | **72 ticks** | **71 ticks** | **75 ticks** |
| **Lotação Máxima da Saída (MCE)** | 42 pedestres | 45 pedestres | 43 pedestres |
| **Alongamento Médio de Rota (APS)** | 1.5187 | 1.5256 | 1.5509 |
| **Taxa de Conclusão / Evacuação** | 100% (160/160) | 100% (160/160) | 100% (160/160) |

### Interpretação dos Resultados
1. **Redução Notável do APS (Path Stretch):** Na versão anterior com desvios locais ad-hoc, o APS do Dijkstra era de aproximadamente $1{,}69$ devido a ziguezagues artificiais para ultrapassar pedestres em corredores largos. Sob a dinâmica pura de fluxo livre e avanço em cadeia, o APS caiu para $1{,}5187$, refletindo rotas significativamente mais diretas e realistas.
2. **Desempenho Temporal:** O BEME atingiu o menor tempo de evacuação ($\text{TET} = 71$), balanceando o uso das portas da escola. O Dijkstra concluiu em $72$ passos, e o ECSSN em $75$ passos devido às restrições de segurança em torno das áreas de perigo.
3. **Cobertura de Testes Automatizados:** **329 de 329 testes** aprovados com 100% de sucesso na suíte de testes unitários e de integração (`pytest`).
