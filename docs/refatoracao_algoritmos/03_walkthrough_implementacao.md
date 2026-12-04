# Walkthrough: Refatoração dos Algoritmos de Decisão e Alinhamento Científico

Este documento detalha as modificações executadas no simulador de evacuação para alinhar rigorosamente os algoritmos **Dijkstra**, **BEME** e **ECSSN** com a formulação teórica e os pseudocódigos descritos no artigo em LaTeX.

---

## 1. O que Foi Modificado

### 1.1 Dijkstra ([`src/algorithms/dijkstra.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/dijkstra.py))
- **Remoção da evasão local ativa (`is_cell_occupied`):** O algoritmo não mais inspeciona se a célula vizinha contém outro pedestre.
- **Descida de gradiente puro:** Identifica o vizinho transitável no grafo com menor distância no $\texttt{distMap}$ estático (gerado pelo super-nó).
- **Anti-backtracking:** Mantém a proteção que impede o agente de retornar imediatamente à célula anterior em caso de empate.
- **Fidelidade à Tabela 1 do Artigo:** Cumpre com rigor a premissa *"Assume fluxo livre de pedestres, ignorando o congestionamento e a formação de gargalos"*.

### 1.2 BEME ([`src/algorithms/beme.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/beme.py))
- **Remoção da evasão local ativa (`is_cell_occupied`):** O algoritmo concentra sua inteligência na alocação proporcional de saídas via $C_{\text{lim}} = \lceil NoP / NoE \rceil$, $LSDL$ e $GSDL$.
- **Navegação estrita:** Uma vez alocada a saída, o pedestre seleciona o próximo passo pela descida de gradiente direto em direção àquela saída (`per_exit_dist[assigned_exit]`).

### 1.3 ECSSN ([`src/algorithms/ecssn.py`](file:///home/vitin/ufabc/tcc/sim/src/algorithms/ecssn.py))
- **Camadas de segurança ilimitadas (`num_safety_layers: int | None = None`):** Removido o limite fixo de 4 camadas; por padrão, a BFS multissource propaga os níveis de segurança por toda a malha conectada.
- **Vizinhos candidatos não bloqueados e desvio local:** Avalia como candidatos os vizinhos não ocupados por outros pedestres no instante $t$ (`not grid.is_cell_occupied(n) or n in exit_positions`), conforme Jindal et al., induzindo o pedestre a contornar colegas e buscar rotas desimpedidas. O código inclui comentário documentando a decisão e explicitando como alternar para fluxo livre puro (`neighbors = list(grid.get_neighbors(current_pos))`).

### 1.4 Dinâmica em Duas Fases no [`SimulationEngine`](file:///home/vitin/ufabc/tcc/sim/src/core/simulation_engine.py)
- **Problema resolvido:** Anteriormente, o motor realizava `remove_entity(old_pos)` e `place_entity(new_pos)` sequencialmente para cada agente. Se dois agentes caminhavam em fila ($A \to B \to C$ no mesmo tick), a tentativa de mover $A$ para a célula de $B$ antes que $B$ fosse processado disparava um erro `ValueError: Position is already occupied`.
- **Solução implementada:** 
  1. *Fase 1 (Desocupação Coletiva):* Todos os agentes com movimento aprovado liberam suas posições antigas no mapa de ocupação.
  2. *Fase 2 (Alocação Coletiva):* Todos os agentes são alocados em suas novas posições.
- Isso viabiliza o avanço simultâneo em cadeia (*conveyor belt*) com integridade física garantida.

---

## 2. Verificação e Testes Automatizados

A suíte completa de testes unitários e de integração foi executada com sucesso:

```bash
.venv/bin/pytest
```

**Resultado:**
```text
======================== 329 passed, 1 warning in 1.67s ========================
```

### Novos Testes de Fidelidade ao Artigo ([`src/tests/test_paper_fidelity.py`](file:///home/vitin/ufabc/tcc/sim/src/tests/test_paper_fidelity.py))
Foram introduzidos 5 novos testes focados na conformidade epistemológica:
1. `test_dijkstra_targets_occupied_cell_in_free_flow`: Valida que o Dijkstra expressa o desejo de rota para a célula ótima mesmo se outro agente estiver nela.
2. `test_beme_targets_occupied_cell_towards_allocated_exit`: Valida que o BEME navega pelo menor caminho para a saída alocada sem contornos antecipados.
3. `test_ecssn_unbounded_safety_layers`: Valida que o `safeMap` do ECSSN expande além de 4 camadas quando configurado como irrestrito.
4. `test_conveyor_belt_chain_movement`: Valida que três pedestres em fila indiana ($A \to B \to C \to \text{Saída}$) avançam simultaneamente no mesmo tick sem colisões.
5. `test_simulation_engine_atomic_two_phase_move`: Valida a execução em duas fases no motor de simulação.

---

## 3. Validação Experimental: Cenário Escola (`school_n160`)

Simulação realizada no cenário da escola com 160 pedestres (`school_n160.yaml`), com semente aleatória 42:

| Algoritmo | TET (ticks) | MCE (pedestres) | APS (Path Stretch) | Evacuação Completa |
|---|:---:|:---:|:---:|:---:|
| **Dijkstra** | **72** | 42 | **1.5187** | ✅ 100% (160/160) |
| **BEME** | **71** | 45 | **1.5256** | ✅ 100% (160/160) |
| **ECSSN** | **75** | 43 | **1.5509** | ✅ 100% (160/160) |

### Impacto nas Métricas
- **Alongamento de Rota (APS):** O APS do Dijkstra caiu de $\sim 1{,}69$ (na versão com desvios artificiais em ziguezague) para **$1{,}5187$**, demonstrando trajetórias muito mais diretas e naturais.
- **Tempo de Evacuação (TET):** O fluxo em cadeia coordenado permitiu que os pedestres escoassem pelos corredores sem paradas desnecessárias, reduzindo o tempo do Dijkstra de $75{,}5$ para $72$ ticks. O BEME obteve o menor tempo ($71$ ticks) graças à divisão equilibrada de fluxo entre as portas.

---

## 4. Documentação Atualizada

- [`algoritmos.md`](file:///home/vitin/ufabc/tcc/sim/algoritmos.md): Consolida a auditoria completa, o ciclo de autômatos celulares e a comparação detalhada dos três algoritmos.
