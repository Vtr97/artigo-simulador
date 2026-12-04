# Relatório Experimental: Cenário Escola (160 Pedestres — 100 Repetições)

Este relatório consolida a análise experimental do cenário **Escola** (`school_n160`) simulado **100 vezes** para cada um dos três algoritmos de evacuação sob teste: **Bellman-Ford**, **Dijkstra** e **BEME**, totalizando **300 simulações discretas baseadas em grafos**.

---

## 1. Visão Geral e Parâmetros Experimentais

- **Cenário:** Escola Reduzida (`school_n160.yaml`), malha $42 \times 50$ células (células de $1\,\text{m} \times 1\,\text{m}$).
- **Topologia:** 16 salas de aula ($7 \times 9\,\text{m}$), corredores de $2\,\text{m}$ de largura, foco de risco estático na Sala 09 e 2 portas de evacuação de $2\,\text{m}$ de largura nas extremidades:
  - **Porta Oeste ($x=0$):** células $(0, 24)$ e $(0, 25)$.
  - **Porta Leste ($x=41$):** células $(41, 24)$ e $(41, 25)$.
- **População:** 160 pedestres distribuídos equilibradamente entre as salas (`school_balanced`, semente inicial 42).
- **Amostragem Estocástica:** 100 execuções independentes por algoritmo com variação na semente de arbitragem estocástica de células concorrentes (`MovementArbitrator`).
- **Métricas Coletadas:**
  - **TET** (*Total Evacuation Time*): tempo em ticks até a evacuação completa de todos os 160 agentes.
  - **MCE** (*Max Crowd at Exit*): maior pico instantâneo de pedestres direcionados a uma mesma saída.
  - **APS** (*Average Path Stretch*): razão entre o caminho percorrido e a distância teórica ideal.
  - **Avg Path Risk**: acúmulo de risco ao longo das rotas.
  - **CPU Exec Time**: tempo total de execução computacional do algoritmo (segundos).
  - **Divisão Oeste/Leste**: proporção de pedestres evacuados por cada conjunto de saídas.

---

## 2. Tabela de Consolidação Estatística ($N=100$)

| Métrica | Algoritmo | Média | Desvio Padrão ($\sigma$) | Mediana | $Q_{25}$ | $Q_{75}$ | Mínimo | Máximo | IC 95% ($\pm$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **TET (ticks)** | **Bellman-Ford** | 84,34 | 0,93 | 84,00 | 84,00 | 85,00 | 83,00 | 87,00 | 0,19 |
| | **Dijkstra** | **75,48** | 2,04 | **75,00** | 74,00 | 76,00 | **70,00** | **80,00** | 0,41 |
| | **BEME** | 87,58 | 12,45 | 84,00 | 76,75 | 97,25 | 73,00 | 114,00 | 2,47 |
| **MCE (agentes)** | **Bellman-Ford** | **40,00** | **0,00** | 40,00 | 40,00 | 40,00 | 40,00 | 40,00 | 0,00 |
| | **Dijkstra** | 40,85 | 0,36 | 41,00 | 41,00 | 41,00 | 40,00 | 41,00 | 0,07 |
| | **BEME** | 43,24 | 0,51 | 43,00 | 43,00 | 43,00 | 42,00 | 45,00 | 0,10 |
| **APS (stretch)** | **Bellman-Ford** | **1,5157** | **0,0000** | **1,5157** | 1,5157 | 1,5157 | 1,5157 | 1,5157 | 0,00 |
| | **Dijkstra** | 1,6865 | 0,0080 | 1,6863 | 1,6808 | 1,6912 | 1,6713 | 1,7087 | 0,0016 |
| | **BEME** | 1,6897 | 0,0099 | 1,6902 | 1,6830 | 1,6968 | 1,6606 | 1,7120 | 0,0020 |
| **CPU Time (s)** | **Bellman-Ford** | 1,4104 | 0,2614 | 1,3009 | 1,2538 | 1,4490 | 1,1612 | 2,2778 | 0,0519 |
| | **Dijkstra** | **0,0558** | **0,0085** | **0,0532** | 0,0514 | 0,0571 | **0,0463** | **0,0969** | 0,0017 |
| | **BEME** | 0,1786 | 0,0494 | 0,1664 | 0,1587 | 0,1799 | 0,1016 | 0,3892 | 0,0098 |
| **Porta Oeste** | **Bellman-Ford** | 80,00 (50%) | 0,00 | 80,00 | 80,00 | 80,00 | 80,00 | 80,00 | 0,00 |
| | **Dijkstra** | 80,00 (50%) | 0,00 | 80,00 | 80,00 | 80,00 | 80,00 | 80,00 | 0,00 |
| | **BEME** | 79,78 (49,9%) | 0,54 | 80,00 | 80,00 | 80,00 | 78,00 | 81,00 | 0,11 |

> [!NOTE]
> A taxa de evacuação foi de **100% em todas as 300 simulações** (`finalized = True`). A exposição média a riscos foi nula (`avg_path_risk = 0.0`) para todos os algoritmos, pois o foco de risco na Sala 09 foi isolado e contornado sem penetração.

---

## 3. Testes de Hipótese Estatística

Para verificar se as discrepâncias observadas entre os três algoritmos são estatisticamente significativas:

- **TET:** Kruskal-Wallis $H = 139{,}70$ ($p = 4{,}63 \times 10^{-31}$); ANOVA $F = 73{,}54$ ($p = 1{,}14 \times 10^{-26}$).
- **MCE:** Kruskal-Wallis $H = 273{,}15$ ($p = 4{,}87 \times 10^{-60}$); ANOVA $F = 2149{,}64$ ($p = 2{,}17 \times 10^{-177}$).
- **APS:** Kruskal-Wallis $H = 209{,}65$ ($p = 2{,}98 \times 10^{-46}$); ANOVA $F = 18327{,}72$ ($p = 8{,}12 \times 10^{-312}$).
- **CPU Time:** Kruskal-Wallis $H = 265{,}78$ ($p = 1{,}93 \times 10^{-58}$); ANOVA $F = 2377{,}35$ ($p = 1{,}75 \times 10^{-183}$).

### Testes Post-Hoc Pareados (Mann-Whitney U) para o TET:
1. **Dijkstra vs Bellman-Ford:** $U = 10000{,}0$, $p = 5{,}62 \times 10^{-35}$. Dijkstra é **significativamente mais rápido** que Bellman-Ford na evacuação (redução de $\sim 10{,}5\%$ no TET).
2. **Dijkstra vs BEME:** $U = 1730{,}0$, $p = 9{,}76 \times 10^{-16}$. Dijkstra é **significativamente superior** ao BEME em estabilidade e tempo total.
3. **Bellman-Ford vs BEME:** $U = 5055{,}0$, $p = 0{,}893$. As medianas de ambos são idênticas ($84{,}0$ ticks), porém o BEME possui variância substancialmente superior ($\sigma = 12{,}45$ vs $\sigma = 0{,}93$).

---

## 4. Análise Aprofundada dos Resultados

### 4.1 Desempenho de Evacuação (TET) e Dinâmica de Vazão

![Distribuição TET](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/01_tet_distribution.png)

![Dinâmica Temporal de Evacuação](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/06_evacuation_dynamics.png)

1. **Eficiência Superior do Dijkstra ($\mu = 75{,}48$ ticks):**
   - O Dijkstra concluiu a evacuação em média **8,86 ticks antes do Bellman-Ford** e **12,10 ticks antes do BEME**.
   - Conforme demonstrado no gráfico de dinâmica temporal, entre o tick 40 e 70, o Dijkstra sustenta uma vazão média de **2,3 a 2,5 pedestres/tick**, esvaziando a escola de forma contínua e sem filas residuais.
   - Isso ocorre porque o Dijkstra adota uma política de desvio local: quando a célula imediatamente à frente está bloqueada por outro pedestre, o algoritmo avalia os nós vizinhos que ainda reduzem a distância euclidiana à saída. Isso faz com que os pedestres ocupem simultaneamente as **duas faixas dos corredores de 2 metros**, dobrando a utilização da capacidade física da malha.

2. **Gargalo Estrutural do Bellman-Ford ($\mu = 84{,}34$ ticks, $\sigma = 0{,}93$):**
   - O Bellman-Ford calcula uma árvore estática de predecessores (`per_exit_pred`). Quando um pedestre encontra a célula da árvore ocupada, ele aguarda parado na mesma posição, ao invés de desviar para a faixa paralela livre.
   - Esse comportamento força a formação de **filas indianas rígidas** nos corredores. A vazão cai bruscamente após o tick 40 para apenas **1,5 pedestre/tick**, mantendo-se em um platô monótono até o tick 84.
   - Em contrapartida, a baixa flexibilidade torna o Bellman-Ford extremamente **previsível e determinístico**, apresentando o menor desvio padrão ($\sigma = 0{,}93$) e o menor APS ($1{,}5157$).

3. **Instabilidade e Cauda Longa do BEME ($\mu = 87{,}58$ ticks, $\sigma = 12{,}45$):**
   - O BEME divide a capacidade global equitativamente entre as 4 saídas ($160 / 4 = 40$ pedestres por célula de saída).
   - Como a topologia da escola possui corredores perpendiculares e portas estreitas de salas, a resolução estocástica de conflitos nas portas pode atrasar pedestres de uma sala específica. Quando pedestres atribuídos a uma saída sofrem retenção temporária, cria-se uma assimetria no fluxo, gerando uma **cauda longa** de evacuação (execuções que se estendem até 114 ticks).

---

### 4.2 Métricas de Aglomeração (MCE) e Alongamento de Rota (APS)

![Distribuição MCE](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/02_mce_distribution.png)

![Distribuição APS](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/03_aps_distribution.png)

- **MCE (Pico na Saída):**
  - Bellman-Ford manteve exatos **40 agentes** de pico em 100% das rodadas.
  - Dijkstra variou ligeiramente entre 40 e 41 agentes ($\mu = 40{,}85$).
  - BEME registrou pico médio de **43,24 agentes**, consequência da dinâmica de reagrupamento nas saídas.
- **APS (Alongamento do Caminho):**
  - O Bellman-Ford obteve APS de $1{,}5157$, pois seus pedestres nunca realizam movimentos de desvio lateral, seguindo a rota geométrica mais curta possível.
  - Dijkstra ($1{,}6865$) e BEME ($1{,}6897$) apresentaram um leve aumento de $\sim 11\%$ no APS, exatamente decorrente dos movimentos laterais e diagonais que os pedestres realizam nos corredores de 2 metros para contornar colegas parados. Esse desvio pontual aumenta ligeiramente a distância geométrica, mas **reduz drasticamente o tempo de espera no congestionamento**, explicando o ganho de velocidade do Dijkstra.

---

### 4.3 Custo Computacional (Tempo de Execução de CPU)

![Distribuição Tempo CPU](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/04_cpu_time_distribution.png)

- **Dijkstra:** Foi o algoritmo mais eficiente computacionalmente, com média de apenas **0,056 segundos** ($\sim 56\,\text{ms}$) por simulação completa.
- **BEME:** Apresentou média de **0,179 segundos**, cerca de $3{,}2\times$ o tempo do Dijkstra, devido à gestão do min-heap global de pareamento (GSDL).
- **Bellman-Ford:** Demandou em média **1,410 segundos**, sendo cerca de **25 vezes mais lento** que o Dijkstra. Como o Bellman-Ford itera $V-1$ vezes sobre todas as arestas do grafo para cada saída, seu custo de inicialização é assintoticamente desfavorável mesmo em malhas moderadas ($42 \times 50$).

---

### 4.4 Balanceamento de Carga entre Portas

![Balanceamento de Portas](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/07_exit_load_balancing.png)

Devido à simetria bilateral da planta da escola:
- **Bellman-Ford e Dijkstra:** Dividiram os 160 pedestres com precisão cirúrgica: exatamente **80 pedestres para a Porta Oeste (50%)** e **80 pedestres para a Porta Leste (50%)** em todas as 100 rodadas.
- **BEME:** Apresentou leve flutuação estocástica ($\mu = 79{,}8$ a Oeste e $80{,}2$ a Leste), confirmando que a distribuição de carga atinge o patamar ideal de equilíbrio em todos os métodos testados.

---

## 5. Visualização das Rotas no Grid (Trajetórias)

Os mapas espaciais abaixo comparam os caminhos percorridos pelos 160 pedestres nas salas e corredores:

````carousel
![Trajetórias Dijkstra](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/school_n160_dijkstra_rep0.png)
<!-- slide -->
![Trajetórias Bellman-Ford](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/school_n160_bellman_ford_rep0.png)
<!-- slide -->
![Trajetórias BEME](/home/vitin/.gemini/antigravity-cli/brain/42ddb87b-0b16-4aa1-8c8d-f5b465ad88b0/plots/school_n160_beme_rep0.png)
````

- **Dijkstra:** Mostra preenchimento bidimensional dos corredores (trajetórias paralelas e entrelaçadas), evitando afunilamento em linha única.
- **Bellman-Ford:** Mostra árvores de caminho mínimo estritas com ramificações lineares perfeitamente sobrepostas, convergindo em fila indiana.
- **BEME:** Mostra boa dispersão, com desvios locais nas interseções dos corredores principais.

---

## 6. Conclusões e Recomendações

1. **Algoritmo Recomendado para Ambientes com Corredores Largos ($\ge 2\,\text{m}$):**
   O **Dijkstra** é claramente o algoritmo mais eficiente, atingindo o menor TET ($75{,}48$ ticks), baixo desvio padrão ($\sigma = 2{,}04$) e tempo de computação irrisório ($56\,\text{ms}$). A sua capacidade de contorno de obstáculos móveis permite maximizar o fluxo efetivo nos corredores.

2. **Determinismo e Predictibilidade:**
   O **Bellman-Ford** oferece o menor APS e variância quase nula ($\sigma = 0{,}93$), sendo indicado para modelos teóricos onde o estrito respeito à rota estática é obrigatório, embora à custa de maior tempo de evacuação devido a filas indianas.

3. **Arquivos de Dados Gerados no Repositório:**
   - Dados brutos (300 linhas): [school_n160_100runs.csv](file:///home/vitin/ufabc/tcc/sim/src/results/school_n160_100runs.csv)
   - Tabela de sumário estatístico: [school_n160_summary.csv](file:///home/vitin/ufabc/tcc/sim/src/results/school_n160_summary.csv)
   - Pasta de gráficos em alta resolução: [src/results/plots/school_n160_100runs/](file:///home/vitin/ufabc/tcc/sim/src/results/plots/school_n160_100runs/)
