# Simulador de Evacuação de Emergência em Ambientes Complexos

Simulador de evacuação em situações de emergência baseado em **Autômatos Celulares** discretos e **Teoria dos Grafos** (`networkx`). O projeto foi desenvolvido para apoiar a pesquisa acadêmica de Trabalho de Conclusão de Curso (TCC) na UFABC, realizando análises comparativas e estocásticas entre algoritmos de roteamento e tomada de decisão de pedestres.

---

## 🔬 Algoritmos Avaliados

1. **Dijkstra Reverso com Super-Nó Destino:** Menor caminho geométrico sob premissa estrita de fluxo livre de pedestres ($\mathcal{O}(N \log N)$).
2. **BEME (Balanced Evacuation for Multiple Exits):** Balanceamento global de carga entre múltiplas saídas com teto de capacidade $C_{\text{lim}} = \lceil NoP / NoE \rceil$, estruturas $LSDL$ e $GSDL$, e roteamento pelo menor caminho até a saída alocada.
3. **ECSSN (Evacuation with Concentric Safety Zones):** Roteamento ciente de risco por camadas concêntricas de segurança (MBFS ilimitado) e cascata de relaxamento em 3 níveis (Distância + Segurança + Densidade).
4. *(Baseline Interno)* **Bellman-Ford:** Menor caminho com penalidade estática de risco acumulada nas arestas.

---

## 📁 Documentação do Projeto

Toda a documentação técnica, relatórios experimentais, auditorias arquiteturais e especificações foram centralizadas no diretório [`docs/`](docs/README.md):

- 📖 **[Índice Geral da Documentação](docs/README.md)**
- 📐 **[Auditoria Arquitetural vs. Artigo em LaTeX](docs/refatoracao_algoritmos/02_auditoria_arquitetural_artigo.md)**
- 🛠️ **[Plano e Walkthrough da Refatoração](docs/refatoracao_algoritmos/03_walkthrough_implementacao.md)**
- 📊 **[Relatório Experimental do Cenário Escola (100 Repetições)](docs/benchmarks_e_experimentos/relatorio_escola_160_benchmark.md)**
- ⚙️ **[Especificação Técnica e Metodologia](docs/especificacoes/specs.md)**

---

## ⚡ Instalação e Execução

### Requisitos
- Python 3.10 ou superior
- Ambiente virtual (`venv`)

### Configuração do Ambiente
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Executar a Suíte de Testes
O projeto conta com ampla cobertura de testes unitários e de integração (329 testes):
```bash
.venv/bin/pytest
```

### Executar uma Simulação Individual
```bash
.venv/bin/python src/main.py --scenario src/config/scenarios/school_n160.yaml --algorithm dijkstra --seed 42 --plot
```
Opções para `--algorithm`: `dijkstra`, `beme`, `ecssn`, `bellman_ford`.

### Executar Validação Experimental
```bash
.venv/bin/python run_school_160_experiment.py
```
Os dados consolidados e gráficos estatísticos são salvos em `src/results/`.
