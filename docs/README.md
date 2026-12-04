# Documentação do Simulador de Evacuação de Emergência

Bem-vindo à documentação central do simulador de evacuação baseado em autômatos celulares e teoria dos grafos. Este diretório reúne todas as especificações técnicas, auditorias arquiteturais, registros de refatoração, relatórios experimentais e diagramas de modelagem.

---

## 🗂️ Estrutura de Navegação

```text
docs/
├── README.md                                    # Este documento (índice central)
│
├── refatoracao_algoritmos/                      # Documentação consolidada da refatoração
│   ├── 01_plano_refatoracao_algoritmos.md       # Plano formal aprovado (premissas e desenho)
│   ├── 02_auditoria_arquitetural_artigo.md      # Auditoria detalhada: artigo LaTeX vs. código
│   └── 03_walkthrough_implementacao.md          # Walkthrough de código, 329 testes e validação
│
├── benchmarks_e_experimentos/                   # Relatórios e análises estatísticas
│   └── relatorio_escola_160_benchmark.md        # Benchmark de 100 repetições (Escola, 160 agentes)
│
├── especificacoes/                              # Modelagem metodológica e especificações históricas
│   ├── specs.md                                 # Especificação técnica do sistema (PRD)
│   ├── metodologia.md                           # Metodologia e modelagem em grafos
│   ├── DEVELOPMENT_PLAN.md                      # Plano de desenvolvimento original
│   └── DebitoTecnicoEMelhorias.md               # Débitos técnicos e roadmap futuro
│
└── diagramas/                                   # Diagramas de arquitetura (Mermaid)
    ├── ClassDiagram.mmd                         # Diagrama de classes das entidades e motor
    └── SequenceDiagram.mmd                      # Diagrama de sequência do ciclo síncrono
```

---

## 📌 Guia dos Documentos

### 1. Refatoração e Fidelidade aos Algoritmos do Artigo

Esta seção documenta a refatoração que alinhou o simulador com a teoria do artigo acadêmico (Dijkstra, BEME e ECSSN):

- **[01. Plano de Refatoração dos Algoritmos](refatoracao_algoritmos/01_plano_refatoracao_algoritmos.md):**
  Apresenta as justificativas teóricas para a remoção da "evasão antecipada" dos algoritmos, o retorno ao fluxo livre estrito (Tabela 1 do artigo), a remoção do limite de camadas de segurança no ECSSN e a delegação de conflitos ao ambiente.
- **[02. Auditoria Arquitetural e Teórica](refatoracao_algoritmos/02_auditoria_arquitetural_artigo.md):**
  Confronto minucioso entre os pseudocódigos do artigo em LaTeX (Algoritmos 1, 2 e 3) e o código Python. Detalha o ciclo temporal síncrono de 4 passos e a execução atômica de movimentos em duas fases (*conveyor belt*) no motor de simulação.
- **[03. Walkthrough da Implementação](refatoracao_algoritmos/03_walkthrough_implementacao.md):**
  Guia técnico das alterações realizadas nos arquivos de código (`dijkstra.py`, `beme.py`, `ecssn.py`, `simulation_engine.py`), resumo da aprovação de todos os 329 testes (`pytest`) e dados comparativos de validação no cenário da escola.

### 2. Benchmarks e Experimentos Estatísticos

- **[Relatório Experimental: Cenário Escola (160 Pedestres — 100 Repetições)](benchmarks_e_experimentos/relatorio_escola_160_benchmark.md):**
  Análise estatística completa de 300 simulações (100 execuções para Bellman-Ford, Dijkstra e BEME). Inclui médias, desvios-padrão, medianas, quartis, intervalos de confiança a 95%, testes de normalidade (Shapiro-Wilk) e testes de hipótese não-paramétricos (Mann-Whitney U e Cliff's Delta), além de referências aos 10 gráficos gerados.

### 3. Especificações do Sistema

- **[Especificação Técnica do Projeto (PRD)](especificacoes/specs.md):**
  Requisitos funcionais, entidades (`Agent`, `Exit`, `Hazard`, `Obstacle`), conectividade de Moore (8 direções) e modelagem de pesos.
- **[Metodologia de Modelagem](especificacoes/metodologia.md):**
  Detalhamento da representação do ambiente em `networkx.DiGraph`, equações de pesos cardinais/diagonais e mapas de risco estáticos.
- **[Plano de Desenvolvimento Original](especificacoes/DEVELOPMENT_PLAN.md):**
  Fases originais de engenharia de software e marcos de entrega.
- **[Débito Técnico e Melhorias](especificacoes/DebitoTecnicoEMelhorias.md):**
  Catálogo de itens para evolução arquitetural futura.

### 4. Diagramas de Modelagem

- **[ClassDiagram.mmd](diagramas/ClassDiagram.mmd):**
  Diagrama de classes Mermaid ilustrando as relações entre `GridManager`, `IEvacuationAlgorithm`, `MovementArbitrator`, `SimulationEngine`, `Entity` e suas especializações.
- **[SequenceDiagram.mmd](diagramas/SequenceDiagram.mmd):**
  Diagrama de sequência Mermaid detalhando a interação entre `SimulationEngine`, os algoritmos de roteamento e o árbitro de movimento durante cada tick temporal.

---

## 🚀 Como Executar os Testes

Para validar a integridade de todos os componentes e algoritmos documentados:

```bash
# Executar todos os 329 testes unitários e de integração
.venv/bin/pytest
```
