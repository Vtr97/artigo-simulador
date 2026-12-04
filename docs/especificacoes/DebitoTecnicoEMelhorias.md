### debito técnico ###
1) [RESOLVIDO] Adicionar +1 no calculo do TET para refletir que o pedestre evacuou no tempo t+1 (Ele ocupa a saída no tick t e na transição para o tick t+1 ele é removido e evacuado, liberando a célula no passo t+1 e registrando sua evacuação em t+1).

2) A escolha da saída designada está atrelada ao algoritmo, isso acabou sendo um problema que ficou claro no ECSSN pois diferente do bellman ford que para cada saída (fonte) era aplicado o algoritmo e se obtia a distância entre essa saída e todos os nós(temos interesse em particula nos nós de pedestres). No ECSSN se aplica um multisource dijkstra com todas as saídas com custo = 0 e portanto se obtem o custo entre os nós e as saídas mas sem sabermos qual a saída em si

3) por conta do  débito tecnico 2) ao invés de se utilizar um multi source dijktra igual o paper, foi aplicado uma estratégia igual ao bellman forda de se aplicar nSaidas Dijkstras onde cada fonte é uma saída.

### Melhorias ###
