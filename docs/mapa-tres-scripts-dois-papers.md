# Três scripts, quantos papers

Análise de 19/12/2026 à noite, a pedido de Leo.

## Mapa dos scripts

| Script | Pergunta | Bases ativas | Estado |
|---|---|---|---|
| pedotransfer_dl_simulation_v_0p1.py | Profundidade de rede densa ajuda ou machuca, e onde colapsa | Amazon, Brazil, Denmark, com Z3, Klotar e Mehdi comentados | M1 a M9 e M12, largura 100, dropout 0,05, saída ReLU, 100 rodadas, JSON salvos |
| pedotransfer_experiment_tabicl.py | Modelo fundacional tabular sem ajuste supera controles clássicos ajustados | Amazon, Brazil, Denmark, K10, Ks, Ksat | 20 holdouts, TabICL contra LR, SVR, KNN e XGB, rodada de Leo pendente |
| pedotransfer_experiment.py | XGBoost prevê os alvos | Amazon, Brazil, Denmark, K10, Ks, Ksat | Uma semente, XGB com 50 árvores e profundidade 3, gráficos interativos, sem métricas agregadas salvas |

## Veredito

Dois papers fortes, com um terceiro condicional.

Paper 1, retenção e profundidade: o script DL vira o núcleo, com
auditoria de duplicatas, rerodada limpa, ablação do colapso em Amazon,
baselines e dose de vazamento. XGBoost do script legado entra como
baseline, com parâmetros declarados.

Paper 2, condutividade e modelo fundacional: o braço K10, Ks e Ksat do
script TabICL se junta à Sanga Ellert no paper unificado já decidido,
com auditoria de holdout único. XGBoost entra de novo como controle.

O script legado sozinho sustenta zero paper: rodada única, modelo
único, sem agregação, com a Dinamarca contaminada dentro. O valor dele
é histórico e de receita de baseline.

## Terceiro paper condicional

O braço de retenção do TabICL, Amazon, Brazil e Denmark, pode virar
paper próprio com pergunta distinta: modelo fundacional por alvo
independente contra rede multi-saída na curva de retenção inteira, com
coerência física e monotonicidade como critério. Risco: mesmas bases e
alvos do paper 1, com leitura de fatiamento por revisor. Condições:
alegação disjunta, citação cruzada declarada e submissão sequencial.
Alternativa mais densa: fundir retenção e condutividade num paper
fundacional único de propriedades hidráulicas do solo, mantendo o total
em dois papers.

## Regra de alocação

Cada resultado mora num paper só. Tabela de baseline compartilhada
entre papers entra com citação ao paper de origem. Dinamarca limpa com
185 linhas em todos os usos futuros.
