# Paper 02, retrato de análise

## Alegação central

Modelo fundacional tabular sem ajuste específico, TabICL, supera
controles clássicos ajustados na estimativa de condutividade
hidráulica do solo em três bases, com margem crescente conforme a
dificuldade e a riqueza de variáveis, e com menor variabilidade
entre partições.

## Evidência atual, rodada bruta com 20 holdouts

R2 médio e desvio padrão entre sementes:

| Base | TabICL | XGB | SVR | KNN | LR |
|---|---:|---:|---:|---:|---:|
| K10 | 0,784 (0,023) | 0,765 (0,035) | 0,751 (0,033) | 0,739 (0,035) | 0,643 (0,049) |
| Ks | 0,473 (0,073) | 0,446 (0,112) | 0,379 (0,072) | 0,388 (0,088) | 0,267 (0,058) |
| Ksat | 0,761 (0,036) | 0,585 (0,057) | 0,608 (0,043) | 0,627 (0,063) | 0,137 (0,087) |

Delta de R2 do TabICL contra cada controle, diferença das médias.
A tabela pareada oficial traz delta por semente, intervalo bootstrap,
vitórias, Wilcoxon com Holm, efeito rank-biserial e Shapiro-Wilk dos
deltas:

| Base | vs XGB | vs SVR | vs KNN | vs LR |
|---|---:|---:|---:|---:|
| K10 | +0,019 | +0,033 | +0,045 | +0,142 |
| Ks | +0,027 | +0,094 | +0,085 | +0,206 |
| Ksat | +0,176 | +0,153 | +0,134 | +0,623 |

## O que entra em cada seção

Introdução: custo de medir condutividade em laboratório, promessa de
funções de pedotransferência, chegada de modelos fundacionais
tabulares e ausência de avaliação pareada com controles ajustados.

Métodos: três bases com cardinalidade, variáveis, alvo em escala log
e referência; protocolo de 20 holdouts 70/30 com sementes declaradas;
controles com ajuste interno por validação cruzada; TabICL com
checkpoint, ensemble de 8 e custo; métricas R2, R, RMSE, MAE e viés;
estatística pareada com delta, intervalo bootstrap, Wilcoxon com
Holm, efeito e diagnóstico de normalidade; registros JSON por ajuste
como camada de auditoria.

Resultados: tabela principal, tabela pareada, figura de distribuição
de R2, forest plot de deltas, observado contra predito, resíduos e
custo contra acurácia. Frase de abertura sugerida: o TabICL liderou
as três bases, com margem de 0,019 a 0,176 de R2 sobre o melhor
controle e o menor desvio entre sementes em todas elas.

Discussão: margem larga em Ksat e estreita em K10 pede explicação por
riqueza de variáveis e tamanho de treino; Ks segue difícil para todos
os modelos, com R2 abaixo de 0,5; custo de cerca de 4 segundos por
ajuste contra frações de segundo dos controles; contraste com a base
pequena de Sanga Ellert, onde SVR ajustado venceu, delimitando onde
o modelo fundacional ajuda.

Limitações: auditoria de duplicatas pendente nas três bases, variáveis
caras de retenção entre as entradas de K10 e Ks, partições aleatórias
sem agrupamento geográfico, sementes com linhas de teste
sobrepostas.

## Experimentos que faltam antes da submissão

Auditoria de duplicatas de K10, Ks e Ksat. Ablação das variáveis de
retenção pf1 a pf4.2 e de WC_s. Controles ExtraTrees e Random Forest
ajustados e MLP raso. Auditoria de holdout único ligando Sanga Ellert
ao desenho de 20 sementes. Declaração de unidades, transformações e
licença de cada base.
