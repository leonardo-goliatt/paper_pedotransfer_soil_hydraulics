# Sequência de análise adaptada

Origem: `paper_glorise_stacking_analysis_v_0p1.py`, arquivo de Leo
com 1.086 linhas. A sequência dele vira o padrão dos dois papers,
com os ajustes abaixo.

## Sequência dele

Exploração com estatística descritiva em LaTeX, pairplot, mapa de
correlação e mapa geográfico. Leitura dos registros JSON por ajuste.
Métricas R2, R, RMSE, MAE, MAPE e A10. Gráficos de métricas por
modelo. Incerteza contra erro de referência. Índice de performance
ponderado com ranking. Frequência e Pareto de seleção de variáveis.
ANOVA com Tukey. Diagrama de Taylor. Importância de variáveis.
Distribuição de hiperparâmetros. Tabela média e desvio em LaTeX.
Arquivo LaTeX com todas as figuras. Dispersão da melhor rodada.

## O que entrou no paper 02

Métricas estendidas com MAPE e A10 por ajuste, índice de performance
sobre seis métricas, figura de incerteza com MAD do resíduo contra
RMSE, diagrama de Taylor por base e tabela ANOVA, somados a tabela
principal, tabela pareada, ranking, custo, distribuição de R2, delta
pareado, observado contra predito e resíduos que já existiam.

## Ajustes deliberados

ANOVA entra como diagnóstico e o Wilcoxon pareado segue principal,
porque os holdouts são os mesmos para todos os modelos e o desenho é
pareado. Tukey fica fora pelo mesmo motivo. Melhor rodada vira rodada
mediana, para a figura de dispersão não selecionar o acaso favorável.
Pairplot e mapa geográfico dependem de coordenadas e de cardinalidade
legível, entram quando a base tiver localização declarada.

## O que falta e depende de dado novo

Importância de variáveis e frequência de seleção pedem experimento
próprio, com importância por permutação ou SHAP gravada nos registros
JSON e seleção de variáveis dentro de cada partição. Hoje os registros
trazem o campo de importância vazio. Estatística descritiva e mapa de
correlação entram no analisador do paper 01 a partir dos CSVs
processados, e no paper 02 quando as bases de condutividade ganharem
CSV processado próprio.
