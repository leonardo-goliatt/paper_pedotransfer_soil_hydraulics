# Análise do parecer externo, paper_dl_pedotransfer_function

Data: 19/12/2026. Parecer trazido por Leo, com recálculo dos 3.355 JSON,
benchmark exploratório Ridge e ExtraTrees em 20 partições e auditoria de
duplicatas. Números do parecer citados como relatados, ainda sem
replicação independente nesta rodada.

## Veredito

O parecer está certo na direção e converge com a decisão que Leo já
tomou na mesma noite: paper só de profundidade e falha, Brazil, Denmark
e Amazon. A reformulação sugerida, em quais condições profundidade
melhora função de pedotransferência, é a mesma pergunta do plano.

O fato novo e decisivo é a duplicação na Dinamarca: 464 registros, 185
linhas distintas, 279 excedentes, cerca de 82% dos registros de teste
com linha idêntica no treino nas partições reconstruídas, e ExtraTrees
caindo de R2 0,932 para 0,643 ao remover duplicatas exatas. O artigo
original de Kotlar et al. (2019) descreve 186 amostras, próximo das 185
únicas. Se confirmado, o resultado dinamarquês atual, M6 com R2 médio
0,898 e T150 com 0,905, mede memorização de duplicatas e fica congelado
como agrupamento inválido, no mesmo regime da correção do experimento
16 do paper do Amazonas. A leitura anterior, profundidade ajuda na
Dinamarca até saturar, cai até a rerodada limpa.

## O que o parecer acerta

1. Não submeter na configuração atual.
2. Colapso em Amazon é resultado, com número forte: M1 com predições
   todas zero em 784 de 800 combinações de alvo e repetição.
3. Baselines simples vencem em Amazon e na Dinamarca contaminada,
   ExtraTrees com R2 0,822 contra 0,624 da melhor rede em Amazon e
   redução de RMSE de cerca de 30,4%. Em Brazil a rede rasa lidera por
   pouco, 0,871 contra 0,856 do Ridge.
4. Sem padronização, early stopping inútil com paciência de 10.000 em
   5.000 épocas, Kruskal-Wallis sem pareamento e sem validação
   geográfica são problemas reais, já registrados no plano.
5. Título sugerido é bom: Does Neural Network Depth Improve Soil Water
   Retention Pedotransfer Functions? A Leakage-Controlled Benchmark
   Across Contrasting Soil Datasets.

## O que o parecer não resolve

1. Média de R2 entre alvos esconde o essencial. As tensões são
   correlacionadas e têm variâncias distintas, e o colapso pode morar
   num alvo só. Reportar por alvo, mais métrica agrupada padronizada.
2. Melhor arquitetura escolhida olhando o teste, M5, M1 e M6, infla o
   número da rede. Seleção dentro da validação interna ou curva de
   profundidade inteira, sem campeão pós-teste.
3. Benchmark exploratório sem garantia de mesmas partições entre rede,
   Ridge e ExtraTrees, e sem ajuste declarado dos baselines. Comparação
   publicável pede partições idênticas, ajuste aninhado e deltas
   pareados.
4. Validação por local ou perfil pede identificador que as planilhas
   atuais não trazem, Brazil e Denmark com 5 variáveis e Amazon com 9,
   sem ID de perfil. Recuperar da fonte ou declarar a limitação e usar
   transferência entre bases como braço externo.
5. Profundidade está confundida com receita: largura fixa de 100,
   parâmetros crescendo com camadas, 5.000 épocas em lote inteiro, sem
   escala e saída ReLU. Sem ablação, a falha é da receita, com
   atribuição a profundidade ainda por provar.
6. Lista de modelos longa demais dilui. Núcleo enxuto: Ridge, SVR,
   ExtraTrees, XGBoost, MLP rasa e a varredura M1 a M12. CatBoost e
   PTFs publicadas só se entrarem com custo baixo e papel claro.
7. Monotonicidade da curva de retenção é experimento secundário bom,
   fora do núcleo.

## Observação própria

Na leitura da planilha datacovariate.xlsx, a aba Brazil também mostra
linhas repetidas logo no início, as primeiras linhas reaparecem em
seguida. A auditoria de duplicatas precisa cobrir as três bases, com
linha completa, só entradas e entradas mais alvos, e quase duplicatas
por arredondamento. O parecer só declarou ausência de duplicatas
exatas em Amazon.

## Desenho revisado

- E0, auditoria e proveniência: duplicatas exatas e quase duplicatas,
  multiplicidade, contaminação esperada do teste, monotonicidade dos
  alvos, faixas e ausências, fonte e licença de cada base. Dinamarca
  volta a cerca de 185 amostras efetivas e todo número antigo dela fica
  congelado até a rerodada.
- E1, varredura de profundidade limpa: M1 a M12 nas três bases sem
  duplicata entre treino e teste, 5-fold repetido, métrica por alvo e
  agrupada, curva inteira reportada.
- E2, causa do colapso: padronização ligada e desligada, saída linear
  contra ReLU, parada por validação contra 5.000 épocas fixas.
- E3, baselines nas mesmas partições: Ridge, SVR, ExtraTrees, XGBoost
  e MLP rasa, ajuste aninhado, deltas pareados com intervalos.
- E4, transferência entre bases com tensões harmonizadas.
- E5, dose de vazamento, opcional e forte: reinjetar duplicatas em
  frações controladas e medir a inflação de R2 por fração de teste
  contaminado. Transforma o defeito da Dinamarca em contribuição
  quantificada, ligando este paper à auditoria de validação do paper
  unificado de condutividade sem fundir os dois.

## Densidade para publicar

O paper sustenta submissão se entregar quatro coisas juntas: curva de
profundidade limpa em três bases contrastantes, causa isolada do
colapso em Amazon, baselines fortes nas mesmas partições e inflação por
duplicata medida. Sem E0 e E2, volta a ser benchmark de arquitetura em
base pequena, o risco que Leo apontou no caso Ksat isolado.

## Auditoria rodada por Leo, 19/12/2026 às 23h08

Saída do auditoria_duplicatas.py na raiz do repo:

- Brazil: 838 linhas, 833 únicas, 5 excedentes, multiplicidade máxima
  2, contaminação esperada do teste de 0,8%.
- Denmark: 464 linhas, 185 únicas, 279 excedentes, multiplicidade
  máxima 5, contaminação esperada do teste de 82,2%.
- Amazon: 192 linhas, 192 únicas, 0 excedentes, contaminação 0,0%.

Leitura: o parecer se confirma ao dígito na Dinamarca. Os números
dinamarqueses atuais ficam invalidados como medida de generalização e
a base efetiva tem 185 amostras, tamanho comparável a Amazon com 192 e
muito abaixo de Brazil com 833. Brazil tem duplicação residual e
desprezível para o resultado, com remoção mesmo assim no protocolo
limpo. Amazon está limpa de duplicatas exatas, logo o colapso de M1
mora na receita de treino. Pendente de leitura o JSON completo da
auditoria, com duplicatas só nas entradas, quase duplicatas
arredondadas e violações de monotonicidade.

## JSON completo da auditoria, colado por Leo às 23h10

- Duplicatas só nas entradas igualam as de linha completa nas três
  bases: Brazil 833 únicas nos dois critérios, Denmark 185 nos dois,
  Amazon 192. Cópia exata integral, sem mesmo X com y diferente e sem
  conflito de rótulo. Remoção inequívoca.
- Quase duplicatas arredondadas a 6 casas: contagens idênticas às
  exatas. Sem duplicata escondida por arredondamento nessa precisão.
- Ausências: zero nas três bases.
- Denmark: 171 dos 185 grupos únicos têm duplicata, só 14 linhas
  aparecem uma vez, multiplicidade média de 2,51.
- Violações de monotonicidade da curva, contadas nas linhas brutas:
  Brazil 2 de 838, Denmark 4 de 464 com duplicatas inflando a
  contagem, Amazon 6 de 192, cerca de 3,1%. Ruído de medida pequeno e
  reportável, com sensibilidade removendo as linhas violadoras.
- Alvos: Brazil com 7 tensões, Denmark com 4, Amazon com 8. Comuns a
  Brazil e Denmark: T1, T10 e T150. Transferência E4 harmoniza esses
  três e declara o mapeamento para Amazon, cujas tensões chegam a
  T15000 em outra escala aparente.
- E0 fechado. Próxima decisão: motor da rerodada, Keras por
  continuidade com o experimento original ou MLP do scikit-learn por
  velocidade e reprodutibilidade, com saída ReLU e parada customizadas
  nos dois casos.
