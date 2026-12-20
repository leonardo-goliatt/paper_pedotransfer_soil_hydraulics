# Protocolo pre-declarado da rerodada limpa

Paper de profundidade e falha, Brazil, Denmark e Amazon. Declarado em
19/12/2026, antes de qualquer rerodada, a partir da auditoria de
duplicatas rodada por Leo.

## Bases efetivas

- Brazil: 833 linhas únicas de 838, contaminação esperada de 0,8%.
- Denmark: 185 linhas únicas de 464, multiplicidade máxima 5,
  contaminação esperada de 82,2% no protocolo antigo.
- Amazon: 192 linhas, todas únicas.

Regra de limpeza: remover duplicatas exatas de linha completa nas três
bases e travar a base limpa com hash e contagem no manifesto. Números
antigos da Dinamarca ficam arquivados como protocolo contaminado, com
rótulo explícito, fora de qualquer tabela de generalização.

## E1, varredura de profundidade limpa

- Modelos M1 a M12, largura 100, dropout 0,05, nas três bases limpas.
- Validação: 5-fold estratificado por quantis do primeiro alvo,
  repetido 4 vezes, 20 ajustes por modelo e base, sementes fixas e
  declaradas.
- Padronização de entradas ajustada só no treino de cada fold.
- Métricas por alvo e agrupadas: R2, R, RMSE e MAE, com delta pareado
  entre profundidades vizinhas e contra M1.
- Curva de profundidade inteira reportada. Campeão escolhido em
  validação interna quando uma escolha única for necessária.

## E2, causa do colapso em Amazon

Ablação fatorial enxuta sobre M1, M4 e M8: padronização ligada e
desligada, saída linear contra ReLU, parada por validação interna
contra 5.000 épocas fixas. Leitura declarada: colapso que some com
padronização ou saída linear é falha de receita, colapso que persiste
em todas as células é falha de profundidade em n pequeno.

## E3, baselines nas mesmas partições

Ridge, SVR, ExtraTrees, XGBoost e MLP rasa, ajuste de hiperparâmetros
por CV interna só no treino, mesmas 20 partições do E1, deltas
pareados contra a melhor profundidade por validação interna.

## E4, transferência entre bases

Treino numa base e teste nas outras duas, com tensões harmonizadas
entre Brazil e Denmark e mapeamento declarado para Amazon. Sem
reajuste no destino, mais braço com recalibração linear de intercepto e
escala usando fração pequena do destino.

## E5, dose de vazamento

Reinjetar duplicatas exatas da Dinamarca em frações controladas do
teste, 0%, 20%, 40%, 60% e 82%, com ExtraTrees e M6, e medir a
inflação de R2 por fração contaminada. Curva de dose resposta fecha a
contribuição metodológica do paper.

## Estatística

Deltas pareados por partição com intervalos por bootstrap agrupado por
linha única. Sem Kruskal-Wallis sobre partições sobrepostas. Efeito e
intervalo na frente, valor p como apoio.
