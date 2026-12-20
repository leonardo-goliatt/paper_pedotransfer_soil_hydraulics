# Análise dos resultados TabICL, rodada de Leo em 19/12/2026

Arquivos: manifest.json, metrics_by_run.csv com 2.200 linhas,
summary.csv com 110 linhas e predictions com 327.600 linhas. Rodada
completa: 22 alvos, 5 modelos, 20 sementes, holdout 70/30. Modelos
TabICL, LR, SVR, KNN e XGB, SVR e KNN com ajuste por CV interna.

## Cardinalidade real das bases de condutividade

O manifesto corrige os números usados no planejamento: K10 e Ks têm
451 linhas cada, com 315 de treino e 136 de teste, e Ksat do Mehdi tem
718 linhas, com 502 de treino e 216 de teste. Os valores 315 e 502
eram tamanhos de treino tomados como total.

## Resultado principal

TabICL vence os 22 alvos pela média de R2 nas 20 sementes e lidera as
seis bases na média macro entre alvos.

| Base | n | TabICL | Melhor controle | Delta pareado contra o melhor controle por par |
|---|---:|---:|---|---:|
| Amazon | 192 | 0,852 | SVR 0,827 | +0,015, vitória em 76% dos pares |
| Brazil | 838 brutas | 0,863 | LR 0,840 | +0,017, vitória em 98% |
| Denmark | 464 brutas | 0,936 | KNN 0,924 | +0,011, vitória em 65%, contaminado |
| K10 | 451 | 0,784 | XGB 0,765 | +0,012, vitória em 75% |
| Ks | 451 | 0,473 | XGB 0,446 | +0,009, vitória em 50% |
| Ksat | 718 | 0,761 | KNN 0,627 | +0,117, vitória em 100% |

Contra cada controle separadamente, TabICL fica à frente em todas as
bases. O contraste com a Sanga Ellert, onde o SVR ajustado venceu com
n de 105, sugere efeito de tamanho amostral e de riqueza de variáveis:
aqui os treinos vão de 134 a 586 linhas.

## Leitura por bloco

Retenção: Amazon com R2 macro de 0,852 supera a melhor rede densa do
parecer, 0,628, e o ExtraTrees exploratório, 0,822. Brazil com 0,863
empata com a rede rasa, 0,857 a 0,871 conforme o recorte. Denmark com
0,936 está contaminada pelas duplicatas e sai da leitura até a
rerodada com 185 linhas. KNN colado no TabICL na Dinamarca é assinatura
de memorização de duplicata.

Condutividade: Ksat é o resultado mais forte e o mais suspeito, delta
de +0,117 contra o melhor controle em todos os pares. Ks é o alvo
difícil, R2 de 0,473 e empate em vitórias contra o melhor controle.
K10 fica no meio, 0,784 com delta pequeno.

Custo: TabICL entre 1,0 e 2,8 segundos por ajuste em CPU, contra
centésimos do XGB e cerca de 0,4 a 1,3 do SVR ajustado. Viável para o
protocolo completo, com custo declarado no paper.

## Ressalvas antes de virar alegação

1. Denmark e Brazil rodaram nas bases brutas. Rerodar retenção no
   processed, Denmark com 185 e Brazil com 833.
2. Duplicatas de K10, Ks e Ksat ainda sem auditoria. O delta gigante
   de Ksat pede essa checagem primeiro.
3. Entradas caras ou derivadas: K10 e Ks usam pf1, pf2, pf3 e pf4.2,
   pontos da curva de retenção, e Ksat usa WC_s. Ablação sem essas
   variáveis separa pedotransferência prática de teto com ensaio caro.
4. Controles sem ExtraTrees e Random Forest ajustados, que venceram no
   benchmark exploratório do parecer. XGB com parâmetros fixos do
   script legado.
5. HOR em Klotar entra como número, codificação a declarar.
6. Predições negativas só nos alvos em log de condutividade, onde são
   legítimas. Retenção sem negativas do TabICL.

## Efeito no desenho dos papers

O braço de retenção do TabICL ganha força como terceiro paper
condicional, com vitória nos 19 alvos de retenção. O braço de
condutividade fortalece o paper unificado, com a pergunta de tamanho
amostral ligando Sanga Ellert, K10, Ks e Ksat.

## Congelamento por duplicatas, observação de Leo às 23h15

A rodada usou as bases brutas. Denmark fica congelada como protocolo
contaminado, Brazil muda pouco com 5 duplicatas em 838 e Amazon está
limpa. Condutividade segue sem auditoria, então K10, Ks e Ksat ficam
como resultado provisório. Variante do script lendo data/processed
preparada em pedotransfer_experiment_tabicl_processed.py, mesmas
sementes e modelos, saída em results_tabicl_processed, para o delta
contaminado contra limpo sair pareado e alimentar o braço E5 de dose
de vazamento.
