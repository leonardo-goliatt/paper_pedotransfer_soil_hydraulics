# paper_dl_pedotransfer_function: organização e caminho de publicação

Repositório: https://github.com/LGoliatt/paper_dl_pedotransfer_function
Leitura em 19/12/2026, a partir das tabelas .tex e dos scripts do repo público.

## O que o experimento é

Varredura de profundidade de rede densa para função de pedotransferência:
modelos M1 a M12 com 1 a 12 camadas ocultas, 100 neurônios por camada,
dropout 0,05, ReLU nas ocultas e na saída, Adam, 5.000 épocas em lote
inteiro, divisão aleatória 70/30 repetida. Bases: Brazil, Denmark e
Amazon para retenção de água, mais Z3 (Tp, Tt, UCS), K10, Ks e Ksat em
scripts vizinhos.

## O que os resultados já mostram

- Brazil, theta5: rede rasa vence. M1 com R2 0,862 e RMSE 0,027,
  profundidade só piora, M12 com 0,810.
- Denmark, T150: profundidade ajuda até saturar. M1 com 0,787,
  M6 com 0,905, M7 a M12 estáveis perto de 0,90.
- Amazon, theta5000: instabilidade severa. M1 com R2 -39,964,
  M2 e M3 perto de -20, M4 com 0,760. M9 e M12 sem desvio padrão,
  sinal de rodada única ou agregação incompleta.
- Z3: M1 colapsa, R entre 0,210 e 0,232 nos três alvos, M2 em diante
  acima de 0,90, saturação entre 3 e 4 camadas.

Leitura publicável: profundidade ótima depende da base, ganho satura
cedo, e rede profunda sem escala nem parada adequada produz colapso
catastrófico em base pequena. Resultado de falha bem medido, no mesmo
espírito do benchmark TabICL de Ksat.

## Problemas que um revisor encontra hoje

1. Sem padronização de entradas e alvos. Saída ReLU com alvos em escalas
   muito diferentes e perda MSE conjunta favorecem o alvo maior.
2. Early stopping monitorando a perda de treino com paciência 10.000 em
   5.000 épocas: nunca para, não protege contra sobreajuste.
3. Sem baselines convencionais nas tabelas. O XGBoost existe em script
   separado e não entra na comparação.
4. Run_Experiment_Grasiele.py desconsiderado por decisão de Leo em
   19/12/2026. A leitura válida é a de read_data_pedotransfer.py:
   Amazon com 9 covariáveis de data.xlsx, Brazil e Denmark com
   5 variáveis de datacovariate.xlsx. O script desconsiderado vai
   para archive/ na reorganização, fora do caminho de reprodução.
5. Tabelas mostram um alvo por base, os demais alvos estão só nos JSON.
   Valores p com nan na coluna R. Legendas vazias, manuscrito em
   esqueleto, sem README, sem requirements, __pycache__ versionado,
   read_data_wang.py e read_data_z3.py com o mesmo tamanho.

## Destino de cada script atual

- pedotransfer_dl_simulation_v_0p1.py: núcleo do paper, vira
  scripts/02_varredura_profundidade.py na reorganização.
- pedotransfer_dl_analysis_v_0p1.py: análise, vira
  scripts/05_tabelas_figuras.py depois de enxugar.
- read_data_pedotransfer.py: leitura oficial, vira
  scripts/01_leitura_dicionario.py.
- pedotransfer_experiment.py: separado em archive/legacy_xgboost/.
  É exploração antiga com XGBoost, rodada única, gráficos interativos
  e importação das bases Z3, Klotar e Mehdi que ficaram fora do paper.
  O baseline XGBoost do experimento E3 nasce limpo em
  scripts/03_baselines.py, sem herdar esse script.
- Run_Experiment_Grasiele.py: archive/, desconsiderado por Leo.
- read_data_z3.py, read_data_wang.py, read_data_klotar.py e
  read_data_mehdi.py: archive/ junto com as bases fora do paper.
- util/metrics.py: revisar e absorver o que for usado nos scripts
  numerados, resto para archive/.

## Organização proposta do repositório

- README.md na raiz: pergunta, bases com fonte e licença, modelos,
  comando de reprodução, mapa de pastas, status de cada resultado.
- data/ com dicionário de variáveis por base, entrada, alvo, unidade.
- scripts/ numerados: 01 leitura e dicionário, 02 varredura de
  profundidade, 03 baselines, 04 transferência entre bases,
  05 tabelas e figuras do paper.
- results/ com JSON por rodada e agregados em CSV, sem figura solta
  na raiz.
- paper/ com main.tex, tabelas geradas dos agregados e figuras finais.
- archive/ para Z3, K10, Ks e Ksat se ficarem fora do paper, com aviso.

## Melhorias de experimento, em ordem

1. Arquivar Run_Experiment_Grasiele.py e declarar
   read_data_pedotransfer.py como leitura oficial das três bases.
2. Padronização dentro de cada fold, alvo transformado quando fizer
   sentido físico, parada por validação interna.
3. Protocolo único com o paper de Ksat: 5-fold estratificado repetido,
   métrica agrupada fora da amostra, deltas pareados.
4. Baselines nas mesmas partições: SVR, RF, XGBoost, MLP rasa e TabICL.
5. Varredura conjunta de profundidade e largura, com custo em tempo e
   parâmetros ao lado do erro.
6. Todos os alvos de retenção reportados, com restrição física de
   monotonicidade da curva de retenção como experimento declarado.
7. Transferência entre bases: treinar em Brazil e testar em Denmark e
   Amazon, e o inverso. É a pergunta que a literatura de
   pedotransferência realmente faz.
8. Incerteza por ensemble de sementes e intervalos por repetição,
   sem teste t ingênuo sobre partições sobrepostas.

## Decisão fechada

Leo decidiu em 19/12/2026: paper só de profundidade e falha, com
Brazil, Denmark e Amazon. O benchmark TabICL de Ksat segue como paper
separado. Z3, K10, Ks e Ksat ficam fora deste paper e vão para
archive/ na reorganização.

## Estrutura do paper

Título de trabalho: Depth saturation and catastrophic failure of deep
pedotransfer networks on small soil datasets.

Perguntas:
1. Quanto a profundidade ajuda ou machuca em cada base, sob validação
   repetida honesta?
2. O colapso em Amazon vem de profundidade, de escala ou de parada?
3. Rede profunda supera baselines clássicos nas mesmas partições?
4. O que transfere entre bases e o que é assinatura local?

Experimentos:
- E1, varredura de profundidade M1 a M12 refeita sob 5-fold
  estratificado repetido, métrica agrupada fora da amostra.
- E2, ablação de causa: padronização ligada e desligada, parada por
  validação contra 5.000 épocas fixas, saída linear contra ReLU.
- E3, baselines nas mesmas partições: SVR, RF, XGBoost e MLP rasa.
- E4, transferência entre bases, treino numa e teste nas outras duas.

Seções: introdução com a pergunta de profundidade em base pequena,
bases e dicionário de variáveis, protocolo, resultados por base,
causa do colapso, transferência, discussão com custo computacional,
conclusão com recomendação prática de profundidade por tamanho de base.

## Revisão após parecer externo, 19/12/2026 à noite

Parecer trazido por Leo converge com a decisão de profundidade e falha
e traz fato novo relatado: Dinamarca com 464 registros e 185 linhas
distintas, 279 excedentes, cerca de 82% do teste com linha idêntica no
treino, ExtraTrees caindo de R2 0,932 para 0,643 sem duplicatas, contra
186 amostras em Kotlar et al. (2019). Números dinamarqueses atuais
congelados até replicação e rerodada limpa. Análise completa em
analise-parecer-2026-12-19.md, na mesma pasta. Desenho ganha E0 de
auditoria de duplicatas nas três bases, pois Brazil também mostra
linhas repetidas no início da planilha, e E5 opcional de dose de
vazamento, reinjetando duplicatas em frações controladas para medir a
inflação de R2. Script de auditoria pronto para Leo rodar na raiz do
repo: auditoria_duplicatas.py, grava JSON e CSV, sem treinar modelo.

## E0 fechado para duplicatas exatas, 19/12/2026 às 23h08

Rodada de Leo confirmou: Brazil 838 linhas e 833 únicas, contaminação
esperada de 0,8%; Denmark 464 linhas e 185 únicas, multiplicidade
máxima 5, contaminação de 82,2%; Amazon 192 linhas todas únicas.
Tamanhos efetivos para o desenho: Brazil 833, Denmark 185, Amazon 192.
Protocolo limpo pre-declarado em protocolo-rerodada-limpa.md.

## Estrutura raw e processed, proposta de Leo em 19/12/2026 às 23h13

Leo propôs pasta data com dados brutos, script de limpeza e uso do
processed nos experimentos. Aprovado no desenho: data/raw imutável com
os xlsx, data/processed com CSVs gerados e manifest.json com hashes,
scripts/00_limpeza_dados.py como único caminho de geração. Script
preparado e testado com dados sintéticos em
~/workspace/pedotransfer_dl_organizacao/00_limpeza_dados.py, junto com
data-README.md. Movimentação dos arquivos no repo e push pendentes de
Leo.
