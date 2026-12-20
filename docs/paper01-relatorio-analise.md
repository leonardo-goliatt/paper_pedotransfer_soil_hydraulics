# Paper 01, relatório de análise

Rodada limpa de retenção concluída na máquina de Leo em 20/12/2026,
20 holdouts 70/30, cinco modelos, 19 alvos, 1.900 ajustes. Bases
processadas sem duplicatas exatas: Brazil 833, Denmark 185 e
Amazon 192.

## Alegação central

Profundidade de rede densa, falha de treinamento e vazamento por
duplicatas explicam o desempenho aparente em funções de
pedotransferência de retenção. A remoção das duplicatas derruba o
R2 macro dinamarquês do TabICL de 0,936 para cerca de 0,677, queda
de cerca de 0,260, enquanto Amazon limpa reproduz 0,852 e Brazil
sobe de 0,863 para cerca de 0,881.

## R2 macro por base

| Base | TabICL | Melhor controle | Delta |
|---|---:|---:|---:|
| Amazon | 0,852 | SVR 0,823 | +0,029 |
| Brazil | 0,881 | LR 0,856 | +0,025 |
| Denmark | 0,677 | SVR 0,638 | +0,039 |

## TabICL por alvo contra o melhor controle

Amazon: T060 0,862 contra SVR 0,841; T10 0,910 contra 0,878;
T100 0,852 contra 0,824; T1000 0,840 contra 0,817; T15000 0,839
contra 0,821; T3000 0,837 contra 0,814; T330 0,844 contra 0,819;
T5000 0,828 contra 0,805. Liderança nos 8 alvos, delta de 0,018 a
0,031.

Brazil: T0.6 0,839 contra LR 0,800; T1 0,874 contra 0,841; T10
0,888 contra 0,868; T150 0,894 contra 0,876; T20 0,887 contra
0,869; T3 0,898 contra 0,872; T5 0,887 contra 0,864. Liderança nos
7 alvos, delta de 0,017 a 0,039, com regressão linear como controle
mais forte.

Denmark: T0.1 0,432 contra SVR 0,395; T1 0,783 contra 0,752; T10
0,757 contra LR 0,736; T150 0,734 contra LR 0,754. Liderança em 3
dos 4 alvos e derrota declarada em T150, delta de -0,020. T0.1 é o
alvo difícil para todos os modelos.

## Leitura

O vazamento dinamarquês está medido em dois modelos independentes,
TabICL com queda de cerca de 0,260 e ExtraTrees do parecer externo
de 0,932 para 0,643. A base limpa segue difícil, com n de 185,
treino perto de 129 linhas e desvio entre sementes de 0,05 a 0,10.
Amazon limpa e estável confirma que o colapso histórico da rede
rasa mora na receita de treinamento. Brazil mostra relação quase
linear bem capturada, com LR à frente dos demais controles.

## Estado dos experimentos

E0, auditoria de duplicatas, fechado. Braço TabICL limpo fechado,
com registros JSON reconstruíveis por backfill. E1, varredura de
profundidade M1 a M12, script pronto com teste curto pendente. E2,
ablação do colapso com receita original contra corrigida, script
pronto pela opção de receita. E3, controles clássicos, parcialmente
coberto pelo braço atual, faltam ExtraTrees, Random Forest e MLP
raso ajustados. E4, transferência entre bases com tensões comuns
T1, T10 e T150, pendente. E5, dose de vazamento com reinjeção
controlada de duplicatas, pendente e com desenho declarado.

## O que entra no manuscrito

Introdução com profundidade como promessa e duplicata como risco
silencioso. Métodos com auditoria, limpeza, protocolo pre-declarado
e registros por ajuste. Resultados com tabela macro, tabela por alvo,
queda dinamarquesa, curva de profundidade quando E1 fechar e dose
de vazamento quando E5 fechar. Discussão com receita contra
arquitetura, base pequena contra modelo fundacional e limite de
partição aleatória sem geografia. Limitações com identificadores de
perfil ausentes, tensões em escalas distintas entre bases e
monotonicidade violada em poucas linhas.

## Ressalvas

Macros calculadas das médias por alvo coladas por Leo, valores
exatos saem do analisador sobre metrics_by_run.csv. Brazil subiu com
a limpeza mesmo removendo 5 linhas, leitura contida por variação de
partição. Nenhuma alegação de profundidade fecha antes de E1 e E2.
