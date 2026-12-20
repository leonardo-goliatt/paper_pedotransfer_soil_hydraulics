# Protocolo de busca de literatura no OpenAlex

Objetivo: sustentar introdução e discussão dos papers 01 e 02 com
busca reproduzível, contagens registradas e triagem declarada.
Busca piloto executada em 20/12/2026 pelo conector OpenAlex.

## Consultas piloto e contagens

| Consulta | Registros |
|---|---:|
| pedotransfer function deep learning soil water retention | 1.361 |
| pedotransfer function machine learning hydraulic conductivity | 1.549 |
| tabular foundation model soil | 17.805 |
| TabPFN tabular data | 3.270 |
| data leakage duplicates machine learning benchmark | 33.766 |

Contagens brutas mostram que consulta ampla não serve para triagem.
O protocolo usa consultas estreitas por paper, com filtro de data e
ordenação por relevância e citações.

## Paper 01, retenção e profundidade

Consultas: "soil water retention curve deep neural network",
"pedotransfer function neural network depth", "water retention
pedotransfer machine learning benchmark", "duplicate data leakage
soil dataset". Janela de 2015 em diante, com clássicos anteriores
entrando por bola de neve das referências das bases.

## Paper 02, condutividade e modelo fundacional

Consultas: "saturated hydraulic conductivity pedotransfer machine
learning", "hydraulic conductivity Ksat prediction random forest",
"tabular foundation model regression benchmark", "TabICL OR TabPFN
small dataset", "in-context learning tabular regression". Janela de
2018 em diante para modelo fundacional e de 2015 em diante para
condutividade.

## Sementes obrigatórias

Referências das bases: 10.2136/vzj2019.06.0063,
10.5061/dryad.ph0b6k8, 10.2136/vzj2018.07.0141, 10.3390/w14111729 e
10.1007/s12665-026-12835-2. Bola de neve para trás nas referências e
para frente nos citantes, um nível, registrando origem de cada item.

## Triagem

Incluir: estudo empírico com base de solo, alvo hidráulico, métrica
de regressão e protocolo de validação declarado. Incluir também
benchmark de modelo fundacional tabular com base pequena e controle
clássico ajustado. Excluir: revisão sem dado novo fora da introdução,
alvo sem relação hidráulica, ausência de métrica comparável e
duplicata de registro no OpenAlex, mantendo a versão de periódico.

Triagem em duas passadas, título e resumo, depois texto completo
dos selecionados. Cada exclusão na segunda passada ganha motivo em
uma linha.

## Extração

Tabela com autores, ano, periódico, DOI, base, n, entradas, alvo,
modelos, validação, métrica principal, duplicatas auditadas sim ou
não, código disponível sim ou não e uso no manuscrito, introdução,
métodos, discussão ou contraste.

## Reprodutibilidade

Salvar JSON bruto de cada consulta com data, consulta, filtro e
contagem. Registrar versão do protocolo e mudanças de consulta com
motivo. Nenhuma referência entra no manuscrito sem DOI conferido no
registro do OpenAlex e autoria verificada item a item.
