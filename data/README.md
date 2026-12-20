# Dados

## Estrutura

- `data/raw/`: arquivos brutos, imutáveis, como recebidos da fonte.
  `datacovariate.xlsx` com as abas Brazil e Denmark, `data.xlsx` com a
  aba Amazon.
- `data/processed/`: CSVs gerados por `scripts/00_limpeza_dados.py`,
  mais `manifest.json` com contagens, colunas e hashes SHA256 do raw e
  do processed. Processed nunca é editado à mão.
- Experimentos leem só `data/processed/`.

## Cardinalidade após a limpeza

| Base | Brutas | Processadas | Entradas | Alvos |
|---|---:|---:|---:|---:|
| Brazil | 838 | 833 | 5 | 7 |
| Denmark | 464 | 185 | 5 | 4 |
| Amazon | 192 | 192 | 9 | 8 |

Auditoria de 19/12/2026: duplicatas exatas de linha completa removidas,
5 em Brazil e 279 em Denmark, sem ausências e sem quase duplicatas a
6 casas. Denmark bruta tinha contaminação esperada de 82,2% do teste
num split aleatório 70/30, com 171 de 185 grupos duplicados.

## Regras

1. Raw imutável, processed gerado por script, manifesto versionado.
2. Sem padronização no processed, escala dentro de cada fold.
3. Sem remoção de outlier. Violações de monotonicidade contadas no
   manifesto e tratadas como sensibilidade.
4. Fonte e licença de cada base registradas aqui antes da submissão,
   com DOI quando houver. Referência atual no código:
   10.2136/vzj2019.06.0063 e data.mendeley.com/datasets/c6zgvgtkyc/1,
   atribuição por base a confirmar.
