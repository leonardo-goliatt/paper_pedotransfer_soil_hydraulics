# Estrutura por paper, proposta revisada de 19/12/2026

Decisão em discussão com Leo: tudo de apoio dentro de cada paper, com
dados e limpeza compartilhados.

## Princípio

Cada pasta de paper é autossuficiente para leitura, compartilhamento
com colega e submissão: manuscrito, scripts do experimento, resultados,
figuras e notas moram juntos. Fora dos papers ficam só os dados, raw e
processed, a limpeza, a auditoria e utilidades comuns pequenas.
Duplicar dados por paper cria deriva entre cópias e reabre o risco que
a auditoria fechou: Dinamarca limpa num paper e contaminada no outro.

## Árvore proposta

    data/
      raw/                 xlsx brutos, imutáveis
      processed/           CSVs limpos e manifest.json
      README.md            cardinalidade, regras, fonte e licença
    scripts/
      00_limpeza_dados.py
      01_auditoria_duplicatas.py
      shared/              métricas, partições, leitura do processed
    papers/
      01_depth_failure_retention/
        README.md          pergunta, alegação, estado, checklist
        manuscript/        texto, tabelas e figuras geradas
        scripts/           profundidade, colapso, baselines, dose
        results/           métricas e manifestos deste paper
        notes/             decisões e críticas deste paper
      02_foundation_conductivity/
        README.md
        manuscript/
        scripts/           TabICL, controles, ablações
        results/
        notes/
    docs/                  auditorias e protocolos transversais
    archive/               legado fora dos papers, com resultados do
                           protocolo contaminado rotulados

## Regras

1. Cada resultado mora num paper só, com tabela compartilhada citada
   a partir do paper de origem.
2. Script que serve aos dois papers mora em scripts/shared, com
   mudança registrada no README dos papers afetados. O TabICL se
   divide em versão de retenção e versão de condutividade dentro de
   cada paper, sobre o núcleo comum.
3. README de cada paper guarda pergunta, alegação candidata, estado
   dos experimentos e checklist de submissão.
4. Nome de pasta de paper em inglês, numerado pela ordem de submissão
   planejada. Terceiro paper condicional ganha pasta só quando existir.

## Convenção de nomes, dúvida de Leo em 19/12/2026

Número só na pasta do paper, 01 e 02, indicando o artigo. Scripts com
nome descritivo, sem número global, para 01 a 05 nunca serem lidos
como artigos. Experimentos dentro de cada paper com código E1, E2 e
seguintes, declarado no README do paper com o mapa script, resultado
e tabela ou figura alimentada. Numeração local de script, quando
ajudar a ordem de execução, recomeça dentro de cada paper e vale só
ali.
