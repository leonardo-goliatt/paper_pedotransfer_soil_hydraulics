"""Auditoria de duplicatas de retencao e condutividade.

Uso, na raiz do repo paper_dl_pedotransfer_function:
    python3 auditoria_duplicatas.py

Le as planilhas oficiais, sem treinar modelo nenhum, e grava
auditoria_duplicatas.json e auditoria_duplicatas.csv na pasta atual.
Para cada base reporta linhas, linhas unicas, excedentes, multiplicidade
maxima, duplicatas so nas entradas, quase duplicatas apos arredondar a
6 casas, contaminacao esperada do teste num split aleatorio 70/30 e
violacoes de monotonicidade dos alvos ordenados por tensao crescente,
quando os nomes dos alvos permitirem ordenar.
"""

import csv
import json
import re
from pathlib import Path

import pandas as pd

BASES = {
    "Brazil": ("data/raw/datacovariate.xlsx",
               ["OM", "S", "Si", "Cl", "BD"]),
    "Denmark": ("data/raw/datacovariate.xlsx",
                ["OM", "S", "Si", "Cl", "BD"]),
    "Amazon": ("data/raw/data.xlsx",
               ["Clay", "Sand", "BD", "PR", "GMD", "MWD", "OM", "CEC", "T0"]),
}


def contamination(groups, test_frac=0.3):
    """Fracao esperada de linhas de teste com gemea exata no treino.

    groups: tamanhos dos grupos de linhas identicas. Para uma linha de
    teste num grupo de tamanho k, a chance de nenhuma gemea cair no
    treino e aproximadamente test_frac**(k-1).
    """
    total = sum(groups)
    expected = 0.0
    for k in groups:
        expected += k * (1.0 - test_frac ** (k - 1))
    return expected / total if total else 0.0


def audit(name, path, inputs, df=None, targets=None):
    if df is None:
        df = pd.read_excel(path, sheet_name=name)
    raw_rows = len(df)
    df = df.dropna()
    if targets is None:
        targets = [c for c in df.columns if c not in inputs]
    df = df[inputs + targets]

    full_groups = df.groupby(list(df.columns), dropna=False).size()
    input_groups = df.groupby(inputs, dropna=False).size()
    rounded = df.round(6)
    rounded_groups = rounded.groupby(list(rounded.columns),
                                     dropna=False).size()

    # Monotonicidade: theta deve cair quando a tensao sobe. Ordena os
    # alvos pelo numero no nome, quando todos tiverem numero.
    mono = None
    numbered = []
    for t in targets:
        m = re.search(r"(\d+(?:\.\d+)?)", str(t))
        if m:
            numbered.append((float(m.group(1)), t))
    if len(numbered) == len(targets) and len(targets) > 1:
        ordered = [t for _, t in sorted(numbered)]
        vals = df[ordered].to_numpy()
        mono = int((vals[:, 1:] > vals[:, :-1] + 1e-12).any(axis=1).sum())

    return {
        "base": name,
        "arquivo": path,
        "linhas_brutas": int(raw_rows),
        "linhas_sem_ausentes": int(len(df)),
        "entradas": inputs,
        "alvos": targets,
        "linhas_unicas_completas": int(len(full_groups)),
        "excedentes_completos": int(len(df) - len(full_groups)),
        "grupos_com_duplicata": int((full_groups > 1).sum()),
        "multiplicidade_maxima": int(full_groups.max()),
        "linhas_unicas_so_entradas": int(len(input_groups)),
        "excedentes_so_entradas": int(len(df) - len(input_groups)),
        "linhas_unicas_arredondadas_6": int(len(rounded_groups)),
        "contaminacao_esperada_teste_70_30": round(
            contamination(full_groups.tolist()), 4),
        "linhas_com_violacao_monotonicidade": mono,
        "ausentes_por_coluna": {},
    }


def main():
    results = []
    for name, (path, inputs) in BASES.items():
        if not Path(path).exists():
            print(f"{name}: arquivo nao encontrado, {path}")
            continue
        r = audit(name, path, inputs)
        results.append(r)
        print(f"{name}: {r['linhas_sem_ausentes']} linhas, "
              f"{r['linhas_unicas_completas']} unicas, "
              f"{r['excedentes_completos']} excedentes, "
              f"multiplicidade maxima {r['multiplicidade_maxima']}, "
              f"contaminacao esperada do teste "
              f"{r['contaminacao_esperada_teste_70_30']:.1%}")
    # Condutividade: K10 e Ks do Klotar, Ksat do Mehdi.
    klotar = Path("data/raw/klotar.xlsx")
    if klotar.exists():
        dfk = pd.read_excel(klotar)
        dfk.columns = [c.replace("Ku", "K10") for c in dfk.columns]
        inputs_k = [c for c in dfk.columns if c not in ("K10", "Ks")]
        for target in ("K10", "Ks"):
            r = audit(target, str(klotar), inputs_k,
                      df=dfk.copy(), targets=[target])
            results.append(r)
            print(f"{target}: {r['linhas_sem_ausentes']} linhas, "
                  f"{r['linhas_unicas_completas']} unicas, "
                  f"{r['excedentes_completos']} excedentes, "
                  f"multiplicidade maxima {r['multiplicidade_maxima']}, "
                  f"contaminacao esperada do teste "
                  f"{r['contaminacao_esperada_teste_70_30']:.1%}")
    else:
        print(f"K10/Ks: arquivo nao encontrado, {klotar}")
    mehdi = Path("data/raw/mehdi.xlsx")
    if mehdi.exists():
        cols = ["Clay", "Silt", "Sand", "dg", "Sg", "OC", "Db",
                "Ksat", "WC_s"]
        dfm_all = pd.read_excel(mehdi, sheet_name="Metadata", header=1)
        complete = dfm_all.dropna(subset=cols)
        print(f"Ksat planilha inteira: {len(complete)} linhas completas "
              f"nas colunas do modelo, "
              f"{complete.drop_duplicates().shape[0]} unicas em todas "
              f"as {complete.shape[1]} colunas")
        dfm = dfm_all[cols]
        r = audit("Ksat", str(mehdi), [c for c in cols if c != "Ksat"],
                  df=dfm, targets=["Ksat"])
        results.append(r)
        print(f"Ksat: {r['linhas_sem_ausentes']} linhas, "
              f"{r['linhas_unicas_completas']} unicas, "
              f"{r['excedentes_completos']} excedentes, "
              f"multiplicidade maxima {r['multiplicidade_maxima']}, "
              f"contaminacao esperada do teste "
              f"{r['contaminacao_esperada_teste_70_30']:.1%}")
    else:
        print(f"Ksat: arquivo nao encontrado, {mehdi}")
    Path("auditoria_duplicatas.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8")
    flat = [{k: v for k, v in r.items()
             if not isinstance(v, (list, dict))} for r in results]
    if flat:
        with open("auditoria_duplicatas.csv", "w", newline="",
                  encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print("Gravados auditoria_duplicatas.json e auditoria_duplicatas.csv")


if __name__ == "__main__":
    main()
