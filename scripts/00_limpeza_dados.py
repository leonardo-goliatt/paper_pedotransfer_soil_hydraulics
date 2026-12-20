#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Limpeza das bases de retencao: raw imutavel, processed gerado.

Estrutura esperada na raiz do repo:

    data/raw/datacovariate.xlsx   Brazil e Denmark, abas homonimas
    data/raw/data.xlsx            Amazon
    data/processed/brazil.csv     gerado por este script
    data/processed/denmark.csv    gerado por este script
    data/processed/amazon.csv     gerado por este script
    data/processed/manifest.json  contagens, colunas e hashes

Uso:
    python3 scripts/00_limpeza_dados.py
    python3 scripts/00_limpeza_dados.py --raw-dir data/data_pedotransfer

Regras de limpeza, declaradas antes da rerodada:
1. Raw nunca e editado. Processed so nasce deste script.
2. Linhas com ausencia em entrada ou alvo saem, com contagem no manifesto.
3. Duplicatas exatas de linha completa saem, mantendo a primeira
   ocorrencia e a ordem original.
4. Sem padronizacao no processed: escala e ajustada dentro de cada fold.
5. Sem remocao de outlier e sem remocao por monotonicidade. Violacoes
   de monotonicidade sao contadas no manifesto e tratadas como
   sensibilidade nos experimentos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

BASES = {
    "brazil": ("datacovariate.xlsx", "Brazil", ["OM", "S", "Si", "Cl", "BD"]),
    "denmark": ("datacovariate.xlsx", "Denmark", ["OM", "S", "Si", "Cl", "BD"]),
    "amazon": ("data.xlsx", "Amazon",
               ["Clay", "Sand", "BD", "PR", "GMD", "MWD", "OM", "CEC", "T0"]),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def monotonicity_violations(df: pd.DataFrame, targets: list[str]) -> int:
    numbered = []
    for t in targets:
        m = re.search(r"(\d+(?:\.\d+)?)", str(t))
        if m:
            numbered.append((float(m.group(1)), t))
    if len(numbered) != len(targets) or len(targets) < 2:
        return -1
    ordered = [t for _, t in sorted(numbered)]
    vals = df[ordered].to_numpy(dtype=float)
    return int((vals[:, 1:] > vals[:, :-1] + 1e-12).any(axis=1).sum())


def clean(name: str, raw_dir: Path, out_dir: Path) -> dict:
    filename, sheet, inputs = BASES[name]
    raw_path = raw_dir / filename
    if not raw_path.exists():
        raise FileNotFoundError(f"{name}: nao achei {raw_path}")
    try:
        df = pd.read_excel(raw_path, sheet_name=sheet)
    except ValueError:
        sheets = pd.ExcelFile(raw_path).sheet_names
        raise SystemExit(
            f"{name}: aba '{sheet}' nao encontrada em {raw_path}. "
            f"Abas presentes: {sheets}. Arquivo copiado da pasta errada?")
    targets = [c for c in df.columns if c not in inputs]
    missing_cols = [c for c in inputs if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: entradas ausentes na planilha: {missing_cols}")

    n_raw = len(df)
    df = df.copy()
    df["source_row"] = df.index.astype(int)
    df = df[inputs + targets + ["source_row"]]
    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    n_after_missing = len(df)
    df = df.drop_duplicates(subset=inputs + targets, keep="first").reset_index(drop=True)

    out_path = out_dir / f"{name}.csv"
    df.to_csv(out_path, index=False)
    return {
        "base": name,
        "raw_file": str(raw_path),
        "raw_sha256": sha256(raw_path),
        "sheet": sheet,
        "inputs": inputs,
        "targets": targets,
        "rows_raw": int(n_raw),
        "rows_dropped_missing": n_missing,
        "rows_after_missing": int(n_after_missing),
        "duplicates_removed": int(n_after_missing - len(df)),
        "rows_processed": int(len(df)),
        "monotonicity_violations_processed": monotonicity_violations(df, targets),
        "processed_file": str(out_path),
        "processed_sha256": sha256(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw",
                        help="pasta dos xlsx brutos, padrao data/raw")
    parser.add_argument("--out-dir", default="data/processed",
                        help="pasta de saida, padrao data/processed")
    args = parser.parse_args()

    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    missing = [fn for fn, _, _ in BASES.values()
               if not (raw_dir / fn).exists()]
    if missing:
        raise SystemExit(
            "Arquivos brutos faltando em " + str(raw_dir) + ": "
            + ", ".join(sorted(set(missing)))
            + ". Copie os xlsx para data/raw e rode de novo.")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = [clean(name, raw_dir, out_dir) for name in BASES]
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for m in manifest:
        print(f"{m['base']}: {m['rows_raw']} brutas, "
              f"{m['duplicates_removed']} duplicatas removidas, "
              f"{m['rows_processed']} processadas, "
              f"{len(m['inputs'])} entradas, {len(m['targets'])} alvos")
    print(f"Manifesto gravado em {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
