#!/usr/bin/env python3
"""Clean conductivity datasets into data/processed.

Usage, from the repository root:
    python3 scripts/02_limpeza_condutividade.py

Writes k10.csv, ks.csv, ksat.csv and manifest_conductivity.json.
Exact full-row duplicates are removed keeping first occurrence.
Repeated input vectors with different targets stay, and are counted
in the manifest, because grouped splitting handles them downstream.
Ksat target is stored as log10_Ksat.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(name: str, df: pd.DataFrame, inputs: list, target: str,
          raw_file: Path) -> dict:
    raw_rows = len(df)
    df = df[inputs + [target]].dropna().reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    input_groups = df.groupby(inputs, dropna=False).size()
    out_path = OUT / f"{name}.csv"
    df.to_csv(out_path, index=False)
    return {
        "dataset": name, "raw_file": str(raw_file.relative_to(ROOT)),
        "raw_sha256": sha256(raw_file), "raw_rows": int(raw_rows),
        "rows_after_dropna": int(before),
        "processed_rows": int(len(df)),
        "exact_duplicates_removed": int(before - len(df)),
        "unique_input_vectors": int(len(input_groups)),
        "repeated_input_rows": int(len(df) - len(input_groups)),
        "max_input_multiplicity": int(input_groups.max()),
        "inputs": inputs, "target": target,
        "processed_file": str(out_path.relative_to(ROOT)),
        "processed_sha256": sha256(out_path),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    klotar = RAW / "klotar.xlsx"
    dfk = pd.read_excel(klotar)
    dfk.columns = [c.replace("Ku", "K10") for c in dfk.columns]
    inputs_k = [c for c in dfk.columns if c not in ("K10", "Ks")]
    for target in ("K10", "Ks"):
        manifest.append(clean(target.lower(), dfk.copy(), inputs_k,
                              target, klotar))
    mehdi = RAW / "mehdi.xlsx"
    cols = ["Clay", "Silt", "Sand", "dg", "Sg", "OC", "Db", "Ksat", "WC_s"]
    dfm = pd.read_excel(mehdi, sheet_name="Metadata", header=1)[cols]
    dfm = dfm.rename(columns={"Ksat": "log10_Ksat"})
    dfm["log10_Ksat"] = np.log10(dfm["log10_Ksat"].to_numpy(float))
    manifest.append(clean("ksat", dfm,
                          [c for c in cols if c != "Ksat"],
                          "log10_Ksat", mehdi))
    (OUT / "manifest_conductivity.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))
    for entry in manifest:
        print(f"{entry['dataset']}: {entry['rows_after_dropna']} linhas, "
              f"{entry['processed_rows']} processadas, "
              f"{entry['exact_duplicates_removed']} duplicatas removidas, "
              f"{entry['unique_input_vectors']} vetores de entrada unicos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
