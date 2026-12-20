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


LEGACY_KLOTAR_TEST = [
    2, 7, 9, 13, 14, 21, 24, 25, 30, 32, 33, 38, 41, 45, 50, 55, 56,
    57, 59, 64, 67, 68, 74, 76, 78, 81, 82, 83, 85, 88, 89, 95, 100,
    109, 110, 116, 119, 127, 130, 132, 135, 136, 137, 144, 145, 146,
    155, 156, 157, 158, 162, 172, 174, 177, 178, 179, 180, 185, 187,
    189, 190, 193, 194, 196, 201, 202, 206, 208, 210, 211, 213, 215,
    219, 221, 224, 233, 247, 248, 250, 252, 253, 256, 257, 263, 264,
    268, 277, 281, 285, 291, 297, 298, 301, 303, 305, 306, 307, 309,
    310, 313, 319, 321, 325, 326, 329, 331, 333, 335, 342, 347, 349,
    350, 352, 354, 360, 362, 372, 375, 377, 378, 379, 385, 393, 394,
    395, 396, 404, 405, 415, 426, 427, 439, 440, 447, 449]


def clean(name: str, df: pd.DataFrame, inputs: list, target: str,
          raw_file: Path, legacy_test: list | None = None) -> dict:
    raw_rows = len(df)
    df = df.copy()
    df["source_row"] = df.index.astype(int)
    if legacy_test is not None:
        df["legacy_test"] = df["source_row"].isin(legacy_test).astype(int)
    aux = ["source_row"] + (["legacy_test"] if legacy_test else [])
    df = df[inputs + [target] + aux].dropna(
        subset=inputs + [target]).reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=inputs + [target],
                            keep="first").reset_index(drop=True)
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
                              target, klotar,
                              legacy_test=LEGACY_KLOTAR_TEST))
    mehdi = RAW / "mehdi.xlsx"
    cols = ["Clay", "Silt", "Sand", "dg", "Sg", "OC", "Db", "Ksat", "WC_s"]
    dfm_all = pd.read_excel(mehdi, sheet_name="Metadata", header=1)
    dfm_all["source_row"] = dfm_all.index.astype(int)
    dfm_all.to_csv(OUT / "ksat_metadata.csv", index=False)
    dfm = dfm_all[cols]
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
