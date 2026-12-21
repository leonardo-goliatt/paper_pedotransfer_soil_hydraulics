#!/usr/bin/env python3
"""Canonical loader for the processed soil-hydraulic datasets.

This module reads ONLY data/processed/*.csv. It never calls legacy readers and
never creates train/test splits. The benchmark runner owns all splitting.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    filename: str
    domain: str
    features: tuple[str, ...]
    targets: tuple[str, ...]

SPECS = {
    "amazon": DatasetSpec(
        "amazon", "amazon.csv", "retention",
        ("Clay","Sand","BD","PR","GMD","MWD","OM","CEC","T0"),
        ("T060","T10","T100","T330","T1000","T3000","T5000","T15000"),
    ),
    "brazil": DatasetSpec(
        "brazil", "brazil.csv", "retention",
        ("OM","S","Si","Cl","BD"),
        ("T0.6","T1","T3","T5","T10","T20","T150"),
    ),
    "denmark": DatasetSpec(
        "denmark", "denmark.csv", "retention",
        ("OM","S","Si","Cl","BD"),
        ("T0.1","T1","T10","T150"),
    ),
    "k10": DatasetSpec(
        "k10", "k10.csv", "conductivity",
        ("HOR","Sand","Silt","Clay","OM","BD","pf1","pf2","pf3","pf4.2"),
        ("K10",),
    ),
    "ks": DatasetSpec(
        "ks", "ks.csv", "conductivity",
        ("HOR","Sand","Silt","Clay","OM","BD","pf1","pf2","pf3","pf4.2"),
        ("Ks",),
    ),
    "ksat": DatasetSpec(
        "ksat", "ksat.csv", "conductivity",
        ("Clay","Silt","Sand","dg","Sg","OC","Db","WC_s"),
        ("log10_Ksat",),
    ),
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def load_dataset(name: str, processed_dir: str | Path = "data/processed") -> dict:
    key = name.lower()
    if key not in SPECS:
        raise KeyError(f"Unknown dataset {name!r}. Choices: {', '.join(SPECS)}")
    spec = SPECS[key]
    path = Path(processed_dir) / spec.filename
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    df = pd.read_csv(path)
    expected = list(spec.features + spec.targets)
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        raise ValueError(f"{key}: missing expected columns: {missing}")
    if extra:
        raise ValueError(f"{key}: unexpected columns: {extra}")

    # Processed data are canonical: fail loudly rather than silently mutate them.
    if df[expected].isna().any().any():
        bad = df[expected].isna().sum()
        raise ValueError(f"{key}: NaNs found in processed data:\n{bad[bad > 0]}")
    if not all(np.issubdtype(df[c].dtype, np.number) for c in expected):
        bad = [c for c in expected if not np.issubdtype(df[c].dtype, np.number)]
        raise TypeError(f"{key}: non-numeric canonical columns: {bad}")

    X = df.loc[:, spec.features].to_numpy(dtype=np.float64, copy=True)
    Y = df.loc[:, spec.targets].to_numpy(dtype=np.float64, copy=True)

    return {
        "name": spec.name,
        "domain": spec.domain,
        "path": str(path.resolve()),
        "file_sha256": sha256_file(path),
        "n_rows": len(df),
        "feature_names": list(spec.features),
        "target_names": list(spec.targets),
        "X": X,
        "Y": Y,
        "frame": df,
    }

def load_all(processed_dir: str | Path = "data/processed") -> dict[str, dict]:
    return {name: load_dataset(name, processed_dir) for name in SPECS}
