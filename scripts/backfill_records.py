#!/usr/bin/env python3
"""Rebuild rich per-fit JSON records from an existing benchmark run.

Usage, from the repository root:
    python3 scripts/backfill_records.py \
        papers/02_foundation_conductivity/results/tabicl_conductivity

Reads metrics_by_run.csv, predictions.csv and manifest.json in the
given folder and writes records/*.json in the run record schema.
Test rows come from the predictions file and train rows are the
complement within the dataset cardinality declared in the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_record import write_record


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--experiment", default="backfilled_benchmark")
    args = p.parse_args()

    metrics = pd.read_csv(args.results / "metrics_by_run.csv")
    preds = pd.read_csv(args.results / "predictions.csv")
    manifest_path = args.results / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) \
        if manifest_path.exists() else {}
    datasets = manifest.get("datasets", {})

    written = 0
    for _, row in metrics.iterrows():
        g = preds[(preds["dataset"] == row["dataset"])
                  & (preds["target"] == row["target"])
                  & (preds["model"] == row["model"])
                  & (preds["seed"] == row["seed"])].sort_values("row")
        if g.empty:
            print(f"Sem predicoes para {row['dataset']} {row['target']} "
                  f"{row['model']} seed{row['seed']}, pulando.")
            continue
        info = datasets.get(row["dataset"], {})
        n = info.get("n")
        test_rows = g["row"].astype(int).tolist()
        train_rows = [i for i in range(n) if i not in set(test_rows)] \
            if n else []
        try:
            params = json.loads(row.get("best_params") or "{}")
        except (TypeError, json.JSONDecodeError):
            params = {}
        write_record(
            args.results / "records",
            experiment=args.experiment, dataset=row["dataset"],
            target=row["target"], model=row["model"],
            seed=int(row["seed"]),
            feature_names=info.get("features", []),
            selected_features=info.get("features", []),
            model_params=params,
            metrics={k: float(row[k]) for k in
                     ("R2", "R", "RMSE", "MAE", "bias")
                     if k in row and pd.notna(row[k])},
            seconds=float(row.get("seconds", 0)),
            train_rows=train_rows, test_rows=test_rows,
            y_true=g["y_true"].to_numpy(), y_pred=g["y_pred"].to_numpy(),
            extra={"backfilled": True,
                   "reference": info.get("reference")})
        written += 1
    print(f"{written} registros escritos em {args.results / 'records'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
