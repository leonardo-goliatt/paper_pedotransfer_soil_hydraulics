"""Rich per-fit run record, one JSON per adjustment.

Format inspired by Leo's stacking records: dataset, features, target,
model, parameters, split, observed and predicted values, metrics,
residual uncertainty and feature importance in a single file. Train
and test matrices stay in the processed dataset, referenced by hash,
instead of being copied into every record.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def residual_uncertainty(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float).ravel()
    y_pred = np.asarray(y_pred, float).ravel()
    resid = y_pred - y_true
    median = float(np.median(resid))
    mad = float(np.median(np.abs(resid - median)))
    nonzero = y_true != 0
    mpe = float(np.mean(resid[nonzero] / y_true[nonzero]) * 100) \
        if nonzero.any() else None
    lo, hi = np.percentile(resid, [2.5, 97.5])
    return {
        "residual_median": median,
        "residual_mad": mad,
        "mean_percentage_error": mpe,
        "residual_interval_95": [float(lo), float(hi)],
        "residual_interval_95_width": float(hi - lo),
    }


def write_record(out_dir: Path, *, experiment: str, dataset: str,
                 target: str, model: str, seed: int,
                 feature_names: list, selected_features: list | None,
                 model_params: dict, metrics: dict, seconds: float,
                 train_rows: list, test_rows: list,
                 y_true, y_pred, dataset_file: Path | None = None,
                 feature_importance: dict | None = None,
                 extra: dict | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "experiment": experiment,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset,
        "dataset_file": str(dataset_file) if dataset_file else None,
        "dataset_sha256": sha256_file(dataset_file) if dataset_file else None,
        "target": target,
        "model_name": model,
        "seed": int(seed),
        "feature_names": list(feature_names),
        "selected_features": selected_features or list(feature_names),
        "number_of_features": len(selected_features or feature_names),
        "model_params": model_params,
        "split": {"train_rows": [int(i) for i in train_rows],
                  "test_rows": [int(i) for i in test_rows],
                  "n_train": len(train_rows), "n_test": len(test_rows)},
        "y_true": [float(v) for v in np.asarray(y_true).ravel()],
        "y_pred": [float(v) for v in np.asarray(y_pred).ravel()],
        "metrics": metrics,
        "uncertainty": residual_uncertainty(y_true, y_pred),
        "feature_importance": feature_importance,
        "seconds": float(seconds),
        "environment": {"python": sys.version.split()[0],
                        "platform": platform.platform()},
        "extra": extra or {},
    }
    safe = "".join(c if c.isalnum() or c in "-_" else "_"
                   for c in f"{dataset}_{target}_{model}_seed{seed}")
    path = out_dir / f"{safe}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return path
