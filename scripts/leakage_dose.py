#!/usr/bin/env python3
"""Leakage dose experiment for Paper 01.

Reinjects exact duplicates into cleaned retention data at declared
rates and measures metric inflation under random partitions.

Usage, from the repository root:
    python3 scripts/leakage_dose.py --dataset denmark
    python3 scripts/leakage_dose.py --dataset brazil --seeds 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
BASES = {
    "brazil": (["OM", "S", "Si", "Cl", "BD"],
               ["T0.6", "T1", "T3", "T5", "T10", "T20", "T150"]),
    "denmark": (["OM", "S", "Si", "Cl", "BD"],
                ["T0.1", "T1", "T10", "T150"]),
    "amazon": (["Clay", "Sand", "BD", "PR", "GMD", "MWD", "OM",
                "CEC", "T0"],
               ["T10", "T060", "T100", "T330", "T1000", "T3000",
                "T5000", "T15000"]),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="denmark",
                        choices=sorted(BASES))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--doses", default="0,0.25,0.5,1,1.5")
    args = parser.parse_args()
    inputs, targets = BASES[args.dataset]
    df = pd.read_csv(ROOT / "data/processed" / f"{args.dataset}.csv")
    out_dir = (ROOT / "papers/01_depth_failure_retention/results"
               / "leakage_dose")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dose in [float(d) for d in args.doses.split(",")]:
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            extra = int(round(dose * len(df)))
            if extra:
                idx = rng.choice(len(df), size=extra, replace=True)
                data = pd.concat([df, df.iloc[idx]],
                                 ignore_index=True)
            else:
                data = df
            train, test = train_test_split(data, test_size=0.3,
                                           random_state=seed)
            for target in targets:
                for name, model in (
                        ("LR", LinearRegression()),
                        ("SVR", make_pipeline(
                            StandardScaler(), SVR(C=10.0)))):
                    start = time.time()
                    model.fit(train[inputs], train[target])
                    pred = model.predict(test[inputs])
                    rows.append({
                        "dataset": args.dataset, "dose": dose,
                        "seed": seed, "target": target,
                        "model": name,
                        "r2": r2_score(test[target], pred),
                        "n_rows": len(data),
                        "runtime_s": time.time() - start})
        print(f"dose {dose}: done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "metrics_by_run.csv", index=False)
    summary = (frame.groupby(["dose", "model"])["r2"]
               .agg(["mean", "std", "count"]).reset_index())
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(
        {"dataset": args.dataset, "seeds": args.seeds,
         "doses": args.doses}, indent=2))
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
