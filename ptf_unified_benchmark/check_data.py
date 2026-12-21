#!/usr/bin/env python3
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from data_loader import load_all

def row_keys(X):
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out", default="results_v4/audit")
    a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for name,d in load_all(a.processed_dir).items():
        X,Y=d["X"],d["Y"]
        keys=row_keys(X)
        n_unique=int(pd.Series(keys).nunique())
        repeated=int(len(X)-n_unique)
        dup_rows=int(d["frame"].duplicated().sum())
        rec={
            "dataset":name,"domain":d["domain"],"n_rows":len(X),
            "n_features":X.shape[1],"n_targets":Y.shape[1],
            "targets":"|".join(d["target_names"]),
            "n_unique_X":n_unique,"repeated_X_excess_rows":repeated,
            "exact_duplicate_rows":dup_rows,"file_sha256":d["file_sha256"],
        }
        rows.append(rec)
        print(f"{name:8s} X={X.shape!s:12s} Y={Y.shape!s:10s} "
              f"unique_X={n_unique:4d}/{len(X):4d} repeated_excess={repeated:4d} "
              f"targets={d['target_names']}")
    pd.DataFrame(rows).to_csv(out/"dataset_audit.csv",index=False)
    (out/"dataset_audit.json").write_text(json.dumps(rows,indent=2))
    print(f"\nAudit written to {out}")
if __name__=="__main__": main()
