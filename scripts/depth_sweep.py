#!/usr/bin/env python3
"""Paper 01, experiment E1: dense network depth sweep on clean data.

Reads data/processed/{brazil,denmark,amazon}.csv and fits networks
with 1 to 12 hidden layers of 100 units, dropout 0.05, Adam, full
batch, under repeated stratified 5-fold cross-validation.

Usage, from the repository root:
    python3 scripts/depth_sweep.py --quick
    python3 scripts/depth_sweep.py --datasets Amazon,Brazil,Denmark
    python3 scripts/depth_sweep.py --recipe original --datasets Amazon

Recipe corrected, the default, standardizes inputs and targets inside
each training fold, uses a linear output and early stopping on a
validation split of the training fold. Recipe original reproduces the
legacy setup, no scaling, ReLU output and fixed epochs, for the
collapse ablation E2.

Outputs in papers/01_depth_failure_retention/results/depth_sweep/:
metrics_by_run.csv, summary.csv and manifest.json. Existing rows are
kept with --resume, the default, so an interrupted sweep continues.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_record import write_record

BASES = {
    "Brazil": ("brazil.csv", ["OM", "S", "Si", "Cl", "BD"],
               ["T0.6", "T1", "T3", "T5", "T10", "T20", "T150"]),
    "Denmark": ("denmark.csv", ["OM", "S", "Si", "Cl", "BD"],
                ["T0.1", "T1", "T10", "T150"]),
    "Amazon": ("amazon.csv",
               ["Clay", "Sand", "BD", "PR", "GMD", "MWD", "OM", "CEC", "T0"],
               ["T10", "T060", "T100", "T330", "T1000", "T3000",
                "T5000", "T15000"]),
}


def build_model(depth: int, n_in: int, n_out: int, recipe: str, seed: int):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.layers.Input(shape=(n_in,))]
    for _ in range(depth):
        layers.append(tf.keras.layers.Dense(100, activation="relu"))
        layers.append(tf.keras.layers.Dropout(0.05))
    out_activation = "relu" if recipe == "original" else None
    layers.append(tf.keras.layers.Dense(n_out, activation=out_activation))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    return model


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="Amazon,Brazil,Denmark")
    p.add_argument("--depths", default="1,2,3,4,5,6,7,8,9,10,11,12")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--protocol", choices=["kfold", "holdout"],
                   default="kfold",
                   help="holdout matches the TabICL benchmark: "
                        "20 splits 70/30, seeds 0 to 19")
    p.add_argument("--epochs", type=int, default=5000)
    p.add_argument("--recipe", choices=["corrected", "original"],
                   default="corrected")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: Amazon, depths 1 and 4, 1 repeat, "
                        "50 epochs")
    p.add_argument("--output", type=Path,
                   default=ROOT / "papers/01_depth_failure_retention"
                           / "results/depth_sweep")
    args = p.parse_args()
    if args.quick:
        args.datasets, args.depths = "Amazon", "1,4"
        args.repeats, args.epochs = 1, 50

    try:
        import tensorflow as tf
    except ImportError:
        print("tensorflow nao instalado. Instale com: pip install tensorflow")
        return 1

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics_by_run.csv"
    done = set()
    rows: list[dict] = []
    if metrics_path.exists():
        old = pd.read_csv(metrics_path)
        rows = old.to_dict("records")
        done = {(r["dataset"], int(r["depth"]), int(r["repeat"]),
                 int(r["fold"]), r["recipe"]) for r in rows}
        print(f"Retomando: {len(done)} ajustes ja feitos.")

    for name in datasets:
        filename, inputs, targets = BASES[name]
        path = ROOT / "data/processed" / filename
        if not path.exists():
            print(f"Falta {path}. Rode scripts/00_limpeza_dados.py antes.")
            return 1
        df = pd.read_csv(path)
        X = df[inputs].to_numpy(float)
        Y = df[targets].to_numpy(float)
        bins = pd.qcut(df[targets].mean(axis=1), 5, labels=False,
                       duplicates="drop")
        print(f"{name}: n={len(df)}, entradas={len(inputs)}, "
              f"alvos={len(targets)}")
        if args.protocol == "holdout":
            splits = []
            for seed in range(20):
                tr, te = train_test_split(
                    np.arange(len(df)), test_size=0.3,
                    random_state=seed)
                splits.append((seed, 0, tr, te))
        else:
            splits = []
            for repeat in range(args.repeats):
                skf = StratifiedKFold(5, shuffle=True,
                                      random_state=repeat)
                for fold, (tr, te) in enumerate(skf.split(X, bins)):
                    splits.append((repeat, fold, tr, te))
        for repeat, fold, tr, te in splits:
            if True:
                for depth in depths:
                    key = (name, depth, repeat, fold, args.recipe)
                    if key in done:
                        continue
                    seed = 1000 * repeat + 10 * fold + depth
                    if args.recipe == "corrected":
                        sx, sy = StandardScaler(), StandardScaler()
                        Xtr = sx.fit_transform(X[tr])
                        Ytr = sy.fit_transform(Y[tr])
                        Xte = sx.transform(X[te])
                    else:
                        Xtr, Ytr, Xte = X[tr], Y[tr], X[te]
                    model = build_model(depth, X.shape[1], Y.shape[1],
                                        args.recipe, seed)
                    callbacks = []
                    fit_kw = {}
                    if args.recipe == "corrected":
                        callbacks.append(tf.keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=100,
                            restore_best_weights=True))
                        fit_kw["validation_split"] = 0.15
                    t0 = time.time()
                    hist = model.fit(
                        Xtr, Ytr, epochs=args.epochs,
                        batch_size=len(Xtr), verbose=0,
                        callbacks=callbacks, **fit_kw)
                    pred = model.predict(Xte, verbose=0)
                    if args.recipe == "corrected":
                        pred = sy.inverse_transform(pred)
                    row = {
                        "dataset": name, "depth": depth,
                        "repeat": repeat, "fold": fold,
                        "recipe": args.recipe,
                        "n_train": len(tr), "n_test": len(te),
                        "epochs_run": len(hist.history["loss"]),
                        "params": int(model.count_params()),
                        "zero_pred_fraction": float(np.mean(pred == 0)),
                        "seconds": round(time.time() - t0, 2),
                    }
                    for j, target in enumerate(targets):
                        row[f"r2_{target}"] = float(
                            r2_score(Y[te, j], pred[:, j]))
                        row[f"rmse_{target}"] = float(np.sqrt(
                            mean_squared_error(Y[te, j], pred[:, j])))
                        row[f"mae_{target}"] = float(
                            mean_absolute_error(Y[te, j], pred[:, j]))
                    r2s = [row[f"r2_{t}"] for t in targets]
                    row["r2_macro"] = float(np.mean(r2s))
                    for j, target in enumerate(targets):
                        write_record(
                            args.output / "records",
                            experiment="paper01_depth_sweep",
                            dataset=name, target=target,
                            model=f"M{depth}",
                            seed=1000 * repeat + 10 * fold + depth,
                            feature_names=inputs,
                            selected_features=inputs,
                            model_params={"depth": depth, "width": 100,
                                          "dropout": 0.05,
                                          "recipe": args.recipe,
                                          "epochs_run": row["epochs_run"],
                                          "params": row["params"]},
                            metrics={"R2": row[f"r2_{target}"],
                                     "RMSE": row[f"rmse_{target}"],
                                     "MAE": row[f"mae_{target}"],
                                     "R2_macro": row["r2_macro"],
                                     "zero_pred_fraction":
                                         row["zero_pred_fraction"]},
                            seconds=row["seconds"],
                            train_rows=tr.tolist(), test_rows=te.tolist(),
                            y_true=Y[te, j], y_pred=pred[:, j],
                            dataset_file=path,
                            extra={"repeat": repeat, "fold": fold})
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(metrics_path, index=False)
                    print(f"{name} M{depth} rep{repeat} fold{fold} "
                          f"R2macro={row['r2_macro']:.3f} "
                          f"epocas={row['epochs_run']} "
                          f"zeros={row['zero_pred_fraction']:.2f}",
                          flush=True)

    metrics = pd.DataFrame(rows)
    summary = (metrics.groupby(["dataset", "depth", "recipe"])
               .agg(fits=("r2_macro", "size"),
                    r2_macro_mean=("r2_macro", "mean"),
                    r2_macro_median=("r2_macro", "median"),
                    r2_macro_std=("r2_macro", "std"),
                    zero_pred_mean=("zero_pred_fraction", "mean"),
                    seconds_mean=("seconds", "mean"))
               .reset_index())
    summary.to_csv(args.output / "summary.csv", index=False)
    manifest = {"datasets": datasets, "depths": depths,
                "repeats": args.repeats, "epochs_max": args.epochs,
                "recipe": args.recipe,
                "tensorflow": tf.__version__,
                "fits_total": int(len(metrics))}
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2))
    print(summary.to_string(index=False))
    print(f"Resultados em {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
