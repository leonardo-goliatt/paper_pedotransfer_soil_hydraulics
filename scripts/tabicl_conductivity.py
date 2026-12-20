#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pedotransfer_experiment adaptado para TabICL.

Mesmas bases e alvos do pedotransfer_experiment.py original
(Amazon, Brazil, Denmark, K10, Ks e Ksat), com TabICL no lugar do
XGBoost como modelo principal. LR, SVR, KNN e XGBoost entram
como controles nas mesmas particoes, para comparacao pareada.
SVR e KNN tem escala e ajuste de hiperparametros por CV interna de
5 folds so no treino, para o controle ser forte e a comparacao justa.

Protocolo padrao: 20 holdouts aleatorios 70/30, sementes 0 a 19,
um ajuste por alvo. Metricas por rodada: R2, R, RMSE, MAE e vies,
gravadas em CSV, com resumo media, desvio e mediana por base, alvo
e modelo. Sem graficos interativos e sem efeitos colaterais de
leitura: os leitores abaixo replicam read_data_pedotransfer.py,
read_data_klotar.py e read_data_mehdi.py sem seaborn, geopandas
ou escrita de tabelas .tex.

Uso, na raiz do repositorio paper_dl_pedotransfer_function:

    python3 pedotransfer_experiment_tabicl.py --dry-run
    python3 pedotransfer_experiment_tabicl.py --device cpu --threads 4

Saidas em results_tabicl_experiment/:
    metrics_by_run.csv   uma linha por base, alvo, modelo e semente
    summary.csv          media, desvio e mediana por base, alvo, modelo
    predictions.csv      predicoes de teste de cada rodada
    manifest.json        configuracao, versoes e tamanhos das bases

Requer: tabicl, torch, scikit-learn, pandas, numpy, openpyxl.
XGBoost so e necessario se entrar em --models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit,
                                     KFold, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_record import write_record  # raiz do repo
CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"


# ---------------------------------------------------------------- leitores
def read_pedotransfer(dataset: str) -> dict:
    """Amazon, Brazil e Denmark, como em read_data_pedotransfer.py."""
    if dataset == "Amazon":
        fn = ROOT / "data/data_pedotransfer/data.xlsx"
        variables = ["Clay", "Sand", "BD", "PR", "GMD", "MWD", "OM", "CEC", "T0"]
    else:
        fn = ROOT / "data/data_pedotransfer/datacovariate.xlsx"
        variables = ["OM", "S", "Si", "Cl", "BD"]
    df = pd.read_excel(fn, sheet_name=dataset).dropna()
    targets = [c for c in df.columns if c not in variables]
    return {
        "name": dataset,
        "features": variables,
        "targets": targets,
        "X": df[variables].to_numpy(dtype=float),
        "y": df[targets].to_numpy(dtype=float),
        "reference": "10.2136/vzj2019.06.0063; data.mendeley.com/datasets/c6zgvgtkyc/1",
    }


def read_klotar(dataset: str) -> dict:
    """K10 e Ks, como em read_data_klotar.py. Alvo unico por chamada."""
    fn = ROOT / "data/raw/klotar.xlsx"
    df = pd.read_excel(fn).dropna()
    df.columns = [c.replace("Ku", "K10").replace("Ks", "Ks") for c in df.columns]
    target = "K10" if dataset == "K10" else "Ks"
    variables = [c for c in df.columns if c not in ("K10", "Ks")]
    return {
        "name": dataset,
        "features": variables,
        "targets": [target],
        "X": df[variables].to_numpy(dtype=float),
        "y": df[[target]].to_numpy(dtype=float),
        "reference": "10.5061/dryad.ph0b6k8; 10.2136/vzj2018.07.0141",
    }


def read_mehdi() -> dict:
    """Ksat em log10, como em read_data_mehdi.py.

    Atencao: WC_s entra como variavel de entrada, igual ao original.
    Declarar no paper, pois teor de agua saturado e medido perto do
    ensaio de Ksat e pode inflar o desempenho.
    """
    fn = ROOT / "data/raw/mehdi.xlsx"
    cols = ["Clay", "Silt", "Sand", "dg", "Sg", "OC", "Db", "Ksat", "WC_s"]
    df = pd.read_excel(fn, sheet_name="Metadata", header=1)[cols].dropna()
    df["Ksat"] = np.log10(df["Ksat"].to_numpy(dtype=float))
    variables = [c for c in cols if c != "Ksat"]
    return {
        "name": "Ksat",
        "features": variables,
        "targets": ["log10_Ksat"],
        "X": df[variables].to_numpy(dtype=float),
        "y": df[["Ksat"]].to_numpy(dtype=float),
        "reference": "10.3390/w14111729",
    }


def read_processed(dataset: str) -> dict:
    """Conductivity CSVs from data/processed, after deduplication."""
    fn = ROOT / "data/processed" / f"{dataset.lower()}.csv"
    df = pd.read_csv(fn)
    target = {"K10": "K10", "Ks": "Ks", "Ksat": "log10_Ksat"}[dataset]
    variables = [c for c in df.columns
                 if c not in (target, "source_row", "legacy_test")]
        if args.drop_expensive:
            variables = [c for c in variables
                         if c not in ("pf1", "pf2", "pf3", "pf4.2",
                                      "WC_s")]
    return {"name": dataset, "features": variables, "targets": [target],
            "X": df[variables].to_numpy(dtype=float),
            "y": df[[target]].to_numpy(dtype=float),
            "reference": "processed, exact duplicates removed"}



READERS = {
    "Amazon": lambda: read_pedotransfer("Amazon"),
    "Brazil": lambda: read_pedotransfer("Brazil"),
    "Denmark": lambda: read_pedotransfer("Denmark"),
    "K10": lambda: read_klotar("K10"),
    "Ks": lambda: read_klotar("Ks"),
    "Ksat": read_mehdi,
}


# ---------------------------------------------------------------- modelos
def create_model(name: str, args):
    if name == "TabICL":
        from tabicl import TabICLRegressor

        return TabICLRegressor(
            device=None if args.device == "auto" else args.device,
            n_estimators=args.ensemble,
            random_state=args.model_seed,
            n_jobs=args.threads,
            batch_size=args.batch_size,
            checkpoint_version=CHECKPOINT,
            allow_auto_download=not args.offline,
            verbose=False,
        )
    if name == "XGB":
        from xgboost import XGBRegressor

        # mesmos parametros do pedotransfer_experiment.py original
        return XGBRegressor(n_estimators=50, max_depth=3, random_state=args.model_seed)
    if name == "LR":
        return LinearRegression()
    if name == "SVR":
        # escala em X e em y, ajuste de C, epsilon e gamma por CV
        # interna de 5 folds so no treino, igual ao benchmark da fm
        base = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf")),
            transformer=StandardScaler(),
        )
        grid = {
            "regressor__svr__C": [0.1, 1.0, 10.0],
            "regressor__svr__epsilon": [0.05, 0.1, 0.2],
            "regressor__svr__gamma": ["scale", "auto"],
        }
        return GridSearchCV(base, grid, cv=KFold(5, shuffle=True,
                            random_state=args.model_seed),
                            scoring="neg_root_mean_squared_error", n_jobs=1)
    if name == "KNN":
        base = make_pipeline(StandardScaler(), KNeighborsRegressor())
        grid = {
            "kneighborsregressor__n_neighbors": [3, 5, 8, 12],
            "kneighborsregressor__weights": ["uniform", "distance"],
            "kneighborsregressor__p": [1, 2],
        }
        return GridSearchCV(base, grid, cv=KFold(5, shuffle=True,
                            random_state=args.model_seed),
                            scoring="neg_root_mean_squared_error", n_jobs=1)
    raise ValueError(f"modelo desconhecido: {name}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else float("nan")
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "R": r,
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
        "n_negative": int(np.sum(y_pred < 0)),
    }


# ---------------------------------------------------------------- execucao
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="Amazon,Brazil,Denmark,K10,Ks,Ksat",
                   help="bases separadas por virgula: " + ",".join(READERS))
    p.add_argument("--models", default="TabICL,LR,SVR,KNN,XGB",
                   help="modelos separados por virgula: TabICL,LR,SVR,KNN,XGB")
    p.add_argument("--seeds", default="0-19",
                   help="sementes dos holdouts, ex. 0-19 ou 0,1,2")
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--device", default="cpu", help="cpu, cuda ou auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ensemble", type=int, default=8, help="membros do ensemble TabICL")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--model-seed", type=int, default=42,
                   help="semente interna dos modelos, fixa entre holdouts")
    p.add_argument("--offline", action="store_true",
                   help="nao baixar o checkpoint do TabICL")
    p.add_argument("--output", type=Path, default=ROOT / "papers/02_foundation_conductivity/results/tabicl_conductivity")
    p.add_argument("--processed", action="store_true",
                   help="le CSVs limpos de data/processed")
    p.add_argument("--group-by-inputs", action="store_true",
                   help="particao agrupada por vetor de entrada exato")
    p.add_argument("--dry-run", action="store_true",
                   help="so lista bases, alvos e numero de ajustes")
    args = p.parse_args()

    if "-" in args.seeds and "," not in args.seeds:
        a, b = args.seeds.split("-")
        seeds = list(range(int(a), int(b) + 1))
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [d for d in datasets if d not in READERS]
    if unknown:
        p.error(f"bases desconhecidas: {unknown}")

    loaded = {}
    total_fits = 0
    for name in datasets:
        d = read_processed(name) if args.processed and name in ("K10", "Ks", "Ksat") else READERS[name]()
        assert d["X"].shape[0] == d["y"].shape[0], name
        assert np.isfinite(d["X"]).all() and np.isfinite(d["y"]).all(), name
        loaded[name] = d
        fits = len(seeds) * len(d["targets"]) * len(models)
        total_fits += fits
        print(f"{name}: n={d['X'].shape[0]}, entradas={len(d['features'])} "
              f"{d['features']}, alvos={len(d['targets'])} {d['targets']}, "
              f"ajustes={fits}")
    print(f"total: {total_fits} ajustes, {len(seeds)} sementes, modelos {models}")
    if args.dry_run:
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    done = 0
    for name in datasets:
        d = loaded[name]
        idx = np.arange(d["X"].shape[0])
        for seed in seeds:
            if args.group_by_inputs:
                groups = pd.util.hash_pandas_object(
                    pd.DataFrame(d["X"]), index=False).to_numpy()
                splitter = GroupShuffleSplit(
                    n_splits=1, test_size=args.test_size,
                    random_state=seed)
                tr, te = next(splitter.split(idx, groups=groups))
            else:
                tr, te = train_test_split(
                    idx, test_size=args.test_size, random_state=seed)
            assert len(np.intersect1d(tr, te)) == 0
            for j, target in enumerate(d["targets"]):
                y = d["y"][:, j]
                for model_name in models:
                    t0 = time.time()
                    model = create_model(model_name, args)
                    model.fit(d["X"][tr], y[tr])
                    y_pred = np.asarray(model.predict(d["X"][te]), dtype=float).ravel()
                    elapsed = time.time() - t0
                    row = {
                        "dataset": name, "target": target, "model": model_name,
                        "seed": seed, "n_train": len(tr), "n_test": len(te),
                        "seconds": round(elapsed, 3),
                        "best_params": json.dumps(getattr(model, "best_params_", {}),
                                                  default=str),
                        **metrics(y[te], y_pred),
                    }
                    rows.append(row)
                    preds.extend(
                        {"dataset": name, "target": target, "model": model_name,
                         "seed": seed, "row": int(i), "y_true": float(y[i]),
                         "y_pred": float(p)}
                        for i, p in zip(te, y_pred)
                    )
                    write_record(
                        args.output / "records",
                        experiment="paper02_conductivity_benchmark", dataset=name, target=target,
                        model=model_name, seed=seed,
                        feature_names=d["features"],
                        selected_features=d["features"],
                        model_params=json.loads(row["best_params"]),
                        metrics={k: row[k] for k in
                                  ("R2", "R", "RMSE", "MAE", "bias",
                                   "n_negative")},
                        seconds=elapsed, train_rows=tr.tolist(),
                        test_rows=te.tolist(), y_true=y[te],
                        y_pred=y_pred,
                        extra={"reference": d.get("reference")})
                    done += 1
                    print(f"[{done}/{total_fits}] {name} {target} {model_name} "
                          f"seed{seed} R2={row['R2']:.3f} RMSE={row['RMSE']:.4f}")
                    # grava a cada ajuste: interrupcao nao perde o feito
                    pd.DataFrame(rows).to_csv(args.output / "metrics_by_run.csv", index=False)

    metrics_df = pd.DataFrame(rows)
    summary = (
        metrics_df.groupby(["dataset", "target", "model"])
        .agg(n_runs=("seed", "count"),
             R2_mean=("R2", "mean"), R2_std=("R2", "std"), R2_median=("R2", "median"),
             RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
             MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
             bias_mean=("bias", "mean"), seconds_mean=("seconds", "mean"))
        .reset_index()
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(preds).to_csv(args.output / "predictions.csv", index=False)

    versions = {}
    for pkg in ("tabicl", "torch", "sklearn", "xgboost", "pandas", "numpy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "?")
        except Exception:
            versions[pkg] = None
    manifest = {
        "script": Path(__file__).name,
        "checkpoint": CHECKPOINT,
        "datasets": {n: {"n": int(loaded[n]["X"].shape[0]),
                         "features": loaded[n]["features"],
                         "targets": loaded[n]["targets"],
                         "reference": loaded[n]["reference"]}
                     for n in datasets},
        "models": models, "seeds": seeds, "test_size": args.test_size,
        "model_seed": args.model_seed, "ensemble": args.ensemble,
        "device": args.device, "threads": args.threads,
        "versions": versions, "python": sys.version.split()[0],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nresumo (media das sementes):")
    print(summary.to_string(index=False))
    print(f"\nsaidas em {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
