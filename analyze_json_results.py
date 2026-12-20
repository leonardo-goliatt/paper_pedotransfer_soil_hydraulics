#!/usr/bin/env python3
"""
analyze_json_results.py
=======================

Publication-oriented audit, statistical analysis, and figure-generation pipeline
for the soil-hydraulic pedotransfer benchmark.

Default input:
    ./json/**/*.json

Default output:
    ./paper_analysis/

Usage:
    python3 analyze_json_results.py
    python3 analyze_json_results.py --input json --output paper_analysis
    python3 analyze_json_results.py --reference-model TabICL --bootstrap 20000

Dependencies:
    numpy, pandas, scipy, matplotlib

Optional:
    statsmodels (not required; Holm correction is implemented internally)

Design principles
-----------------
1. Never mix distinct experiment families automatically.
2. Recompute core metrics from y_true/y_pred.
3. Pair models only when dataset, target, seed AND test-index hash agree.
4. Treat repeated holdouts as repeated evaluations, not independent biological samples.
5. Report paired effect sizes and uncertainty rather than relying on model ranks alone.
6. Do not select the "best seed" for observed-vs-predicted figures.
7. Keep audit/manifests with list roots instead of classifying them as broken runs.
8. Export publication figures as PNG (600 dpi), PDF, and SVG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats

SCRIPT_VERSION = "1.0.0"
CORE_METRICS = ("r2", "rmse", "mae", "bias", "pearson_r")
DEFAULT_REFERENCE = "TabICL"

# Stable model ordering for manuscript outputs.
MODEL_ORDER = ["TabICL", "XGB", "SVR", "KNN", "LR", "ExtraTrees", "RF", "MLP"]

# Colorblind-safe fixed palette, stable across every figure.
MODEL_COLORS = {
    "TabICL": "#0072B2", "XGB": "#E69F00", "SVR": "#0072B2",
    "KNN": "#009E73", "LR": "#D55E00", "ExtraTrees": "#CC79A7",
    "RF": "#56B4E9", "MLP": "#F0E442",
}
plt.rcParams["axes.prop_cycle"] = plt.cycler(
    color=list(MODEL_COLORS.values()))
MODEL_MARKERS = {
    "TabICL": "o", "XGB": "s", "SVR": "^", "KNN": "D", "LR": "v",
    "ExtraTrees": "P", "RF": "X", "MLP": "*"
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Audit JSON ML runs and generate Q1-paper statistics/figures."
    )
    p.add_argument("--input", default="json", help="Input directory (default: json)")
    p.add_argument("--output", default="paper_analysis", help="Output directory")
    p.add_argument("--reference-model", default=DEFAULT_REFERENCE,
                   help="Reference model for paired comparisons (default: TabICL)")
    p.add_argument("--bootstrap", type=int, default=20000,
                   help="Paired bootstrap resamples (default: 20000)")
    p.add_argument("--ci", type=float, default=95.0, help="CI level (default: 95)")
    p.add_argument("--random-state", type=int, default=20261220)
    p.add_argument("--no-predictions", action="store_true",
                   help="Do not export predictions_long.csv (saves disk space)")
    return p.parse_args()


def ensure_dirs(out: Path):
    dirs = {
        "root": out,
        "tables": out / "tables",
        "stats": out / "statistics",
        "fig_main": out / "figures" / "main",
        "fig_supp": out / "figures" / "supplementary",
        "special": out / "special_json",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sha256_obj(obj) -> str | None:
    if obj is None:
        return None
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_indices(values) -> str | None:
    if not isinstance(values, list):
        return None
    return sha256_obj([int(x) if isinstance(x, (int, np.integer)) else x for x in values])


def safe_json(v):
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(v)


def flatten_scalars(d, prefix=""):
    """Flatten scalar leaves only; lists are stored as JSON strings."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_scalars(v, key))
        elif isinstance(v, list):
            out[key] = safe_json(v)
        else:
            out[key] = v
    return out


def clean_name(x):
    if x is None:
        return "NA"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)).strip("_")


def model_sort_key(m):
    try:
        return (MODEL_ORDER.index(m), m)
    except ValueError:
        # Neural M1...M12 after named baselines, numerically ordered.
        mt = re.fullmatch(r"M(\d+)", str(m))
        if mt:
            return (100 + int(mt.group(1)), str(m))
        return (1000, str(m))


def ordered_models(models):
    return sorted([str(x) for x in models if pd.notna(x)], key=model_sort_key)


def recalc_metrics(y_true, y_pred):
    try:
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(y_pred, dtype=float)
    except Exception:
        return {}
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        return {}
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {}
    err = p - y
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    if len(y) > 1 and np.std(y) > 0 and np.std(p) > 0:
        r = float(np.corrcoef(y, p)[0, 1])
    else:
        r = np.nan
    return {
        "recalc_r2": r2,
        "recalc_rmse": rmse,
        "recalc_mae": mae,
        "recalc_bias": bias,
        "recalc_pearson_r": r,
    }


def extract_runtime(data):
    """Best-effort scalar runtime extraction without inventing semantics."""
    candidates = [
        "elapsed_time", "runtime", "runtime_s", "fit_time", "fit_time_s",
        "elapsed_seconds", "time_seconds", "inference_time", "inference_time_s"
    ]
    for k in candidates:
        v = data.get(k)
        if isinstance(v, (int, float)) and np.isfinite(v):
            return float(v), k

    # Search one level of likely timing dicts.
    for parent in ("timing", "times", "time", "runtime_info"):
        d = data.get(parent)
        if isinstance(d, dict):
            for k in candidates + ["total", "total_s", "seconds"]:
                v = d.get(k)
                if isinstance(v, (int, float)) and np.isfinite(v):
                    return float(v), f"{parent}.{k}"
    return np.nan, None


def extract_reported_metrics(data):
    """Capture reported scalar metrics for later reconciliation."""
    result = {}
    likely = ("metrics", "test_metrics", "performance", "scores")
    for parent in likely:
        d = data.get(parent)
        if isinstance(d, dict):
            for k, v in flatten_scalars(d, parent).items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    result[k] = float(v)
    # Some schemas may put metrics at top level.
    aliases = ["R2", "r2", "RMSE", "rmse", "MAE", "mae", "MAPE", "mape",
               "bias", "pearson_r", "R", "A10"]
    for k in aliases:
        v = data.get(k)
        if isinstance(v, (int, float, np.integer, np.floating)):
            result[f"reported.{k}"] = float(v)
    return result


def rank_biserial_paired(d):
    """Paired rank-biserial correlation based on signed ranks."""
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x != 0]
    if len(x) == 0:
        return np.nan
    ranks = stats.rankdata(np.abs(x), method="average")
    w_pos = float(ranks[x > 0].sum())
    w_neg = float(ranks[x < 0].sum())
    denom = w_pos + w_neg
    return (w_pos - w_neg) / denom if denom else np.nan


def holm_adjust(pvals):
    """Holm family-wise multiplicity adjustment."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    m = len(pv)
    adj_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * pv[idx]
        running = max(running, candidate)
        adj_sorted[idx] = min(running, 1.0)
    out[valid] = adj_sorted
    return out


def paired_bootstrap_mean(d, n_boot=20000, ci=95, rng=None):
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if rng is None:
        rng = np.random.default_rng(0)
    # Chunk to keep memory bounded.
    means = np.empty(n_boot, dtype=float)
    chunk = 2000
    done = 0
    while done < n_boot:
        n = min(chunk, n_boot - done)
        idx = rng.integers(0, len(x), size=(n, len(x)))
        means[done:done+n] = x[idx].mean(axis=1)
        done += n
    alpha = (100 - ci) / 2
    lo, hi = np.percentile(means, [alpha, 100 - alpha])
    return float(np.mean(x)), float(lo), float(hi)


def save_figure(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [str(base.with_suffix(s)) for s in (".png", ".pdf", ".svg")]


def set_publication_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def scan_runs(input_dir: Path, export_predictions=True):
    files = sorted(input_dir.rglob("*.json"))
    runs, predictions, hyperparams = [], [], []
    invalid, special = [], []
    schema_counter = Counter()

    for path in files:
        try:
            data = load_json(path)
        except Exception as e:
            invalid.append({"file": str(path), "reason": "json_read_error", "detail": str(e)})
            continue

        if not isinstance(data, dict):
            special.append({
                "file": str(path),
                "root_type": type(data).__name__,
                "length": len(data) if hasattr(data, "__len__") else np.nan,
            })
            continue

        # A run must have the identifiers used by the experiment schema.
        required = ("experiment", "dataset_name", "target", "model_name", "seed")
        if not all(k in data for k in required):
            special.append({
                "file": str(path),
                "root_type": "dict_non_run",
                "length": len(data),
            })
            continue

        schema_counter[tuple(sorted(data.keys()))] += 1
        split = data.get("split") if isinstance(data.get("split"), dict) else {}
        train_rows = split.get("train_rows")
        test_rows = split.get("test_rows")
        y_true = data.get("y_true")
        y_pred = data.get("y_pred")

        problems = []
        if not isinstance(train_rows, list):
            problems.append("missing_train_rows")
        if not isinstance(test_rows, list):
            problems.append("missing_test_rows")
        if isinstance(train_rows, list) and isinstance(test_rows, list):
            overlap = set(train_rows).intersection(test_rows)
            if overlap:
                problems.append(f"train_test_row_overlap:{len(overlap)}")
        if isinstance(y_true, list) != isinstance(y_pred, list):
            problems.append("only_one_prediction_vector")
        if isinstance(y_true, list) and isinstance(y_pred, list):
            if len(y_true) != len(y_pred):
                problems.append("y_length_mismatch")
            if isinstance(test_rows, list) and len(test_rows) != len(y_true):
                problems.append("test_y_length_mismatch")

        train_hash = sha256_indices(train_rows)
        test_hash = sha256_indices(test_rows)
        split_hash = sha256_obj({"train": train_rows, "test": test_rows})
        runtime_s, runtime_field = extract_runtime(data)

        row = {
            "source_file": str(path),
            "relative_file": str(path.relative_to(input_dir)),
            "schema_version": data.get("schema_version"),
            "experiment": data.get("experiment"),
            "created_at_utc": data.get("created_at_utc"),
            "dataset": data.get("dataset_name"),
            "dataset_file": data.get("dataset_file"),
            "dataset_sha256": data.get("dataset_sha256"),
            "target": data.get("target"),
            "model": data.get("model_name"),
            "seed": data.get("seed"),
            "n_features": data.get("number_of_features"),
            "feature_names": safe_json(data.get("feature_names")),
            "selected_features": safe_json(data.get("selected_features")),
            "n_train": split.get("n_train"),
            "n_test": split.get("n_test"),
            "train_hash": train_hash,
            "test_hash": test_hash,
            "split_hash": split_hash,
            "runtime_s": runtime_s,
            "runtime_field": runtime_field,
            "validation_problems": ";".join(problems),
        }

        row.update(recalc_metrics(y_true, y_pred) if isinstance(y_true, list) and isinstance(y_pred, list) else {})
        row.update(extract_reported_metrics(data))

        params = data.get("model_params") if isinstance(data.get("model_params"), dict) else {}
        for k, v in flatten_scalars(params).items():
            row[f"param.{k}"] = v
            hyperparams.append({
                "experiment": row["experiment"], "dataset": row["dataset"],
                "target": row["target"], "model": row["model"], "seed": row["seed"],
                "split_hash": split_hash, "parameter": k, "value": v,
                "source_file": str(path),
            })

        runs.append(row)

        if export_predictions and isinstance(y_true, list) and isinstance(y_pred, list) and len(y_true) == len(y_pred):
            for j, (yt, yp) in enumerate(zip(y_true, y_pred)):
                obs = test_rows[j] if isinstance(test_rows, list) and j < len(test_rows) else np.nan
                predictions.append({
                    "experiment": row["experiment"], "dataset": row["dataset"],
                    "target": row["target"], "model": row["model"], "seed": row["seed"],
                    "split_hash": split_hash, "test_hash": test_hash,
                    "observation": obs, "y_true": yt, "y_pred": yp,
                    "residual": (yp - yt) if isinstance(yt, (int, float)) and isinstance(yp, (int, float)) else np.nan,
                    "source_file": str(path),
                })

    return (
        files,
        pd.DataFrame(runs),
        pd.DataFrame(predictions),
        pd.DataFrame(hyperparams),
        pd.DataFrame(invalid),
        pd.DataFrame(special),
        schema_counter,
    )


def run_integrity_audit(runs):
    if runs.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    dup_key = ["experiment", "dataset", "target", "model", "seed", "split_hash"]
    duplicate_runs = runs[runs.duplicated(dup_key, keep=False)].copy()

    # For each experimental cell/seed, do models share exactly the same split?
    audit = []
    for key, g in runs.groupby(["experiment", "dataset", "target", "seed"], dropna=False):
        hashes = g["split_hash"].dropna().unique()
        audit.append({
            "experiment": key[0], "dataset": key[1], "target": key[2], "seed": key[3],
            "n_models": g["model"].nunique(),
            "models": ",".join(ordered_models(g["model"].unique())),
            "n_split_hashes": len(hashes),
            "all_models_same_split": len(hashes) == 1,
            "n_problem_runs": int(g["validation_problems"].fillna("").ne("").sum()),
        })

    trace = []
    for key, g in runs.groupby(["experiment", "dataset"], dropna=False):
        trace.append({
            "experiment": key[0], "dataset": key[1], "n_runs": len(g),
            "missing_dataset_file": int(g["dataset_file"].isna().sum()),
            "missing_dataset_sha256": int(g["dataset_sha256"].isna().sum()),
            "n_dataset_sha256": int(g["dataset_sha256"].dropna().nunique()),
            "dataset_sha256_values": ",".join(sorted(g["dataset_sha256"].dropna().astype(str).unique())),
        })

    return duplicate_runs, pd.DataFrame(audit), pd.DataFrame(trace)


def summarize_metrics(runs):
    if runs.empty:
        return pd.DataFrame()
    rows = []
    group_cols = ["experiment", "dataset", "target", "model"]
    for key, g in runs.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, key))
        row["n_runs"] = len(g)
        row["n_seeds"] = g["seed"].nunique()
        for metric in [f"recalc_{m}" for m in CORE_METRICS] + ["runtime_s"]:
            if metric in g:
                v = pd.to_numeric(g[metric], errors="coerce").dropna()
                if len(v):
                    row[f"{metric}_mean"] = v.mean()
                    row[f"{metric}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
                    row[f"{metric}_median"] = v.median()
                    row[f"{metric}_q25"] = v.quantile(.25)
                    row[f"{metric}_q75"] = v.quantile(.75)
        rows.append(row)
    return pd.DataFrame(rows)


def build_paired_table(runs, reference_model, n_boot, ci, random_state):
    """
    Pair on experiment+dataset+target+seed+split_hash.
    Comparisons with unmatched partitions are excluded by construction.
    """
    if runs.empty or "recalc_r2" not in runs:
        return pd.DataFrame(), pd.DataFrame()

    keys = ["experiment", "dataset", "target", "seed", "split_hash"]
    sub = runs[keys + ["model", "recalc_r2", "recalc_rmse", "runtime_s"]].copy()

    # Multiple identical records would make pivot ambiguous. Average exact duplicates,
    # while duplicate_runs.csv preserves the audit evidence.
    agg = sub.groupby(keys + ["model"], dropna=False).agg(
        r2=("recalc_r2", "mean"),
        rmse=("recalc_rmse", "mean"),
        runtime_s=("runtime_s", "mean")
    ).reset_index()

    pair_records = []
    summary = []
    rng_master = np.random.default_rng(random_state)

    for (exp, ds, target), g in agg.groupby(["experiment", "dataset", "target"], dropna=False):
        ref = g[g["model"] == reference_model]
        if ref.empty:
            continue

        competitors = ordered_models([m for m in g["model"].unique() if m != reference_model])
        for comp in competitors:
            cg = g[g["model"] == comp]
            merged = ref.merge(cg, on=keys, suffixes=("_ref", "_cmp"))
            if merged.empty:
                continue

            merged["delta_r2"] = merged["r2_ref"] - merged["r2_cmp"]
            merged["delta_rmse"] = merged["rmse_ref"] - merged["rmse_cmp"]
            merged["runtime_ratio"] = merged["runtime_s_ref"] / merged["runtime_s_cmp"]
            merged["competitor"] = comp
            pair_records.append(merged)

            d = merged["delta_r2"].to_numpy(float)
            seed_for_group = int(rng_master.integers(0, 2**31 - 1))
            mean_d, lo, hi = paired_bootstrap_mean(
                d, n_boot=n_boot, ci=ci, rng=np.random.default_rng(seed_for_group)
            )

            nonzero = d[np.isfinite(d)]
            try:
                if len(nonzero) and not np.allclose(nonzero, 0):
                    w = stats.wilcoxon(nonzero, zero_method="wilcox",
                                       alternative="two-sided", method="auto")
                    p = float(w.pvalue)
                    wstat = float(w.statistic)
                else:
                    p, wstat = 1.0, 0.0
            except Exception:
                p, wstat = np.nan, np.nan

            summary.append({
                "experiment": exp, "dataset": ds, "target": target,
                "reference_model": reference_model, "competitor": comp,
                "n_pairs": len(d),
                "reference_r2_mean": merged["r2_ref"].mean(),
                "competitor_r2_mean": merged["r2_cmp"].mean(),
                "delta_r2_mean": mean_d,
                f"delta_r2_ci{ci:g}_low": lo,
                f"delta_r2_ci{ci:g}_high": hi,
                "delta_r2_median": np.nanmedian(d),
                "wins": int(np.sum(d > 0)),
                "ties": int(np.sum(np.isclose(d, 0))),
                "losses": int(np.sum(d < 0)),
                "win_rate": float(np.mean(d > 0)),
                "wilcoxon_W": wstat,
                "p_raw": p,
                "rank_biserial": rank_biserial_paired(d),
                "reference_runtime_mean_s": merged["runtime_s_ref"].mean(),
                "competitor_runtime_mean_s": merged["runtime_s_cmp"].mean(),
            })

    pairs = pd.concat(pair_records, ignore_index=True) if pair_records else pd.DataFrame()
    out = pd.DataFrame(summary)

    # Holm correction within experiment family across all reference-vs-comparator target tests.
    if not out.empty:
        out["p_holm_within_experiment"] = np.nan
        for exp, idx in out.groupby("experiment").groups.items():
            out.loc[idx, "p_holm_within_experiment"] = holm_adjust(out.loc[idx, "p_raw"].values)

    return pairs, out


def best_baseline_summary(pair_summary, reference_model):
    """For each dataset-target, identify strongest comparator by mean R², then report paired delta."""
    if pair_summary.empty:
        return pd.DataFrame()
    rows = []
    for key, g in pair_summary.groupby(["experiment", "dataset", "target"], dropna=False):
        # strongest comparator is selected by comparator mean R², not by p-value.
        z = g.sort_values(["competitor_r2_mean", "competitor"], ascending=[False, True]).iloc[0]
        r = z.to_dict()
        r["best_baseline"] = r.pop("competitor")
        rows.append(r)
    return pd.DataFrame(rows)


def depth_summary(runs):
    if runs.empty:
        return pd.DataFrame()
    d = runs[runs["experiment"].astype(str).str.contains("depth", case=False, na=False)].copy()
    if d.empty:
        return pd.DataFrame()

    def depth_from_row(row):
        # Prefer explicit parameter.
        for col in row.index:
            if col.startswith("param.") and col.endswith("depth"):
                try:
                    return int(float(row[col]))
                except Exception:
                    pass
        m = re.fullmatch(r"M(\d+)", str(row["model"]))
        return int(m.group(1)) if m else np.nan

    d["depth"] = d.apply(depth_from_row, axis=1)
    rows = []
    for key, g in d.groupby(["experiment", "dataset", "target", "model", "depth"], dropna=False):
        r2 = pd.to_numeric(g["recalc_r2"], errors="coerce")
        runtime = pd.to_numeric(g["runtime_s"], errors="coerce")
        params_cols = [c for c in g.columns if c.startswith("param.") and c.endswith("params")]
        epochs_cols = [c for c in g.columns if c.startswith("param.") and c.endswith("epochs_run")]
        rows.append({
            "experiment": key[0], "dataset": key[1], "target": key[2],
            "model": key[3], "depth": key[4], "n_runs": len(g),
            "r2_mean": r2.mean(), "r2_sd": r2.std(ddof=1),
            "r2_sem": r2.sem(),
            "runtime_mean_s": runtime.mean(),
            "params_mean": pd.to_numeric(g[params_cols[0]], errors="coerce").mean() if params_cols else np.nan,
            "epochs_mean": pd.to_numeric(g[epochs_cols[0]], errors="coerce").mean() if epochs_cols else np.nan,
        })
    return pd.DataFrame(rows)


def pareto_front(df, x="runtime_mean_s", y="r2_mean"):
    """Non-dominated points: minimize x, maximize y."""
    z = df[[x, y]].copy()
    valid = z[x].notna() & z[y].notna()
    idxs = df.index[valid].tolist()
    keep = []
    for i in idxs:
        xi, yi = df.loc[i, x], df.loc[i, y]
        dominated = False
        for j in idxs:
            if i == j:
                continue
            xj, yj = df.loc[j, x], df.loc[j, y]
            if (xj <= xi and yj >= yi) and (xj < xi or yj > yi):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    return df.loc[keep].sort_values(x)


def plot_heatmaps(summary, dirs, manifest):
    if summary.empty or "recalc_r2_mean" not in summary:
        return
    # Only benchmark-like experiments; depth sweep would overwhelm the matrix.
    for exp, gexp in summary.groupby("experiment"):
        if "depth" in str(exp).lower():
            continue
        datasets = sorted(gexp["dataset"].dropna().unique())
        for ds in datasets:
            g = gexp[gexp["dataset"] == ds]
            if g.empty:
                continue
            pivot = g.pivot_table(index="target", columns="model",
                                  values="recalc_r2_mean", aggfunc="mean")
            cols = ordered_models(pivot.columns)
            pivot = pivot.reindex(columns=cols)
            if pivot.empty:
                continue

            fig, ax = plt.subplots(figsize=(max(5.0, .8 * len(cols) + 2),
                                            max(2.5, .38 * len(pivot) + 1.6)))
            im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest", cmap="viridis")
            ax.set_xticks(np.arange(len(cols)), labels=cols, rotation=45, ha="right")
            ax.set_yticks(np.arange(len(pivot.index)), labels=[str(x) for x in pivot.index])
            ax.set_xlabel("Model")
            ax.set_ylabel("Hydraulic target")
            ax.set_title(f"{ds}: mean out-of-sample $R^2$")
            cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
            cbar.set_label("$R^2$")
            # Annotate cells when matrix remains readable.
            if pivot.shape[0] * pivot.shape[1] <= 120:
                for i in range(pivot.shape[0]):
                    for j in range(pivot.shape[1]):
                        v = pivot.iloc[i, j]
                        if pd.notna(v):
                            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
            fig.tight_layout()
            base = dirs["fig_main"] / f"benchmark_heatmap_{clean_name(exp)}_{clean_name(ds)}"
            files = save_figure(fig, base)
            manifest.append({
                "figure": base.name, "role": "main", "analysis": "mean R2 heatmap",
                "experiment": exp, "dataset": ds, "files": ";".join(files)
            })


def plot_forest(best, dirs, manifest, ci):
    if best.empty:
        return
    lo_col = f"delta_r2_ci{ci:g}_low"
    hi_col = f"delta_r2_ci{ci:g}_high"
    for exp, g in best.groupby("experiment"):
        if "depth" in str(exp).lower():
            continue
        z = g.sort_values(["dataset", "target"]).reset_index(drop=True)
        if z.empty:
            continue
        labels = [f"{r.dataset} | {r.target} | vs {r.best_baseline}" for r in z.itertuples()]
        y = np.arange(len(z))
        mean = z["delta_r2_mean"].to_numpy(float)
        lo = z[lo_col].to_numpy(float)
        hi = z[hi_col].to_numpy(float)

        fig, ax = plt.subplots(figsize=(7.2, max(3.0, .30 * len(z) + 1.3)))
        ax.axvline(0, linewidth=1, linestyle="--")
        ax.errorbar(mean, y, xerr=[mean - lo, hi - mean], color="#0072B2" if mean >= 0 else "#D55E00", ecolor="#0072B2" if mean >= 0 else "#D55E00",
                    fmt="o", capsize=2.5, linewidth=1)
        ax.set_yticks(y, labels=labels)
        ax.invert_yaxis()
        ax.set_xlabel(r"$\Delta R^2$ (TabICL − strongest comparator)")
        ax.set_title("Paired effect size with bootstrap confidence intervals")
        fig.tight_layout()
        base = dirs["fig_main"] / f"delta_r2_forest_{clean_name(exp)}"
        files = save_figure(fig, base)
        manifest.append({
            "figure": base.name, "role": "main",
            "analysis": "paired delta R2 forest plot", "experiment": exp,
            "dataset": "all", "files": ";".join(files)
        })


def plot_paired_runs(pairs, dirs, manifest, reference_model):
    if pairs.empty:
        return
    # One compact supplementary figure per experiment/dataset; target facets are
    # represented on x-axis, avoiding hundreds of files.
    for (exp, ds), g in pairs.groupby(["experiment", "dataset"]):
        if "depth" in str(exp).lower():
            continue
        targets = sorted(g["target"].dropna().unique(), key=str)
        comps = ordered_models(g["competitor"].unique())
        if not targets or not comps:
            continue

        fig, ax = plt.subplots(figsize=(max(6, .65 * len(targets) + 2.5), 4.2))
        positions = {t: i for i, t in enumerate(targets)}
        offsets = np.linspace(-.25, .25, max(1, len(comps)))
        for k, comp in enumerate(comps):
            cg = g[g["competitor"] == comp]
            for t in targets:
                tg = cg[cg["target"] == t]
                if tg.empty:
                    continue
                x0 = positions[t] + offsets[k]
                # show paired deltas directly; zero means tie.
                vals = tg["delta_r2"].to_numpy(float)
                jitter = np.linspace(-.035, .035, len(vals)) if len(vals) > 1 else np.array([0.0])
                color = MODEL_COLORS.get(comp, "#0072B2")
                ax.boxplot(vals, positions=[x0], widths=.09,
                           patch_artist=True, showfliers=False,
                           boxprops=dict(facecolor=color, alpha=.25,
                                         color=color),
                           medianprops=dict(color=color, linewidth=1.6),
                           whiskerprops=dict(color=color),
                           capprops=dict(color=color))
                ax.scatter(np.full(len(vals), x0) + jitter, vals, s=12, alpha=.55,
                           color=color,
                           marker=MODEL_MARKERS.get(comp, "o"), label=comp if t == targets[0] else None)
                ax.plot([x0-.05, x0+.05], [np.nanmean(vals), np.nanmean(vals)], linewidth=2)
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_xticks(range(len(targets)), labels=[str(t) for t in targets], rotation=45, ha="right")
        ax.set_ylabel(r"$\Delta R^2$ vs comparator")
        ax.set_xlabel("Target")
        ax.set_title(f"{ds}: paired split-level differences ({reference_model} − comparator)")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, frameon=False, ncol=min(4, len(labels)))
        fig.tight_layout()
        base = dirs["fig_supp"] / f"paired_deltas_{clean_name(exp)}_{clean_name(ds)}"
        files = save_figure(fig, base)
        manifest.append({
            "figure": base.name, "role": "supplementary",
            "analysis": "paired split-level deltas", "experiment": exp,
            "dataset": ds, "files": ";".join(files)
        })


def plot_depth(depth, dirs, manifest):
    if depth.empty:
        return
    # Aggregate over targets within dataset only for visualization; target-level
    # summary remains available in CSV.
    agg = depth.groupby(["experiment", "dataset", "depth"], dropna=False).agg(
        r2_mean=("r2_mean", "mean"),
        r2_sd_across_targets=("r2_mean", "std"),
        runtime_mean_s=("runtime_mean_s", "mean"),
        params_mean=("params_mean", "mean"),
    ).reset_index()

    for (exp, ds), g in agg.groupby(["experiment", "dataset"]):
        z = g.sort_values("depth")
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        raw = depth[(depth["experiment"] == exp)
                    & (depth["dataset"] == ds)]
        box_data = [raw[raw["depth"] == d]["r2_mean"].dropna()
                    for d in z["depth"]]
        ax.boxplot(box_data, positions=z["depth"], widths=.55,
                   patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="#0072B2", alpha=.22,
                                 color="#0072B2"),
                   medianprops=dict(color="#D55E00", linewidth=1.6),
                   whiskerprops=dict(color="#0072B2"),
                   capprops=dict(color="#0072B2"))
        ax.errorbar(z["depth"], z["r2_mean"], yerr=z["r2_sd_across_targets"],
                    marker="o", capsize=3, color="#0072B2")
        ax.set_xlabel("Network depth (hidden layers)")
        ax.set_ylabel("Mean $R^2$ across targets")
        ax.set_title(f"{ds}: neural depth sensitivity")
        ax.set_xticks(sorted(z["depth"].dropna().astype(int).unique()))
        fig.tight_layout()
        base = dirs["fig_supp"] / f"neural_depth_{clean_name(ds)}"
        files = save_figure(fig, base)
        manifest.append({
            "figure": base.name, "role": "supplementary",
            "analysis": "neural depth sensitivity", "experiment": exp,
            "dataset": ds, "files": ";".join(files)
        })


def plot_runtime(summary, dirs, manifest):
    if summary.empty or "runtime_s_mean" not in summary or "recalc_r2_mean" not in summary:
        return
    for exp, gexp in summary.groupby("experiment"):
        if "depth" in str(exp).lower():
            continue
        for ds, g in gexp.groupby("dataset"):
            # Aggregate target-level means to model-level means.
            z = g.groupby("model", as_index=False).agg(
                r2_mean=("recalc_r2_mean", "mean"),
                runtime_mean_s=("runtime_s_mean", "mean")
            ).dropna()
            if len(z) < 2:
                continue
            pf = pareto_front(z)
            fig, ax = plt.subplots(figsize=(5.4, 4.0))
            for r in z.itertuples():
                ax.scatter(r.runtime_mean_s, r.r2_mean, s=45,
                           marker=MODEL_MARKERS.get(r.model, "o"))
                ax.annotate(str(r.model), (r.runtime_mean_s, r.r2_mean),
                            xytext=(4, 4), textcoords="offset points", fontsize=8)
            if len(pf) > 1:
                ax.plot(pf["runtime_mean_s"], pf["r2_mean"], linestyle="--", linewidth=1)
            if (z["runtime_mean_s"] > 0).all() and z["runtime_mean_s"].max() / z["runtime_mean_s"].min() > 20:
                ax.set_xscale("log")
            ax.set_xlabel("Mean runtime (s)")
            ax.set_ylabel("Mean $R^2$ across targets")
            ax.set_title(f"{ds}: predictive accuracy–runtime trade-off")
            fig.tight_layout()
            base = dirs["fig_main"] / f"accuracy_runtime_{clean_name(exp)}_{clean_name(ds)}"
            files = save_figure(fig, base)
            manifest.append({
                "figure": base.name, "role": "main",
                "analysis": "accuracy-runtime Pareto", "experiment": exp,
                "dataset": ds, "files": ";".join(files)
            })


def plot_observed_predicted(pred, runs, dirs, manifest, reference_model):
    """
    Representative visualization based on pooled out-of-sample predictions from
    all available runs, not the best seed. Repeated observations are averaged
    within observation/model/target before plotting.
    """
    if pred.empty:
        return
    for exp, gexp in pred.groupby("experiment"):
        if "depth" in str(exp).lower():
            continue
        for ds, gd in gexp.groupby("dataset"):
            models = ordered_models(gd["model"].unique())
            chosen = [m for m in [reference_model] + models if m in models]
            # Reference + strongest non-reference model by mean R2.
            sr = runs[(runs["experiment"] == exp) & (runs["dataset"] == ds)]
            means = sr.groupby("model")["recalc_r2"].mean().sort_values(ascending=False)
            baseline = next((m for m in means.index if m != reference_model), None)
            selected = [m for m in [reference_model, baseline] if m is not None]
            selected = list(dict.fromkeys(selected))
            if not selected:
                continue

            # One target closest to dataset median reference performance:
            rr = sr[sr["model"] == reference_model].groupby("target")["recalc_r2"].mean()
            if rr.empty:
                continue
            target = (rr - rr.median()).abs().idxmin()
            z = gd[(gd["target"] == target) & gd["model"].isin(selected)].copy()
            if z.empty:
                continue

            pooled = z.groupby(["model", "observation"], as_index=False).agg(
                y_true=("y_true", "mean"), y_pred=("y_pred", "mean")
            )
            fig, ax = plt.subplots(figsize=(4.6, 4.4))
            vals = []
            for m in selected:
                mg = pooled[pooled["model"] == m]
                if mg.empty:
                    continue
                vals.extend(mg["y_true"].tolist())
                vals.extend(mg["y_pred"].tolist())
                ax.scatter(mg["y_true"], mg["y_pred"], s=18, alpha=.55,
                           marker=MODEL_MARKERS.get(m, "o"), label=m)
            if not vals:
                plt.close(fig)
                continue
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
            ax.set_xlabel("Observed")
            ax.set_ylabel("Predicted")
            ax.set_title(f"{ds} — {target}\npooled out-of-sample predictions")
            ax.legend(frameon=False)
            fig.tight_layout()
            base = dirs["fig_supp"] / f"observed_predicted_{clean_name(exp)}_{clean_name(ds)}_{clean_name(target)}"
            files = save_figure(fig, base)
            manifest.append({
                "figure": base.name, "role": "supplementary",
                "analysis": "pooled observed-vs-predicted; median-performance target",
                "experiment": exp, "dataset": ds, "files": ";".join(files)
            })


def special_json_summary(input_dir, special_df, dirs):
    """
    Copy structural summaries of list-root audit/manifests into a machine-readable
    table. The source files themselves are never modified.
    """
    rows = []
    if special_df.empty:
        return pd.DataFrame()
    for p in special_df["file"]:
        path = Path(p)
        try:
            obj = load_json(path)
        except Exception:
            continue
        if isinstance(obj, list):
            rows.append({
                "file": str(path),
                "relative_file": str(path.relative_to(input_dir)),
                "root_type": "list",
                "n_items": len(obj),
                "first_item_type": type(obj[0]).__name__ if obj else None,
                "first_item_keys": ",".join(sorted(obj[0].keys())) if obj and isinstance(obj[0], dict) else None,
            })
    return pd.DataFrame(rows)


def write_readme(out, manifest):
    text = f"""# Paper analysis output

Generated by `analyze_json_results.py` version {SCRIPT_VERSION}.

## Statistical interpretation

- Core regression metrics are independently recalculated from `y_true` and `y_pred`.
- Model comparisons are paired only when experiment, dataset, target, seed, and the
  exact train/test split hash agree.
- Delta R² is defined as reference model minus comparator.
- Bootstrap confidence intervals resample paired split-level deltas.
- Wilcoxon signed-rank tests and paired rank-biserial effect sizes are reported.
- Holm correction is applied within each experiment family.
- Repeated holdouts reuse observations across splits; inferential p-values should
  therefore be interpreted as sensitivity evidence rather than as independent
  biological/field replicates.
- Observed-vs-predicted figures pool out-of-sample predictions across runs rather
  than selecting the visually best seed.
- The script does not infer geographic independence, duplicate-X groups, or leakage
  unless those structures are explicitly encoded in the JSONs.

## Main outputs

- `tables/runs_master.csv`: one row per parsed run.
- `tables/metrics_summary.csv`: model summaries by experiment/dataset/target.
- `statistics/paired_comparisons.csv`: paired reference-vs-comparator statistics.
- `statistics/best_baseline_comparisons.csv`: strongest comparator per target.
- `statistics/split_pairing_audit.csv`: verifies identical partitions across models.
- `statistics/duplicate_runs.csv`: duplicate run records.
- `statistics/dataset_traceability.csv`: dataset path/SHA256 audit.
- `figures/main/`: candidate main-text figures.
- `figures/supplementary/`: candidate supplementary figures.
- `figure_manifest.csv`: provenance of generated figures.

The script intentionally does not use an arbitrary composite performance index as
the primary scientific endpoint.
"""
    (out / "README_ANALYSIS.md").write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    input_dir = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"ERROR: input directory not found: {input_dir}")

    dirs = ensure_dirs(out)
    set_publication_rc()

    print(f"[1/8] Scanning JSON files under: {input_dir}")
    files, runs, pred, hp, invalid, special, schemas = scan_runs(
        input_dir, export_predictions=not args.no_predictions
    )
    print(f"      JSON files found: {len(files)}")
    print(f"      Parsed run objects: {len(runs)}")
    print(f"      Special/non-run JSON: {len(special)}")
    print(f"      Unreadable JSON: {len(invalid)}")

    if runs.empty:
        raise SystemExit("ERROR: no experiment run JSONs were parsed.")

    print("[2/8] Running integrity and traceability audit...")
    duplicates, split_audit, trace = run_integrity_audit(runs)
    summary = summarize_metrics(runs)

    print("[3/8] Building exact-split paired comparisons...")
    pairs, paired_summary = build_paired_table(
        runs, args.reference_model, args.bootstrap, args.ci, args.random_state
    )
    best = best_baseline_summary(paired_summary, args.reference_model)

    print("[4/8] Summarizing neural depth sweep...")
    depth = depth_summary(runs)

    print("[5/8] Writing tables/statistics...")
    runs.to_csv(dirs["tables"] / "runs_master.csv", index=False)
    summary.to_csv(dirs["tables"] / "metrics_summary.csv", index=False)
    hp.to_csv(dirs["tables"] / "hyperparameters_long.csv", index=False)
    if not args.no_predictions:
        pred.to_csv(dirs["tables"] / "predictions_long.csv", index=False)

    invalid.to_csv(dirs["stats"] / "invalid_json.csv", index=False)
    special.to_csv(dirs["stats"] / "special_json_files.csv", index=False)
    duplicates.to_csv(dirs["stats"] / "duplicate_runs.csv", index=False)
    split_audit.to_csv(dirs["stats"] / "split_pairing_audit.csv", index=False)
    trace.to_csv(dirs["stats"] / "dataset_traceability.csv", index=False)
    pairs.to_csv(dirs["stats"] / "paired_records.csv", index=False)
    paired_summary.to_csv(dirs["stats"] / "paired_comparisons.csv", index=False)
    best.to_csv(dirs["stats"] / "best_baseline_comparisons.csv", index=False)
    depth.to_csv(dirs["stats"] / "neural_depth_summary.csv", index=False)
    special_struct = special_json_summary(input_dir, special, dirs)
    special_struct.to_csv(dirs["stats"] / "special_json_structure.csv", index=False)

    print("[6/8] Generating publication figures...")
    figure_manifest = []
    plot_heatmaps(summary, dirs, figure_manifest)
    plot_forest(best, dirs, figure_manifest, args.ci)
    plot_paired_runs(pairs, dirs, figure_manifest, args.reference_model)
    plot_depth(depth, dirs, figure_manifest)
    plot_runtime(summary, dirs, figure_manifest)
    if not args.no_predictions:
        plot_observed_predicted(pred, runs, dirs, figure_manifest, args.reference_model)

    pd.DataFrame(figure_manifest).to_csv(out / "figure_manifest.csv", index=False)

    print("[7/8] Writing reproducibility manifest...")
    experiments = runs["experiment"].value_counts(dropna=False).to_dict()
    models = runs["model"].value_counts(dropna=False).to_dict()
    datasets = runs["dataset"].value_counts(dropna=False).to_dict()
    bad_pair_groups = int((~split_audit["all_models_same_split"]).sum()) if not split_audit.empty else 0
    problem_runs = int(runs["validation_problems"].fillna("").ne("").sum())

    analysis_manifest = {
        "script_version": SCRIPT_VERSION,
        "input_directory": str(input_dir),
        "output_directory": str(out),
        "json_files_seen": len(files),
        "parsed_runs": len(runs),
        "special_non_run_json": len(special),
        "unreadable_json": len(invalid),
        "distinct_top_level_run_schemas": len(schemas),
        "prediction_rows_exported": 0 if args.no_predictions else len(pred),
        "duplicate_run_rows": len(duplicates),
        "runs_with_validation_problems": problem_runs,
        "split_groups_with_nonidentical_model_partitions": bad_pair_groups,
        "reference_model": args.reference_model,
        "bootstrap_resamples": args.bootstrap,
        "ci_level": args.ci,
        "experiments": experiments,
        "datasets": datasets,
        "models": models,
        "figures_generated": len(figure_manifest),
    }
    with (out / "analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_manifest, f, indent=2, ensure_ascii=False)

    write_readme(out, analysis_manifest)

    print("[8/8] Complete.")
    print("\n=== PUBLICATION ANALYSIS AUDIT ===")
    print(f"JSON files examined:          {len(files)}")
    print(f"Experiment runs parsed:       {len(runs)}")
    print(f"Special/non-run JSON files:   {len(special)}")
    print(f"Unreadable JSON files:        {len(invalid)}")
    print(f"Distinct run schemas:         {len(schemas)}")
    print(f"Runs with validation flags:   {problem_runs}")
    print(f"Duplicate run rows:           {len(duplicates)}")
    print(f"Non-identical split groups:   {bad_pair_groups}")
    print(f"Paired comparisons:           {len(paired_summary)}")
    print(f"Figures generated:            {len(figure_manifest)}")
    print("\nExperiments:")
    for k, v in experiments.items():
        print(f"  {v:6d}  {k}")
    print(f"\nOutput: {out}")
    print("\nIMPORTANT: inspect statistics/split_pairing_audit.csv and")
    print("statistics/duplicate_runs.csv before using inferential results in the paper.")


if __name__ == "__main__":
    main()
