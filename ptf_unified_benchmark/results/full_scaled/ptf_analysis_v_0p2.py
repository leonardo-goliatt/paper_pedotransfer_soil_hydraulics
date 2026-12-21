

"""
PTF benchmark analysis (schema 4.0 JSON files)
==============================================

Adapted from tds_automl_analysis_v_0p1.py.

Input : one JSON per (dataset, target, run, model), named
        <dataset>__<target>__run<NN>__<model>.json  (a dict, not a list)
Output: for each (dataset, target) group, figures in ./img and LaTeX/CSV
        tables in ./tab:
        - metrics bar plots (mean +- SEM over runs)
        - ANOVA + Tukey HSD (LaTeX)
        - Performance Index (PI) ranking
        - training/total time boxplot
        - RMSE vs time scatter (replaces the old uncertainty plot)
        - best-run scatter (observed vs predicted) per model
        - Taylor-style diagram (normalised std vs correlation)
        - hyperparameter distributions (models that have HPO)
Also writes tab/summary_all_groups.csv with every group.

Changes w.r.t. v0.1:
- JSON is a dict with keys y_true / y_pred / model / run / timing / hpo
  (before: list, y_test / estimator / elapsed_time).
- Metrics are computed here with numpy (no permetrics dependency) and
  cross-checked against the "metrics" block stored in each JSON.
- Analysis loops over (dataset, target) groups found in the folder.
- Removed: uncertainty/MAD, feature selection, feature importance
  (not present in the new files).
"""
import os
import re
import json
import glob
import math
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
FOLDER_JSON = "./json"        # folder with the *.json files
FOLDER_FIG = "./img"
FOLDER_TAB = "./tab"
METRICS = ["R2", "RMSE", "MAE", "CCC"]   # add "MAPE" only for strictly positive targets
REFERENCE_METRIC = "RMSE"
METRICS_MAX = ["R2", "R", "NSE", "KGE", "VAF", "WI", "A10","CCC"]  # higher is better
MIN_RUNS_STATS = 3                # minimum runs per model for ANOVA/Tukey
SAVE_FIG = True
SHOW_FIG = True
PALETTE = "mako"

MODEL_LABELS = {"tabicl": "TabICL", "xgb": "XGBoost", "elasticnet": "ElasticNet", "svr":"SVR"}

sns.set_context("paper", font_scale=1.5)
sns.set_style("white")
plt.rcParams["font.family"] = "serif"

for d in (FOLDER_FIG, FOLDER_TAB):
    os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------
# UTILITIES
# --------------------------------------------------------------------------
def model_label(name):
    return MODEL_LABELS.get(str(name).lower(), str(name).upper())


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    out = {
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "Bias": float(np.mean(err)),
        "R": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }
    # MAPE is meaningless when the target crosses zero (Ks, log10_Ksat)
    out["MAPE"] = (float(np.mean(np.abs(err / y_true)))
                   if np.all(np.abs(y_true) > 1e-8) else np.nan)

    # A10: fração das previsões dentro de ±10% do valor observado
    # (mesma definição do permetrics: 0.9 <= y_pred/y_true <= 1.1)
    if np.all(np.abs(y_true) > 1e-8):
        ratio = y_pred / y_true
        out["A10"] = float(np.mean((ratio >= 0.9) & (ratio <= 1.1)))
    else:
        out["A10"] = np.nan

    out["CCC"] = float(2*np.cov(y_true, y_pred, ddof=0)[0,1] /
                   (y_true.var() + y_pred.var() + (y_true.mean()-y_pred.mean())**2))

    return out


def savefig(fig, name):
    if SAVE_FIG:
        path = os.path.join(FOLDER_FIG, name.replace(" ", "_"))
        fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
        fig.savefig(path + ".pdf", bbox_inches="tight")
    if SHOW_FIG:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------
def load_json_data(folder):
    """Return (df_results, records). records keeps y_true/y_pred/params."""
    rows, records = [], []
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        raise FileNotFoundError(f"No JSON files in {folder}")

    for fp in files:
        try:
            with open(fp, "r") as f:
                d = json.load(f)
            if isinstance(d, list):          # tolerate the old list format
                d = d[0]
            y_true, y_pred = d["y_true"], d["y_pred"]
            m = compute_metrics(y_true, y_pred)

            # cross-check with the metrics stored by the benchmark
            stored = d.get("metrics", {})
            if "r2" in stored and abs(stored["r2"] - m["R2"]) > 1e-3:
                warnings.warn(f"R2 mismatch in {os.path.basename(fp)}: "
                              f"stored={stored['r2']:.4f} computed={m['R2']:.4f}")

            timing = d.get("timing", {})
            hpo = d.get("hpo") or {}
            row = {
                "Dataset": d.get("dataset"),
                "Target": d.get("target"),
                "Domain": d.get("domain"),
                "Model": model_label(d.get("model")),
                "Run": d.get("run"),
                "Seed": d.get("seed"),
                "SplitHash": d.get("split", {}).get("hash"),
                "n_test": len(y_true),
                "Time (s)": timing.get("total_seconds"),
                "Fit (s)": timing.get("fit_seconds"),
                "HPO (s)": hpo.get("seconds"),
                "HPO CV R2": hpo.get("best_score"),
                "File": os.path.basename(fp),
            }
            row.update(m)
            rows.append(row)
            records.append({
                **{k: row[k] for k in ("Dataset", "Target", "Model", "Run")},
                "y_true": np.asarray(y_true, float),
                "y_pred": np.asarray(y_pred, float),
                "params": d.get("best_hyperparameters", {}),
            })
        except Exception as e:
            print(f"Error reading {fp}: {e}")

    return pd.DataFrame(rows), records


# --------------------------------------------------------------------------
# 2. TABLES
# --------------------------------------------------------------------------
def format_df_table(df, ref_col, columns, tag):
    fmt = pd.DataFrame()
    for metric in columns:
        agg = df.groupby(ref_col)[metric].agg(["mean", "std"])
        fmt[metric] = agg.apply(
            lambda r: f"{r['mean']:.3f} (± {r['std']:.3f})" if pd.notnull(r["std"])
            else f"{r['mean']:.3f}", axis=1)
    latex = fmt.to_latex(caption=f"Performance metrics by model, {tag} (mean ± std).",
                         label=f"tab:summary_{tag}", escape=False,
                         column_format="l" + "c" * len(fmt.columns))
    with open(os.path.join(FOLDER_TAB, f"model_summary_{tag}.tex"), "w") as f:
        f.write(latex)
    return fmt


# --------------------------------------------------------------------------
# 3. PLOTS
# --------------------------------------------------------------------------
def plot_model_metrics(df, metrics, tag):
    ncols = 2
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for ax, metric in zip(axes, metrics):
        s = df.groupby("Model")[metric].agg(["mean", "std", "count"]).reset_index()
        s["sem"] = (s["std"] / np.sqrt(s["count"])).fillna(0)
        bars = ax.bar(s["Model"], s["mean"], yerr=s["sem"], capsize=6,
                      color=sns.color_palette(PALETTE, len(s)), alpha=0.85,
                      edgecolor="black", linewidth=1.0,
                      error_kw={"elinewidth": 1.6, "ecolor": "#d62728"})
        for b, mval, sem in zip(bars, s["mean"], s["sem"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + sem * 1.2,
                    f"{mval:.3f}", ha="center", va="bottom", fontweight="bold",
                    rotation=90)
        ax.set_ylabel(metric, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        sns.despine(ax=ax)
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    fig.tight_layout()
    savefig(fig, f"{tag}_cmp_metrics")


def run_anova_and_tukey(df, metrics, tag):
    counts = df.groupby("Model").size()
    valid = counts[counts >= MIN_RUNS_STATS].index.tolist()
    if len(valid) < 2:
        print(f"[{tag}] ANOVA skipped: need >=2 models with >={MIN_RUNS_STATS} runs "
              f"(counts: {counts.to_dict()})")
        return
    sub = df[df["Model"].isin(valid)]
    res = []
    for metric in metrics:
        groups = [g[metric].dropna().values for _, g in sub.groupby("Model")]
        if any(len(g) < 2 for g in groups) or np.isnan(np.concatenate(groups)).any():
            continue
        f, p = stats.f_oneway(*groups)
        print(f"\n[{tag}] ANOVA {metric}: F={f:.2f}, p={p:.4g}")
        print(pairwise_tukeyhsd(endog=sub[metric], groups=sub["Model"], alpha=0.05).summary())
        res.append({"Metric": metric, "F-value": f"{f:.3f}", "p-value": f"{p:.3e}"})
    if res:
        out = pd.DataFrame(res).set_index("Metric").T
        with open(os.path.join(FOLDER_TAB, f"anova_summary_{tag}.tex"), "w") as fh:
            fh.write(out.to_latex(caption=f"ANOVA across models, {tag}.",
                                  label=f"tab:anova_{tag}", escape=False,
                                  column_format="l" + "c" * out.shape[1]))


def compute_performance_index(df, metrics, tag):
    """Per-run PI = mean of min-max normalised metrics (errors inverted)."""
    df = df.copy()
    norm = df[metrics].copy()
    for c in metrics:
        rng = norm[c].max() - norm[c].min()
        norm[c] = (norm[c] - norm[c].min()) / rng if rng > 0 else 0.5
        if c not in METRICS_MAX:
            norm[c] = 1 - norm[c]
    df["PI"] = norm.mean(axis=1)
    ms = df.groupby("Model")["PI"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    ms = ms.reset_index()
    ms["Rank"] = ms.index + 1
    print(f"\n[{tag}] Mean PI per model:\n{ms[['Rank', 'Model', 'mean', 'std']]}")

    ms["PI"] = ms.apply(lambda r: f"{r['mean']:.3f} (± {r['std']:.3f})"
                        if pd.notnull(r["std"]) else f"{r['mean']:.3f}", axis=1)
    with open(os.path.join(FOLDER_TAB, f"pi_scores_{tag}.tex"), "w") as f:
        f.write(ms[["Rank", "Model", "PI"]].to_latex(
            index=False, escape=False, column_format="ccl",
            caption=f"Mean PI across runs, {tag}.", label=f"tab:pi_{tag}"))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    err = ms["std"].fillna(0)
    bars = ax.bar(ms["Model"], ms["mean"], yerr=err, capsize=6, alpha=0.85,
                  edgecolor="black", color=sns.color_palette(PALETTE, len(ms)))
    for b, v, e in zip(bars, ms["mean"], err):
        ax.text(b.get_x() + b.get_width() / 2, v + e * 1.1, f"{v:.3f}",
                ha="center", va="bottom", fontweight="bold", rotation=90)
    ax.set_ylabel("Performance Index (PI)", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    sns.despine(ax=ax)
    fig.tight_layout()
    savefig(fig, f"{tag}_pi")
    return df


def analyze_training_times(df, tag):
    s = (df.groupby("Model")["Time (s)"]
         .agg(["count", "mean", "std", "min", "median", "max"]).round(3)
         .sort_values("mean").reset_index())
    s.insert(0, "Rank", range(1, len(s) + 1))
    s["mean ± std"] = s.apply(lambda r: f"{r['mean']:.2f} (±{r['std']:.2f})"
                              if pd.notnull(r["std"]) else f"{r['mean']:.2f}", axis=1)
    print(f"\n[{tag}] Time statistics (total = HPO + fit + inference):\n"
          f"{s[['Rank', 'Model', 'count', 'mean ± std', 'min', 'median', 'max']]}")
    with open(os.path.join(FOLDER_TAB, f"training_times_{tag}.tex"), "w") as f:
        f.write(s[["Rank", "Model", "mean ± std", "count"]].to_latex(
            index=False, escape=False, column_format="rllr",
            caption=f"Total time per model, {tag}.", label=f"tab:time_{tag}"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, y="Model", x="Time (s)", orient="h",
                palette=PALETTE, width=0.6, ax=ax)
    sns.stripplot(data=df, y="Model", x="Time (s)", orient="h",
                  color="black", alpha=0.7, size=5, ax=ax)
    ax.set_xscale("log")
    ax.set_xlabel("Total time (s, log scale)")
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    sns.despine(left=True)
    fig.tight_layout()
    savefig(fig, f"{tag}_time_boxplot")
    return s


def plot_error_vs_time(df, tag):
    """Replaces the old RMSE-vs-uncertainty plot."""
    g = df.groupby("Model").agg(RMSE=(REFERENCE_METRIC, "mean"),
                                RMSE_sd=(REFERENCE_METRIC, "std"),
                                Time=("Time (s)", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.scatterplot(data=g, x="Time", y="RMSE", hue="Model", style="Model",
                    s=200, palette="tab10", ax=ax)
    ax.errorbar(g["Time"], g["RMSE"], yerr=g["RMSE_sd"].fillna(0), fmt="none",
                ecolor="gray", alpha=0.6, capsize=4)
    ax.set_xscale("log")
    ax.set_xlabel("Mean total time (s, log scale)")
    ax.set_ylabel(REFERENCE_METRIC)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    savefig(fig, f"{tag}_rmse_vs_time")


def plot_best_run_per_model(records, tag):
    best = {}
    for r in records:
        r2 = compute_metrics(r["y_true"], r["y_pred"])["R2"]
        if r["Model"] not in best or r2 > best[r["Model"]][0]:
            best[r["Model"]] = (r2, r)
    cmap = plt.get_cmap("tab10")
    for i, (model, (r2, r)) in enumerate(sorted(best.items())):
        yt, yp = r["y_true"], r["y_pred"]
        rmse = compute_metrics(yt, yp)["RMSE"]
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        pad = 0.05 * (hi - lo)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(yt, yp, alpha=0.7, edgecolor="k", color=cmap(i), s=50)
        ax.plot([lo, hi], [lo, hi], "r--", lw=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{tag} - best {model} (run {r['Run']})\n"
                     f"R² = {r2:.3f}, RMSE = {rmse:.3f}")
        ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()
        savefig(fig, f"{tag}_best_scatter_{model}")


def plot_taylor_diagram(records, tag):
    """Normalised Taylor-style diagram: radius = std_pred/std_obs, angle = arccos(r)."""
    models = sorted({r["Model"] for r in records})
    colors = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(models)}
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(np.linspace(0, np.pi / 2, 100), [1] * 100, "k--", alpha=0.5)
    ax.plot(0, 1, "k*", markersize=14, label="Observed")
    for r in records:
        sd = np.std(r["y_pred"]) / np.std(r["y_true"])
        corr = np.corrcoef(r["y_true"], r["y_pred"])[0, 1]
        ax.plot(np.arccos(np.clip(corr, -1, 1)), sd, "o",
                color=colors[r["Model"]], label=r["Model"], alpha=0.8)
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), bbox_to_anchor=(1.3, 1.05))
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_thetamax(90)
    ax.set_title("Taylor diagram (normalised std; angle = arccos r)")
    fig.tight_layout()
    savefig(fig, f"{tag}_taylor")


def plot_model_params_distribution(records, tag):
    data = defaultdict(lambda: defaultdict(list))
    for r in records:
        for p, v in (r["params"] or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                data[r["Model"]][p].append(v)
    for model, params in data.items():
        n = len(params)
        if n == 0:
            continue
        ncols = min(4, n)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.2 * nrows))
        axes = np.atleast_1d(axes).flatten()
        for ax, (p, vals) in zip(axes, params.items()):
            sns.boxplot(y=pd.Series(vals), ax=ax, color="skyblue")
            sns.stripplot(y=pd.Series(vals), ax=ax, color=".25", size=5)
            if min(vals) > 0 and max(vals) / min(vals) > 100:
                ax.set_yscale("log")
            ax.set_ylabel(p)
            ax.grid(True, linestyle="--", alpha=0.5)
        for ax in axes[n:]:
            ax.set_visible(False)
        fig.suptitle(f"{tag} - {model} tuned hyperparameters", y=1.0)
        fig.tight_layout()
        savefig(fig, f"{tag}_params_{model}")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
if __name__ == "__main__":
    df_all, rec_all = load_json_data(FOLDER_JSON)
    print(f"Loaded {len(df_all)} files; datasets/targets: "
          f"{df_all.groupby(['Dataset', 'Target']).size().to_dict()}")
    df_all.to_csv(os.path.join(FOLDER_TAB, "all_runs.csv"), index=False)

    summary = []
    for (dataset, target), df in df_all.groupby(["Dataset", "Target"]):
        tag = f"{dataset}_{target}".replace(".", "p")
        print("\n" + "=" * 70 + f"\nGROUP: {dataset} / {target}\n" + "=" * 70)

        metrics = [m for m in METRICS if df[m].notna().all()]
        if len(metrics) < len(METRICS):
            print(f"[{tag}] dropped metrics with NaN: {set(METRICS) - set(metrics)}")

        # sanity check: models of the same run must share the same test split
        chk = df.groupby("Run")["SplitHash"].nunique()
        if (chk > 1).any():
            warnings.warn(f"[{tag}] runs with different split hashes across models: "
                          f"{chk[chk > 1].index.tolist()}")

        records = [r for r in rec_all
                   if r["Dataset"] == dataset and r["Target"] == target]

        print(format_df_table(df, "Model", metrics, tag))
        plot_model_metrics(df, metrics, tag)
        run_anova_and_tukey(df, metrics, tag)
        df_pi = compute_performance_index(df, metrics, tag)
        analyze_training_times(df, tag)
        plot_error_vs_time(df, tag)
        plot_best_run_per_model(records, tag)
        plot_taylor_diagram(records, tag)
        plot_model_params_distribution(records, tag)

        s = df_pi.groupby("Model")[metrics + ["PI", "Time (s)"]].mean()
        s["n_runs"] = df_pi.groupby("Model").size()
        s.insert(0, "Target", target)
        s.insert(0, "Dataset", dataset)
        summary.append(s.reset_index())

    pd.concat(summary).to_csv(os.path.join(FOLDER_TAB, "summary_all_groups.csv"), index=False)
    print(f"\nDone. Figures in {FOLDER_FIG}, tables in {FOLDER_TAB}.")
