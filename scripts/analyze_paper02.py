#!/usr/bin/env python3
"""Paper 02 analysis products: tables, figures and statistical tests.

Reads papers/02_foundation_conductivity/results/tabicl_conductivity/
metrics_by_run.csv and predictions.csv, produced by
scripts/tabicl_conductivity.py or scripts/run_all_paper02.py.

Usage, from the repository root:
    python3 scripts/analyze_paper02.py

Outputs in papers/02_foundation_conductivity/analysis/:
    report.md                 reading guide with captions and caveats
    tables/table_main.csv     performance by dataset and model
    tables/table_main.tex     same table in LaTeX booktabs
    tables/table_paired.csv   TabICL against each control, paired seeds
    tables/table_paired.tex
    tables/table_ranking.csv  mean rank and win counts
    tables/table_cost.csv     runtime per fit
    figures/fig_r2_by_model.pdf and .png
    figures/fig_paired_delta.pdf and .png
    figures/fig_observed_predicted.pdf and .png
    figures/fig_residuals.pdf and .png
    figures/fig_cost_accuracy.pdf and .png

Statistics: paired deltas by holdout seed, Wilcoxon signed-rank test
with Holm correction across comparisons, rank-biserial effect size
and bootstrap confidence interval for the mean delta. Seeds share
overlapping test rows, so p-values are descriptive support for the
effect sizes, which carry the claim.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["TabICL", "XGB", "SVR", "KNN", "LR"]
COLORS = {"TabICL": "#1b6ca8", "XGB": "#c55a11", "SVR": "#548235",
          "KNN": "#7f6000", "LR": "#595959"}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def bootstrap_ci(delta: np.ndarray, rng: np.random.Generator,
                 n_boot: int = 10000) -> tuple[float, float]:
    means = rng.choice(delta, size=(n_boot, len(delta))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = "l" + "c" * (len(df.columns) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def save_fig(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path,
                   default=ROOT / "papers/02_foundation_conductivity"
                           / "results/tabicl_conductivity")
    p.add_argument("--output", type=Path,
                   default=ROOT / "papers/02_foundation_conductivity"
                           / "analysis")
    args = p.parse_args()

    metrics_path = args.results / "metrics_by_run.csv"
    preds_path = args.results / "predictions.csv"
    for path in (metrics_path, preds_path):
        if not path.exists():
            print(f"Falta {path}. Rode scripts/run_all_paper02.py antes.")
            return 1
    m = pd.read_csv(metrics_path)
    preds = pd.read_csv(preds_path)
    tables = args.output / "tables"
    figures = args.output / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(m["dataset"]))
    models = [x for x in MODELS if x in set(m["model"])]
    rng = np.random.default_rng(42)

    # ---- main table
    main_rows = []
    for (ds, model), g in m.groupby(["dataset", "model"]):
        main_rows.append({
            "dataset": ds, "model": model, "n_seeds": g["seed"].nunique(),
            "R2_mean": g["R2"].mean(), "R2_sd": g["R2"].std(),
            "R2_median": g["R2"].median(),
            "R2_iqr": g["R2"].quantile(0.75) - g["R2"].quantile(0.25),
            "RMSE_mean": g["RMSE"].mean(), "MAE_mean": g["MAE"].mean(),
            "bias_mean": g["bias"].mean(), "R_mean": g["R"].mean(),
            "seconds_mean": g["seconds"].mean(),
        })
    main_df = pd.DataFrame(main_rows)
    main_df["model"] = pd.Categorical(main_df["model"], models, ordered=True)
    main_df = main_df.sort_values(["dataset", "model"])
    main_df.to_csv(tables / "table_main.csv", index=False)
    tex_main = pd.DataFrame({
        "Dataset": main_df["dataset"], "Model": main_df["model"],
        "$R^2$": [f"{a:.3f} $\\pm$ {b:.3f}" for a, b in
                  zip(main_df["R2_mean"], main_df["R2_sd"])],
        "RMSE": [f"{v:.3f}" for v in main_df["RMSE_mean"]],
        "MAE": [f"{v:.3f}" for v in main_df["MAE_mean"]],
        "Bias": [f"{v:+.3f}" for v in main_df["bias_mean"]],
        "s/fit": [f"{v:.2f}" for v in main_df["seconds_mean"]],
    })
    (tables / "table_main.tex").write_text(latex_table(
        tex_main,
        "Hydraulic conductivity prediction over 20 holdouts, "
        "mean $\\pm$ standard deviation across seeds.",
        "tab:conductivity-main"))

    # ---- paired TabICL against each control
    paired_rows = []
    for ds in datasets:
        sub = m[m["dataset"] == ds]
        ref = sub[sub["model"] == "TabICL"].set_index("seed")
        for model in models:
            if model == "TabICL":
                continue
            ctrl = sub[sub["model"] == model].set_index("seed")
            common = ref.index.intersection(ctrl.index)
            d_r2 = (ref.loc[common, "R2"] - ctrl.loc[common, "R2"]).to_numpy()
            d_rmse = (ctrl.loc[common, "RMSE"]
                      - ref.loc[common, "RMSE"]).to_numpy()
            nonzero = d_r2[d_r2 != 0]
            if len(nonzero) >= 6:
                w = stats.wilcoxon(d_r2)
                ranks = stats.rankdata(np.abs(nonzero))
                r_rb = float((ranks[nonzero > 0].sum()
                              - ranks[nonzero < 0].sum()) / ranks.sum())
                pval = float(w.pvalue)
            else:
                pval, r_rb = np.nan, np.nan
            lo, hi = bootstrap_ci(d_r2, rng)
            paired_rows.append({
                "dataset": ds, "control": model, "n_pairs": len(common),
                "delta_R2_mean": d_r2.mean(),
                "delta_R2_median": np.median(d_r2),
                "delta_R2_ci_low": lo, "delta_R2_ci_high": hi,
                "delta_RMSE_mean": d_rmse.mean(),
                "wins": int(np.sum(d_r2 > 0)),
                "win_rate": float(np.mean(d_r2 > 0)),
                "wilcoxon_p": pval, "rank_biserial": r_rb,
                "shapiro_p_delta": float(stats.shapiro(d_r2).pvalue),
                "ks_2samp_p": float(stats.ks_2samp(
                    ref.loc[common, "R2"], ctrl.loc[common, "R2"]).pvalue),
            })
    paired = pd.DataFrame(paired_rows)
    paired["wilcoxon_p_holm"] = holm(paired["wilcoxon_p"].fillna(1).tolist())
    paired.to_csv(tables / "table_paired.csv", index=False)
    tex_paired = pd.DataFrame({
        "Dataset": paired["dataset"], "Control": paired["control"],
        "$\\Delta R^2$": [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in
                          zip(paired["delta_R2_mean"],
                              paired["delta_R2_ci_low"],
                              paired["delta_R2_ci_high"])],
        "Wins": [f"{w}/{n}" for w, n in
                 zip(paired["wins"], paired["n_pairs"])],
        "$p_{Holm}$": [f"{v:.3g}" for v in paired["wilcoxon_p_holm"]],
        "$r_{rb}$": [f"{v:+.2f}" for v in paired["rank_biserial"]],
    })
    (tables / "table_paired.tex").write_text(latex_table(
        tex_paired,
        "Paired comparison of TabICL against each control on identical "
        "holdouts. Positive $\\Delta R^2$ favors TabICL; intervals are "
        "bootstrap 95\\% confidence intervals over seeds.",
        "tab:conductivity-paired"))

    # ---- ranking and cost
    rank_rows = []
    for (ds, seed), g in m.groupby(["dataset", "seed"]):
        ranked = g.assign(rank=g["R2"].rank(ascending=False))
        for _, r in ranked.iterrows():
            rank_rows.append({"dataset": ds, "model": r["model"],
                              "rank": r["rank"]})
    ranking = (pd.DataFrame(rank_rows)
               .groupby(["dataset", "model"])["rank"]
               .agg(["mean", "median"]).reset_index()
               .rename(columns={"mean": "mean_rank",
                                "median": "median_rank"}))
    ranking.to_csv(tables / "table_ranking.csv", index=False)
    cost = (m.groupby(["dataset", "model"])["seconds"]
            .agg(["mean", "median", "std"]).reset_index())
    cost.to_csv(tables / "table_cost.csv", index=False)

    # ---- figures
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4),
                             sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        data = [m[(m["dataset"] == ds) & (m["model"] == x)]["R2"]
                for x in models]
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticklabels(models)
        for patch, x in zip(bp["boxes"], models):
            patch.set_facecolor(COLORS[x]); patch.set_alpha(0.55)
        for i, values in enumerate(data, start=1):
            ax.scatter(rng.normal(i, 0.05, len(values)), values,
                       s=14, color="black", alpha=0.55, zorder=3)
        ax.set_title(ds); ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    axes[0][0].set_ylabel("$R^2$ per holdout")
    fig.suptitle("Conductivity prediction across 20 holdouts")
    save_fig(fig, figures, "fig_r2_by_model")

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(paired) + 2))
    labels = [f"{r.dataset} vs {r.control}" for r in paired.itertuples()]
    y = np.arange(len(paired))[::-1]
    ax.errorbar(paired["delta_R2_mean"], y,
                xerr=[paired["delta_R2_mean"] - paired["delta_R2_ci_low"],
                      paired["delta_R2_ci_high"] - paired["delta_R2_mean"]],
                fmt="o", color=COLORS["TabICL"], capsize=4)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired $\\Delta R^2$, TabICL minus control, 95% CI")
    ax.grid(axis="x", alpha=0.3)
    save_fig(fig, figures, "fig_paired_delta")

    best_control = {}
    for ds in datasets:
        sub = main_df[(main_df["dataset"] == ds)
                      & (main_df["model"] != "TabICL")]
        best_control[ds] = str(sub.loc[sub["R2_mean"].idxmax(), "model"])
    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4),
                             squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for model in ["TabICL", best_control[ds]]:
            g = preds[(preds["dataset"] == ds) & (preds["model"] == model)]
            ax.scatter(g["y_true"], g["y_pred"], s=7, alpha=0.28,
                       color=COLORS[model], label=model)
        lo = min(preds[preds["dataset"] == ds]["y_true"].min(),
                 preds[preds["dataset"] == ds]["y_pred"].min())
        hi = max(preds[preds["dataset"] == ds]["y_true"].max(),
                 preds[preds["dataset"] == ds]["y_pred"].max())
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_title(f"{ds}, TabICL vs {best_control[ds]}")
        ax.set_xlabel("Observed, log scale"); ax.legend(frameon=False)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Predicted, log scale")
    save_fig(fig, figures, "fig_observed_predicted")

    fig, axes = plt.subplots(1, len(datasets), figsize=(4 * len(datasets), 4),
                             squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for model in ["TabICL", best_control[ds]]:
            g = preds[(preds["dataset"] == ds) & (preds["model"] == model)]
            ax.scatter(g["y_true"], g["y_pred"] - g["y_true"], s=7,
                       alpha=0.28, color=COLORS[model], label=model)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(ds); ax.set_xlabel("Observed, log scale")
        ax.legend(frameon=False); ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Residual, predicted minus observed")
    save_fig(fig, figures, "fig_residuals")

    fig, ax = plt.subplots(figsize=(7, 5))
    for _, r in main_df.iterrows():
        ax.scatter(r["seconds_mean"], r["R2_mean"], s=90,
                   color=COLORS[str(r["model"])], alpha=0.8)
        ax.annotate(f"{r['dataset']} {r['model']}",
                    (r["seconds_mean"], r["R2_mean"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean seconds per fit, log scale")
    ax.set_ylabel("Mean $R^2$")
    ax.grid(alpha=0.3)
    save_fig(fig, figures, "fig_cost_accuracy")


    # ---- Leo sequence: extended metrics, PI, uncertainty, Taylor, ANOVA
    ext_rows = []
    for (ds, model, seed), g in preds.groupby(["dataset", "model", "seed"]):
        yt, yp = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        resid = yp - yt
        ext_rows.append({
            "dataset": ds, "model": model, "seed": seed,
            "MAPE": float(np.mean(np.abs(resid[yt != 0] / yt[yt != 0])) * 100),
            "A10": float(np.mean(np.abs(resid) <= 0.10 * np.abs(yt))),
            "residual_mad": float(np.median(np.abs(
                resid - np.median(resid)))),
            "std_pred": float(np.std(yp)), "std_true": float(np.std(yt)),
            "corr": float(np.corrcoef(yt, yp)[0, 1]),
        })
    ext = pd.DataFrame(ext_rows)
    ext.to_csv(tables / "table_extended_metrics_by_run.csv", index=False)

    pi_rows = []
    for ds in datasets:
        sub = main_df[main_df["dataset"] == ds].copy()
        sub = sub.merge(ext.groupby(["dataset", "model"])[["MAPE", "A10"]]
                        .mean().reset_index(), on=["dataset", "model"])
        score = np.zeros(len(sub))
        for col, higher in [("R2_mean", True), ("R_mean", True),
                            ("RMSE_mean", False), ("MAE_mean", False),
                            ("MAPE", False), ("A10", True)]:
            values = sub[col].to_numpy(float)
            span = values.max() - values.min()
            norm = (values - values.min()) / span if span else np.ones_like(values)
            score += (norm if higher else 1 - norm) / 6
        sub["PI"] = score
        sub["rank"] = sub["PI"].rank(ascending=False).astype(int)
        pi_rows.append(sub[["dataset", "model", "PI", "rank",
                            "MAPE", "A10"]])
    pi = pd.concat(pi_rows).sort_values(["dataset", "rank"])
    pi.to_csv(tables / "table_performance_index.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    unc = ext.merge(m[["dataset", "model", "seed", "RMSE"]],
                    on=["dataset", "model", "seed"])
    for model in models:
        g = unc[unc["model"] == model]
        ax.scatter(g["residual_mad"], g["RMSE"], s=45, alpha=0.75,
                   color=COLORS[model], label=model)
    ax.set_xlabel("Residual MAD per holdout")
    ax.set_ylabel("RMSE per holdout")
    ax.legend(frameon=False); ax.grid(alpha=0.3)
    save_fig(fig, figures, "fig_uncertainty")

    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(4 * len(datasets), 4), squeeze=False,
                             subplot_kw={"projection": "polar"})
    for ax, ds in zip(axes[0], datasets):
        g = ext[ext["dataset"] == ds].groupby("model").mean(numeric_only=True)
        std_true = float(g["std_true"].iloc[0])
        ax.scatter([0], [std_true], s=110, marker="*", color="black",
                   label="Observed")
        for model in models:
            if model in g.index:
                theta = np.arccos(np.clip(g.loc[model, "corr"], -1, 1))
                ax.scatter([theta], [g.loc[model, "std_pred"]], s=70,
                           color=COLORS[model], label=model)
        ax.set_title(ds, pad=18)
        ax.set_thetamin(0); ax.set_thetamax(90)
        ax.legend(frameon=False, fontsize=8, loc="upper right",
                  bbox_to_anchor=(1.35, 1.15))
    fig.suptitle("Taylor diagram, angle is arccos of correlation")
    save_fig(fig, figures, "fig_taylor")

    anova_rows = []
    for ds in datasets:
        for metric in ["R2", "RMSE", "MAE"]:
            groups = [m[(m["dataset"] == ds) & (m["model"] == x)][metric]
                      for x in models]
            f_stat, p_val = stats.f_oneway(*groups)
            anova_rows.append({"dataset": ds, "metric": metric,
                               "F": float(f_stat), "p": float(p_val)})
    pd.DataFrame(anova_rows).to_csv(tables / "table_anova.csv", index=False)

    # ---- report
    lines = ["# Paper 02 analysis products", "",
             "Generated by `scripts/analyze_paper02.py` from "
             f"`{args.results}`.", "",
             "## Tables", "",
             "- `tables/table_main.csv` and `.tex`: performance by "
             "dataset and model over the holdout seeds.",
             "- `tables/table_paired.csv` and `.tex`: TabICL against "
             "each control on identical holdouts, with paired delta, "
             "bootstrap interval, win count, Holm corrected Wilcoxon "
             "p-value and rank-biserial effect size.",
             "- `tables/table_ranking.csv`: mean and median rank per "
             "dataset and model.",
             "- `tables/table_cost.csv`: runtime per fit.", "",
             "## Figures", "",
             "- `figures/fig_r2_by_model`: R2 distribution per holdout.",
             "- `figures/fig_paired_delta`: paired delta forest plot.",
             "- `figures/fig_observed_predicted`: observed against "
             "predicted, TabICL and best control, all holdouts pooled.",
             "- `figures/fig_residuals`: residual structure.",
             "- `figures/fig_cost_accuracy`: accuracy against runtime.",
             "- `figures/fig_uncertainty`: residual MAD against RMSE.",
             "- `figures/fig_taylor`: Taylor diagram per dataset.",
             "- `tables/table_performance_index.csv`: weighted PI "
             "over R2, R, RMSE, MAE, MAPE and A10.",
             "- `tables/table_anova.csv`: one-way ANOVA per metric. "
             "Paired Wilcoxon remains the primary test.", "",
             "## Headline numbers", ""]
    for _, r in main_df.iterrows():
        lines.append(f"- {r['dataset']} {r['model']}: R2 "
                      f"{r['R2_mean']:.3f} +- {r['R2_sd']:.3f}, RMSE "
                      f"{r['RMSE_mean']:.3f}, {r['seconds_mean']:.2f} s/fit.")
    lines += ["", "## Caveats", "",
              "- Duplicate audit of K10, Ks and Ksat is still pending. "
              "Numbers become claims only after that audit.",
              "- Holdout seeds share overlapping test rows. Effect "
              "sizes and paired deltas carry the claim, p-values are "
              "descriptive support.",
              "- Runtime reflects the machine and thread count of the "
              "run. Compare cost only within one uninterrupted run.", ""]
    (args.output / "report.md").write_text("\n".join(lines))
    print(f"Produtos em {args.output}")
    print(paired.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
