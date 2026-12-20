#!/usr/bin/env python3
"""Single analysis entry point for Paper 03.

Generates professional English figures and tables in LaTeX and
Markdown from experiment results already in the repository.

Usage, from the repository root:
    python3 scripts/analyze_paper03.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "papers/03_merged_foundation_pedotransfer/analysis"
COLORS = {"Amazon": "#0072B2", "Brazil": "#009E73",
          "Denmark": "#D55E00", "K10": "#CC79A7",
          "Ks": "#E69F00", "Ksat": "#000000"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25})


def delta_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, target), group in frame.groupby(
            ["dataset", "target"]):
        pivot = group.pivot_table(index="seed", columns="model",
                                  values="R2")
        baseline = pivot.drop(columns=["TabICL"]).mean().idxmax()
        delta = pivot["TabICL"] - pivot[baseline]
        rng = np.random.default_rng(0)
        boots = [rng.choice(delta, size=len(delta),
                            replace=True).mean()
                 for _ in range(2000)]
        rows.append({
            "dataset": dataset, "target": target,
            "baseline": baseline, "delta_r2": delta.mean(),
            "ci_low": np.percentile(boots, 2.5),
            "ci_high": np.percentile(boots, 97.5),
            "wins": int((delta > 0).sum()),
            "n_pairs": len(delta)})
    return pd.DataFrame(rows)


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / f"{name}.csv", index=False)
    lines = ["| " + " | ".join(frame.columns) + " |",
             "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v)
                 for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    (OUT / f"{name}.md").write_text("\n".join(lines))
    cols = "l" * len(frame.columns)
    tex = [r"\begin{tabular}{" + cols + "}", r"\toprule",
           " & ".join(frame.columns) + r" \\", r"\midrule"]
    for row in frame.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v)
                 for v in row]
        tex.append(" & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(tex))


def delta_figure(table: pd.DataFrame) -> None:
    order = {name: i for i, name in enumerate(COLORS)}
    table = table.assign(order=table["dataset"].map(order))
    table = table.sort_values(["order", "delta_r2"])
    fig, ax = plt.subplots(figsize=(8.5, 10))
    for i, row in enumerate(table.itertuples()):
        ax.errorbar(row.delta_r2, i,
                    xerr=[[row.delta_r2 - row.ci_low],
                          [row.ci_high - row.delta_r2]],
                    fmt="o", markersize=5, capsize=3,
                    color=COLORS[row.dataset])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(
        [f"{r.dataset} {r.target} vs {r.baseline}"
         for r in table.itertuples()], fontsize=9)
    ax.set_xlabel(r"$\Delta R^2$ = $R^2$(TabICL) $-$ "
                  r"$R^2$(best baseline), paired bootstrap 95% CI")
    ax.set_title("TabICL advantage by target\n"
                 r"worse $\leftarrow$ 0 $\rightarrow$ better")
    for name, color in COLORS.items():
        ax.plot([], [], "o", color=color, label=name)
    ax.legend(frameon=False, loc="lower right", title="Dataset")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"delta_r2_forest.{ext}", dpi=300)
    plt.close(fig)


def pareto_figure(metrics: pd.DataFrame) -> pd.DataFrame:
    summary = (metrics.groupby(["dataset", "depth"])
               .agg(r2=("r2_macro", "mean"),
                    r2_std=("r2_macro", "std"),
                    params=("params", "mean"),
                    seconds=("seconds", "mean"))
               .reset_index())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, dataset in zip(axes, ["Amazon", "Brazil", "Denmark"]):
        group = summary[summary["dataset"] == dataset]
        ax.errorbar(group["params"], group["r2"],
                    yerr=group["r2_std"], marker="o", capsize=3,
                    color="#0072B2", alpha=0.75)
        best, front = -9.0, []
        for row in group.sort_values("params").itertuples():
            if row.r2 > best:
                front.append(row)
                best = row.r2
        ax.plot([r.params for r in front], [r.r2 for r in front],
                "s-", color="#D55E00", linewidth=2.5, markersize=8,
                label="Non-dominated front")
        for row in group.itertuples():
            ax.annotate(f"M{int(row.depth)}", (row.params, row.r2),
                        fontsize=8, xytext=(3, 3),
                        textcoords="offset points")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(dataset)
        ax.set_xlabel("Trainable parameters")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Macro $R^2$")
    fig.suptitle("Neural depth: accuracy against complexity")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"depth_pareto.{ext}", dpi=300)
    plt.close(fig)
    return summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ret = pd.read_csv(ROOT / "papers/01_depth_failure_retention"
                      / "results/tabicl_retention/metrics_by_run.csv")
    cond = pd.read_csv(ROOT / "papers/02_foundation_conductivity"
                       / "results/tabicl_conductivity/metrics_by_run.csv")
    frame = pd.concat([ret, cond], ignore_index=True)
    main_table = (frame.groupby(["dataset", "target", "model"])
                  .agg(r2_mean=("R2", "mean"), r2_std=("R2", "std"),
                       rmse_mean=("RMSE", "mean"),
                       mae_mean=("MAE", "mean"),
                       seconds_mean=("seconds", "mean"))
                  .reset_index())
    save_table(main_table, "table_main")
    deltas = delta_table(frame)
    save_table(deltas, "table_delta_r2_by_target")
    delta_figure(deltas)
    depth_path = (ROOT / "papers/01_depth_failure_retention"
                  / "results/depth_sweep/metrics_by_run.csv")
    if depth_path.exists():
        summary = pareto_figure(pd.read_csv(depth_path))
        save_table(summary, "table_depth_pareto")
    print(f"Analysis products in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
