#!/usr/bin/env python3
"""Pareto front of accuracy against complexity for depth sweep.

Usage, from the repository root:
    python3 scripts/plot_depth_pareto.py \
        papers/01_depth_failure_retention/results/depth_sweep
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def pareto(frame: pd.DataFrame) -> pd.DataFrame:
    keep = []
    best = -1e18
    for _, row in frame.sort_values("params").iterrows():
        if row["r2"] > best:
            keep.append(row)
            best = row["r2"]
    return pd.DataFrame(keep)


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "papers/01_depth_failure_retention/results/depth_sweep")
    metrics = pd.read_csv(folder / "metrics_by_run.csv")
    summary = (metrics.groupby(["dataset", "depth", "recipe"])
               .agg(r2=("r2_macro", "mean"),
                    r2_std=("r2_macro", "std"),
                    params=("params", "mean"),
                    seconds=("seconds", "mean"))
               .reset_index())
    out = folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "table_depth_pareto.csv", index=False)
    datasets = sorted(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(5 * len(datasets), 4.5),
                             squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        group = summary[summary["dataset"] == dataset]
        for recipe, part in group.groupby("recipe"):
            ax.errorbar(part["params"], part["r2"],
                        yerr=part["r2_std"], marker="o",
                        capsize=3, alpha=0.6, label=recipe)
            front = pareto(part)
            ax.plot(front["params"], front["r2"], linewidth=2.5,
                    marker="s", markersize=8,
                    label=f"{recipe} non-dominated")
            for _, row in part.iterrows():
                ax.annotate(f"M{int(row['depth'])}",
                            (row["params"], row["r2"]), fontsize=7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Trainable parameters")
        ax.set_ylabel("Macro R2")
        ax.set_title(dataset)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"depth_pareto.{ext}", dpi=300)
    print(summary.to_string(index=False))
    print(f"Pareto figure in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
