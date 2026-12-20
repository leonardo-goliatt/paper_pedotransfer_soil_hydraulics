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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (dataset, recipe), group in summary.groupby(
            ["dataset", "recipe"]):
        label = f"{dataset} {recipe}"
        axes[0].errorbar(group["params"], group["r2"],
                         yerr=group["r2_std"], marker="o",
                         capsize=3, label=label)
        front = pareto(group)
        axes[0].plot(front["params"], front["r2"], linewidth=2)
        for _, row in group.iterrows():
            axes[0].annotate(f"M{int(row['depth'])}",
                             (row["params"], row["r2"]),
                             fontsize=7)
        axes[1].scatter(group["seconds"], group["r2"], label=label)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Trainable parameters")
    axes[0].set_ylabel("Macro R2")
    axes[0].set_title("Accuracy against complexity")
    axes[1].set_xlabel("Runtime per fit (s)")
    axes[1].set_ylabel("Macro R2")
    axes[1].set_title("Accuracy against cost")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"depth_pareto.{ext}", dpi=300)
    print(summary.to_string(index=False))
    print(f"Pareto figure in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
