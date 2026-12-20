#!/usr/bin/env python3
"""Run everything currently implemented for paper 02.

Usage, from the repository root:
    python3 scripts/run_all_paper02.py --dry-run
    python3 scripts/run_all_paper02.py --threads 4

Step: foundation model benchmark on K10, Ks and Ksat against LR, SVR,
KNN and XGBoost on the same 20 holdouts. Duplicate audit of the
conductivity datasets, feature ablation and holdout audit are declared
experiments and enter here as their scripts land.

Expected raw files: data/raw/klotar.xlsx and data/raw/mehdi.xlsx.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], dry: bool) -> None:
    print("+", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true",
                   help="print the commands without executing")
    args = p.parse_args()

    for name in ("klotar.xlsx", "mehdi.xlsx"):
        if not (ROOT / "data/raw" / name).exists():
            print(f"Missing data/raw/{name}. Copy the raw file first.")
            return 1
    run([sys.executable, "scripts/02_limpeza_condutividade.py"],
        args.dry_run)
    run([sys.executable,
         "scripts/tabicl_conductivity.py",
         "--datasets", "K10,Ks,Ksat",
         "--processed", "--group-by-inputs",
         "--device", args.device, "--threads", str(args.threads)],
        args.dry_run)
    print("Done. Results in papers/02_foundation_conductivity/results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
