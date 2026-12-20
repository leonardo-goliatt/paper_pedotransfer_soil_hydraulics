#!/usr/bin/env python3
"""Run everything currently implemented for paper 01.

Usage, from the repository root:
    python3 papers/01_depth_failure_retention/scripts/run_all.py --dry-run
    python3 papers/01_depth_failure_retention/scripts/run_all.py --threads 4

Steps: data cleaning from data/raw to data/processed, then the
foundation model arm on the cleaned retention datasets. Depth sweep,
collapse ablation, baselines, transfer and leakage dose are declared
experiments E1 to E5 and enter here as their scripts land.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = Path(__file__).resolve().parents[1]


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

    for name in ("datacovariate.xlsx", "data.xlsx"):
        if not (ROOT / "data/raw" / name).exists():
            print(f"Missing data/raw/{name}. Copy the raw file first.")
            return 1
    run([sys.executable, "scripts/00_limpeza_dados.py"], args.dry_run)
    run([sys.executable,
         "papers/01_depth_failure_retention/scripts/tabicl_retention.py",
         "--datasets", "Amazon,Brazil,Denmark",
         "--device", args.device, "--threads", str(args.threads)],
        args.dry_run)
    print("Done. Results in papers/01_depth_failure_retention/results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
