# Paper 01: Depth and failure in retention networks

Question: how does neural network depth affect soil water retention
pedotransfer functions on small datasets, why do shallow networks
collapse on the Amazon dataset, and how much do exact duplicates
inflate reported performance?

Datasets, cleaned: Brazil 833 rows, Denmark 185 rows, Amazon 192 rows.
Raw Denmark has 464 rows with 279 exact duplicates, archived as a
contaminated protocol.

Experiments: E1 depth sweep, E2 collapse ablation, E3 classical
baselines, E4 transfer between datasets, E5 leakage dose response.
Foundation model arm on retention lives in scripts/tabicl_retention.py,
reading data/processed.

Status: duplicate audit closed, clean rerun pending.

## What was done

Duplicate audit closed, Denmark numbers from the raw file frozen as a
contaminated protocol, foundation run on raw data complete with mean
R2 of 0.852 on Amazon, 0.863 on Brazil and 0.936 on contaminated
Denmark. Clean rerun protocol declared in
`../../docs/protocolo-rerodada-limpa.md`.

## How to run

From the repository root, with `datacovariate.xlsx` and `data.xlsx`
in `data/raw/`:

    python3 papers/01_depth_failure_retention/scripts/run_all.py --dry-run
    python3 papers/01_depth_failure_retention/scripts/run_all.py --threads 4

This cleans the data into `data/processed/` and runs the foundation
arm on Amazon, Brazil and Denmark, writing metrics, summary,
predictions and manifest to `results/tabicl_retention/`.
