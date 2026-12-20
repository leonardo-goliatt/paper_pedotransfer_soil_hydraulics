# Paper 02: Foundation models for hydraulic conductivity

Question: does a tabular foundation model without tuning beat
well-tuned classical controls for hydraulic conductivity
pedotransfer, and how much does single-holdout reporting overstate
performance?

Datasets: Sanga Ellert 105 rows, Klotar K10 and Ks 451 rows each,
Mehdi Ksat 718 rows. On the Sanga Ellert, tuned SVR beat the
foundation model; on the larger conductivity datasets the foundation
model led every target in the first complete run, pending duplicate
audit and feature ablation of retention-curve inputs and WC_s.

Experiments: E1 foundation benchmark in scripts/tabicl_conductivity.py,
E2 feature ablation, E3 holdout audit.

Status: first complete run on raw data, duplicate audit pending.

## What was done

First complete foundation run on raw data: mean R2 of 0.784 on K10,
0.473 on Ks and 0.761 on Ksat, leading every target against LR, SVR,
KNN and XGBoost on the same 20 holdouts. Cardinality corrected from
the run manifest: K10 and Ks have 451 rows each and Ksat has 718.

## How to run

From the repository root, with `klotar.xlsx` and `mehdi.xlsx` in
`data/raw/`:

    python3 scripts/run_all_paper02.py --dry-run
    python3 scripts/run_all_paper02.py --threads 4

This runs the conductivity benchmark on K10, Ks and Ksat, writing
metrics, summary, predictions and manifest to
`results/tabicl_conductivity/`.

## Analysis products

After the benchmark run, generate tables, figures and statistical
tests for the manuscript:

    python3 scripts/analyze_paper02.py

Outputs land in `papers/02_foundation_conductivity/analysis/`, with
LaTeX tables ready to include, figures in PDF and PNG, paired tests
with Holm correction and a report with captions and caveats.
