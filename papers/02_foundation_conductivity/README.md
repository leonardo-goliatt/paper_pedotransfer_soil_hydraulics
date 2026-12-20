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
