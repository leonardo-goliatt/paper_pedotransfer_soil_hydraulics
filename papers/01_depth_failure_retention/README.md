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
