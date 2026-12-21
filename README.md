# Tabular Foundation Models for Soil Hydraulic Pedotransfer Functions

Unified benchmark of soil hydraulic pedotransfer functions, comparing the TabICL tabular foundation model against classical controls tuned by Bayesian hyperparameter optimization.

## Research question

Does a tabular foundation model with no per-dataset tuning outperform well-tuned classical controls under honest validation, with duplicate cleaning, grouped partitions by repeated input vector, and paired statistics?

## Datasets and targets

Six datasets, 22 single-output regression tasks:

- Water retention: Amazon with 192 rows and 8 targets, Brazil with 833 rows and 7 targets, Denmark with 185 rows and 4 targets.
- Hydraulic conductivity: K10 with 452 rows, Ks with 446 rows, log10 Ksat with 609 rows.

Canonical data live in `ptf_unified_benchmark/data/processed/`, one CSV per dataset. No legacy reader and no legacy split.

## Models

ElasticNet, KNN, SVR, and XGBoost with Bayesian HPO inside each outer training set. TabICL fixed, with no per-dataset HPO. Every model builds one model per target. MLP was removed from the runs due to runtime cost.

## Protocol

Identical 70/30 outer partitions per dataset, target, and run. Repeated input vectors stay grouped in the same partition. X and y scaling for ElasticNet, KNN, and SVR, fitted inside training only. Each fit writes a rich JSON record with dataset hash, train and test indices, hyperparameters, predictions, metrics, uncertainty, and timings. Existing valid JSON records are skipped, so an interrupted run resumes without redoing work.

## Repository layout

- `ptf_unified_benchmark/run_unified_ptf_benchmark.py`: benchmark runner.
- `ptf_unified_benchmark/data_loader.py`: canonical CSV loading and validation, failing loudly on missing, extra, NaN, or non-numeric columns.
- `ptf_unified_benchmark/check_data.py`: processed data checks.
- `ptf_unified_benchmark/run_smoke_test.sh`: quick smoke test.
- `ptf_unified_benchmark/run_complete.sh`: full run.
- `ptf_unified_benchmark/sandbox/`: analyzers under development.
- `ptf_unified_benchmark/results/`: audit and results, including `full_scaled/paper_without_mlp/` with CSV and LaTeX tables and PNG, PDF, and SVG figures.
- `git_update.sh`: repository update helper.

## How to run

```bash
cd ptf_unified_benchmark
pip install -r requirements.txt
bash run_smoke_test.sh
bash run_complete.sh
```

Definitive run uses 20 repetitions and an explicit model list without MLP, so the audit closes on the right denominator.

## Current status

Pilot with 3 runs and 5 models completed in `results/full_scaled/paper_without_mlp/`. TabICL leads the overall macro score, ties tuned SVR on Brazil, loses on Ks, and keeps a wide margin on Ksat after cleaning and grouping. The full 20-run benchmark is the next step.

## Dataset references

- Kotlar et al. 2019, Vadose Zone Journal, DOI 10.2136/vzj2019.06.0063, Brazil and Denmark retention.
- Kotlar, Iversen, and van Lier 2019, Vadose Zone Journal, DOI 10.2136/vzj2018.07.0141, Dryad data DOI 10.5061/dryad.ph0b6k8, Danish K10 and Ks.
- Rahmati et al. 2018, Earth System Science Data, DOI 10.5194/essd-10-1237-2018, SWIG global database for Ksat.
- Granata, Di Nunno, and Modoni 2022, Water, DOI 10.3390/w14111729, modeling subset over SWIG.
