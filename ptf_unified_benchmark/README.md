# Unified PTF benchmark — v4

## Canonical data source

This version reads **only** the canonical files in `data/processed/`:

- `amazon.csv`
- `brazil.csv`
- `denmark.csv`
- `k10.csv`
- `ks.csv`
- `ksat.csv`

No legacy reader and no legacy train/test split is used.

The observed processed schemas used to build `data_loader.py` are:

- Amazon: 192 rows, 9 predictors, 8 targets
- Brazil: 833 rows, 5 predictors, 7 targets
- Denmark: 185 rows, 5 predictors, 4 targets
- K10: 452 rows, 10 predictors, 1 target
- Ks: 446 rows, 10 predictors, 1 target
- Ksat: 609 rows, 8 predictors, 1 target

Total: 22 single-output regression tasks.

## Models

Task-specific Bayesian HPO:
ElasticNet, KNN, SVR, XGBoost, MLP.

Foundation:
TabICL, fixed/pretrained, without dataset-specific HPO.

## First run

From the repository root:

```bash
unzip ptf_unified_benchmark_v4.zip
cp ptf_unified_benchmark_v4/*.py .
cp ptf_unified_benchmark_v4/run_smoke_test.sh .
python check_data.py
bash run_smoke_test.sh
```

Review the smoke-test output before launching the definitive experiment.

## Definitive benchmark

```bash
python run_unified_ptf_benchmark.py   --processed-dir data/processed   --out results_v4/json   --runs 20   --trials 30   --inner-folds 5   --models elasticnet knn svr xgb mlp tabicl
```

Then:

```bash
python analyze_unified_ptf_benchmark.py   --input results_v4/json   --output results_v4/paper
```

## Reproducibility

Each JSON contains dataset SHA-256, exact train/test indices, split hash,
target, model, HPO result, predictions, metrics and timings. Existing valid
JSONs are skipped automatically, allowing interrupted runs to resume.

## Scaling and device
Default: scale X and y for ElasticNet, KNN, SVR and MLP only.
Use `--no-scale-x` and/or `--no-scale-y` to disable external scaling.
XGBoost and TabICL are unchanged. MLP uses PyTorch with grouped early-stopping
validation (20% of its training partition); no TensorFlow. Use `--device cpu`
if CUDA is unavailable. Default MLP maximum is 300 epochs. Do not mix scaling
configurations or v3 results in the same JSON directory.
