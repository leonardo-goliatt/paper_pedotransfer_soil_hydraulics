#!/usr/bin/env bash
set -euo pipefail
python3 check_data.py --processed-dir data/processed
python3 run_unified_ptf_benchmark.py \
  --processed-dir data/processed \
  --out results_v4/smoke_json \
  --datasets brazil ksat \
  --mlp-epochs 10 --runs 1 --trials 2 --inner-folds 3 \
  --models elasticnet knn svr xgb mlp tabicl
python3 analyze_unified_ptf_benchmark.py \
  --input results_v4/smoke_json \
  --output results_v4/smoke_paper


python3 run_unified_ptf_benchmark.py \
    --datasets  brazil ksat amazon denmark k10 ks \
    --runs 1 \
    --trials 2 \
    --inner-folds 5 \
    --no-scale-x \
    --no-scale-y \
    --device cuda \
    --out results_v4/smoke_unscaled/json \
    --mlp-epochs 10 --runs 1 --trials 2 --inner-folds 3 \
    --models elasticnet knn svr xgb mlp tabicl