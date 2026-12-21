#!/usr/bin/env bash
set -e

# 1. Auditoria dos dados
python3 check_data.py

# 2. Benchmark com scaler
python3 run_unified_ptf_benchmark.py \
    --datasets brazil ksat amazon denmark k10 ks \
    --runs 3 --trials 30 --inner-folds 5 \
    --mlp-epochs 200 \
    --scale-x --scale-y --device cuda \
    --models elasticnet knn svr xgb mlp tabicl \
    --out results/full_scaled/json

python3 analyze_unified_ptf_benchmark_fixed.py \
    --input results/full_scaled/json \
    --output results/full_scaled/paper \
    #--runs 20

# # 3. Benchmark sem scaler
# python3 run_unified_ptf_benchmark.py \
#     --datasets brazil ksat amazon denmark k10 ks \
#     --runs 20 --trials 30 --inner-folds 5 \
#     --mlp-epochs 300 \
#     --no-scale-x --no-scale-y --device cuda \
#     --models elasticnet knn svr xgb mlp tabicl \
#     --out results_v4/full_unscaled/json

# python3 analyze_unified_ptf_benchmark_fixed.py \
#     --input results_v4/full_unscaled/json \
#     --output results_v4/full_unscaled/paper \
#     --runs 20
