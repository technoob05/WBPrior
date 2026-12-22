#!/usr/bin/env bash
# Train and evaluate every arm of a job list on SUES-200.
# Usage: bash scripts/run_matched_study.sh configs/matched_study/jobs_main.txt runs/main
set -euo pipefail
jobs=$1
runs=$2
config=configs/matched_study/sues200_224.yaml
while read -r name aggregation assignment seed extra || [ -n "$name" ]; do
  [ -z "$name" ] && continue
  overrides=(--set "AGGREGATION=$aggregation" --set "ASSIGNMENT=$assignment")
  for item in ${extra//,/ }; do overrides+=(--set "$item"); done
  python scripts/train.py --config "$config" --seed "$seed" \
    --set "OUTPUT_DIR=$runs/$name" "${overrides[@]}" </dev/null
  python scripts/eval_severity.py --config "$config" \
    --ckpt "$runs/$name/wbprior_sues200_best.pth" \
    --out "$runs/$name/severity" "${overrides[@]}" </dev/null
done < "$jobs"
python scripts/analyze_matched_study.py --runs "$runs" --out "$runs/summary"
