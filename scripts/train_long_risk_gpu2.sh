#!/usr/bin/env bash
set -euo pipefail

# GPU 2 launcher for LoNG Risk (LoNG-Toy-T1-v0)
# Usage:
#   ./scripts/train_long_risk_gpu2.sh smoke
#   ./scripts/train_long_risk_gpu2.sh full

MODE="${1:-smoke}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

if [[ "$MODE" == "smoke" ]]; then
  python3 -m long_t1.isaac.toy_train \
    --config configs/toy_isaac.yaml \
    --device cuda:0 \
    --num-envs 16 \
    --iterations 3 \
    --smoke
elif [[ "$MODE" == "full" ]]; then
  python3 -m long_t1.isaac.toy_train \
    --config configs/toy_isaac.yaml \
    --device cuda:0 \
    --num-envs 1024 \
    --iterations 2000
else
  echo "Usage: $0 [smoke|full]" >&2
  exit 1
fi
