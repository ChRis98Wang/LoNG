#!/usr/bin/env bash
set -euo pipefail

# GPU 2 launcher for Pure LoNG 7-terrain + Toy precision foothold + Universal Trot
# Usage:
#   ./scripts/train_long_pure_toy_trot.sh smoke
#   ./scripts/train_long_pure_toy_trot.sh full

MODE="${1:-smoke}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

if [[ "$MODE" == "smoke" ]]; then
  python3 -m long_t1.isaac.pure_toy_trot_train \
    --config configs/t1_pure_toy_trot.toml \
    --device cuda:0 \
    --num-envs 16 \
    --iterations 3 \
    --smoke
elif [[ "$MODE" == "full" ]]; then
  python3 -m long_t1.isaac.pure_toy_trot_train \
    --config configs/t1_pure_toy_trot.toml \
    --device cuda:0 \
    --num-envs 1024 \
    --iterations 2000
else
  echo "Usage: $0 [smoke|full]" >&2
  exit 1
fi
