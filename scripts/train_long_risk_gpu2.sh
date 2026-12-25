#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
PYTHON_BIN="${PYTHON_BIN:-python}"

exec "${PYTHON_BIN}" -m long_t1.isaac.toy_train \
  --config configs/toy_isaac.yaml \
  --device cuda:0 \
  --out runs/long_risk_gpu2 \
  "$@"
