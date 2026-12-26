#!/usr/bin/env bash
set -euo pipefail

mode="${1:-smoke}"
if (( $# )); then shift; fi
case "$mode" in
  smoke) options=(--smoke --out runs/long_pure_smoke) ;;
  full) options=(--out runs/long_pure_toy_trot) ;;
  *) echo "Usage: $0 [smoke|full] [training arguments]" >&2; exit 1 ;;
esac
exec "${PYTHON_BIN:-python}" -m long_t1.isaac.pure_toy_trot_train "${options[@]}" "$@"
