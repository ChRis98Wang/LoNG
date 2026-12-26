#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON_BIN:-python}" -m long_t1.isaac.toy_train --out runs/long_fmn "$@"
