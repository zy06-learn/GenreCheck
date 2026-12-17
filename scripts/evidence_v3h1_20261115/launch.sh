#!/usr/bin/env bash
# Usage: bash launch.sh RUN_DIR APPROVED_BUDGET_USD
set -euo pipefail
cd ~/projects/summary-verification-benchmark
C="$PWD/results/evidence_annotation_v3h1_20261115_code"
run="$1"; test -f "$run/plan.complete.json"
set -a; . ~/.config/svb/anthropic.env; set +a
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$C"
exec envs/main/bin/python -u "$C/unified_evidence_annotation_v3.py" run "$run" --budget-usd "$2"
