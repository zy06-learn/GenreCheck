#!/usr/bin/env bash
# Usage: bash launch_v5.sh RUN_DIR APPROVED_BUDGET_USD   (source tracing v5.1, Claude Haiku 5.5)
set -euo pipefail
cd ~/projects/summary-verification-benchmark
C="$PWD/results/source_tracing_v51_20261116_code/evidence_v4_settings_20261115"
run="$1"; test -f "$run/plan.complete.json"
set -a; . ~/.config/svb/anthropic.env; set +a
export CUDA_VISIBLE_DEVICES= PYTHONPATH="$C"
exec envs/main/bin/python -u "$C/source_tracing_v51.py" run "$run" --budget-usd "$2"
