#!/usr/bin/env bash
# Redundancy-ladder pilot: every verifier on the ladder levels and on the Lm1 (evidence-only) reference.
# Each level is one timed batch (svb.run --input). Resumable: rerun the script to continue.
#   setsid nohup bash scripts/ladder_20261103/run_verifiers.sh > logs/ladder_20261103/run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
OUT=results/ladder_20261103
CONFIGS=${CONFIGS:-"summac-conv-vitc alignscore-large minicheck-ft5 factcg-official wecheck hhem-2.1-open infuse llm-qwen3.5-9b-direct halluguard-4b faithlens-8b"}
for c in $CONFIGS; do
  for f in ladder ladder_lm1; do
    echo "=== $(date -Is) $c $f"
    PYTHONPATH=src envs/main/bin/python -m svb.run --config "$c" --input "data/ladder_20261103/$f.jsonl" \
      --out "$OUT" --resume || echo "!!! $c $f exited with $?"
  done
done
echo "=== $(date -Is) all done"
