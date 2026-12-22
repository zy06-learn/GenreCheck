#!/usr/bin/env bash
# Run verifiers on one input file, one after another on one GPU, so that latency is measured without other load.
#   bash scripts/run_verifiers.sh data/benchmark/natural.jsonl                      # all local configurations
#   bash scripts/run_verifiers.sh data/benchmark/natural.jsonl factcg-official      # the given ones
set -euo pipefail
cd "$(dirname "$0")/.."
input=$1; shift
configs=("$@")
if [ ${#configs[@]} -eq 0 ]; then
  configs=(lex-rougeL-p factcc-chunked factcc-official summac-conv-vitc summac-zs-vitc-fullread infuse alignscore-base
           alignscore-large minicheck-rbta minicheck-dbta minicheck-ft5 minicheck-bespoke7b factcg-official hhem-2.1-open
           hhem-1.0-open judge-qwen3.5-0.8b-aggrefact judge-qwen3.5-2b-aggrefact judge-qwen3.5-4b-aggrefact
           judge-qwen3.5-9b-aggrefact)
fi
for config in "${configs[@]}"; do
  python -m genrecheck.verifiers.run --config "$config" --input "$input" --out results/runs --resume
done
