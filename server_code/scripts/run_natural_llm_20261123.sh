#!/usr/bin/env bash
# LLM verifiers on the 2026-11-16 core set (43,161 targets), rerun with the uniform input (2026-11-23, user decision):
# every verifier sees only the joined sources and the target, and the Qwen judges use the same LLM-AggreFact prompt as
# the Claude reference (ClaimsJudgeLocal, claims=whole, score=logodds). Replaces the stopped Qwen direct-prompt runs of
# run_natural_round2.sh, whose outputs are kept unchanged. Bespoke-MiniCheck-7B (never started there) runs here too. One GPU job at a time.
# Usage (project root): bash scripts/run_natural_llm_20261123.sh smoke|full
set -u
cd "$(dirname "$0")/.."
MODE=${1:?smoke|full}
INPUT=data/benchmark_v2/natural_20261116.jsonl
if [ "$MODE" = smoke ]; then OUT=results/natural_llm_20261123_smoke; EXTRA=--smoke
else OUT=results/natural_llm_20261123; EXTRA=; fi
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"
[ -f "$OUT/device.txt" ] || nvidia-smi -q > "$OUT/device.txt"
[ -f "$OUT/harness_sha256.txt" ] || find src/svb -type f -name "*.py" -print0 | sort -z | xargs -0 sha256sum > "$OUT/harness_sha256.txt"
# 2026-12-01 (user decision): both 27B judges (judge-qwen3.5-27b-aggrefact, judge-qwen3.8-27b-aggrefact) dropped; never started.
CONFIGS="judge-qwen3.5-0.8b-aggrefact judge-qwen3.5-2b-aggrefact judge-qwen3.5-4b-aggrefact judge-qwen3.5-9b-aggrefact minicheck-bespoke7b"
for cfg in $CONFIGS; do
  if [ -f "$OUT/$cfg.done" ]; then echo "$(date -Is) skip $cfg (done)"; continue; fi
  echo "$(date -Is) start $cfg input=$INPUT"
  PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$INPUT" \
      --out "$OUT" --resume $EXTRA >> "$OUT/$cfg.log" 2>&1
  rc=$?
  echo "$(date -Is) end $cfg rc=$rc"
  if [ $rc -eq 0 ]; then date -Is > "$OUT/$cfg.done"; else echo "$cfg failed, see $OUT/$cfg.log"; fi
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
