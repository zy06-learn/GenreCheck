#!/usr/bin/env bash
# Verifiers on the RQ2 controlled items (user decision 2026-12-06): every local verifier configuration, with ONE Qwen
# judge - Qwen3.5-9B, the size with the highest BAcc on the natural distribution (RQ1 selection) - instead of the
# whole size ladder. Starts by itself when the v4 build pipeline has finished (waits for "PIPELINE V4 DONE"), then
# runs E2 (smaller) and E1, one GPU job at a time, fastest configurations first. The Claude API reference is not in
# this queue (needs its own spend approval). Nothing existing is overwritten; --resume continues interrupted runs.
# Usage (project root): bash scripts/run_rq2_controlled_verifiers_20261206.sh
set -u
cd "$(dirname "$0")/.."
BUILD_LOG=logs/rq2_controlled_build_v4_20261206.log
ROOT=results/rq2_controlled_20261204
OUT=results/rq2_controlled_runs_20261206
E1=data/benchmark_v2/rq2_e1_20261206.jsonl
E2=data/benchmark_v2/rq2_e2_20261206.jsonl
CONFIGS="lex-rougeL-p factcc-official factcc-chunked hhem-1.0-open alignscore-base alignscore-large minicheck-rbta
minicheck-dbta factcg-official minicheck-ft5 hhem-2.1-open summac-conv-vitc minicheck-bespoke7b
judge-qwen3.5-9b-aggrefact summac-zs-vitc-fullread infuse"

echo "$(date -Is) waiting for the build pipeline"
until grep -q "PIPELINE V4 DONE" "$BUILD_LOG" 2>/dev/null; do
  if ! tmux has-session -t rq2_build_v4 2>/dev/null && ! grep -q "PIPELINE V4 DONE" "$BUILD_LOG"; then
    echo "$(date -Is) build pipeline stopped without finishing; verifiers NOT started"; exit 1
  fi
  sleep 120
done
echo "$(date -Is) build finished"
mkdir -p "$OUT"
[ -f "$E2" ] || cp "$ROOT/v4_e2/e2d_items.jsonl" "$E2"
[ -f "$E1" ] || cp "$ROOT/v4_e1/e1_items.jsonl" "$E1"
sha256sum "$E1" "$E2" > "$OUT/inputs_sha256.txt"
[ -f "$OUT/harness_sha256.txt" ] || find src/svb -type f -name "*.py" -print0 | sort -z | xargs -0 sha256sum > "$OUT/harness_sha256.txt"
[ -f "$OUT/device.txt" ] || nvidia-smi -q > "$OUT/device.txt"
echo $$ > "$OUT/queue.pid"
for INPUT in "$E2" "$E1"; do
  set_name=$(basename "$INPUT" .jsonl)
  for cfg in $CONFIGS; do
    if [ -f "$OUT/$cfg.$set_name.done" ]; then echo "$(date -Is) skip $cfg $set_name (done)"; continue; fi
    echo "$(date -Is) start $cfg $set_name"
    PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$INPUT" \
        --out "$OUT" --resume >> "$OUT/$cfg.$set_name.log" 2>&1
    rc=$?
    echo "$(date -Is) end $cfg $set_name rc=$rc"
    [ $rc -eq 0 ] && date -Is > "$OUT/$cfg.$set_name.done"
  done
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
