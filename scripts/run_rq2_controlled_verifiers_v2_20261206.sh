#!/usr/bin/env bash
# Verifiers on the FINAL RQ2 sets (user decision 2026-12-06): the first queue was stopped; only items of the final sets
# are run (E2: quote-lenient all-data set, kept bases only; E1: the build at the lenient E2 counts), and an item a
# configuration already scored with identical input (RQ1 natural runs, first RQ2 runs) is not run again
# (rq2_verifier_need_20261206.py writes per-configuration inputs plus the reuse map). Same 16 configurations, one GPU
# job at a time; E2 first, then E1 once its build has printed "PIPELINE E1V3 DONE". Nothing is overwritten.
# Usage (project root): bash scripts/run_rq2_controlled_verifiers_v2_20261206.sh
set -u
cd "$(dirname "$0")/.."
ROOT=results/rq2_controlled_20261204
OUT=results/rq2_controlled_runs_20261206
NEED=results/rq2_verifier_need_20261206
E2=data/benchmark_v2/rq2_e2_v5l_20261206.jsonl
E1=data/benchmark_v2/rq2_e1_v3l_20261206.jsonl
E1_LOG=logs/rq2_e1v3_lenient_20261206.log
CONFIGS="lex-rougeL-p factcc-official factcc-chunked hhem-1.0-open alignscore-base alignscore-large minicheck-rbta
minicheck-dbta factcg-official minicheck-ft5 hhem-2.1-open summac-conv-vitc minicheck-bespoke7b
judge-qwen3.5-9b-aggrefact summac-zs-vitc-fullread infuse"
PY=envs/main/bin/python

run_set () {  # $1 = final set file
  local set_name; set_name=$(basename "$1" .jsonl)
  if [ ! -f "$NEED/$set_name/summary.json" ]; then
    $PY scripts/rq2_verifier_need_20261206.py "$1" "$NEED/$set_name" || { echo "$(date -Is) need step failed"; exit 1; }
  fi
  sha256sum "$1" >> "$OUT/inputs_sha256.txt"
  for cfg in $CONFIGS; do
    local inp="$NEED/$set_name/$cfg/$set_name.jsonl"
    if [ -f "$OUT/$cfg.$set_name.done" ]; then echo "$(date -Is) skip $cfg $set_name (done)"; continue; fi
    if [ ! -s "$inp" ]; then echo "$(date -Is) skip $cfg $set_name (all items reused)"; echo "all reused $(date -Is)" > "$OUT/$cfg.$set_name.done"; continue; fi
    echo "$(date -Is) start $cfg $set_name ($(wc -l < "$inp") items)"
    PYTHONPATH=src PYTHONUNBUFFERED=1 $PY -u -m svb.run --config "$cfg" --input "$inp" \
        --out "$OUT" --resume >> "$OUT/$cfg.$set_name.log" 2>&1
    rc=$?
    echo "$(date -Is) end $cfg $set_name rc=$rc"
    [ $rc -eq 0 ] && date -Is > "$OUT/$cfg.$set_name.done"
  done
}

echo $$ > "$OUT/queue_v2.pid"
# E2 final set: kept bases (a moved condition exists), all their conditions
if [ ! -f "$E2" ]; then
  $PY - "$ROOT/v5_e2all_lenient/e2d_items.jsonl" "$E2" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
kept = {y["e2"]["base_id"] for y in rows if y["e2"]["condition"] == "d_orig"}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for y in rows:
        if y["e2"]["base_id"] in kept:
            f.write(json.dumps(y, ensure_ascii=False) + "\n")
EOF
fi
run_set "$E2"

echo "$(date -Is) waiting for the E1 build"
until grep -q "PIPELINE E1V3 DONE" "$E1_LOG" 2>/dev/null; do
  if ! tmux has-session -t rq2_e1v3 2>/dev/null && ! grep -q "PIPELINE E1V3 DONE" "$E1_LOG"; then
    echo "$(date -Is) E1 build stopped without finishing; E1 verifiers NOT started"; exit 1
  fi
  sleep 120
done
[ -f "$E1" ] || cp "$ROOT/e1v3_lenient_20261206/final/e1_items.jsonl" "$E1"
run_set "$E1"
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue_v2.done"
