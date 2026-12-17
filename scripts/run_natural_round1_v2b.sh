#!/usr/bin/env bash
# Follow-on to run_natural_round1_v2.sh (2026-11-17, user decision): SummaC-ZS and InFusE run on the full core set
# (43,161 targets), not on a subset. Takes over after the AlignScore process that the first queue started:
# waits for it to exit, marks it done if its output covers every item (otherwise resumes it), then runs the rest.
# Usage (project root): bash scripts/run_natural_round1_v2b.sh ALIGNSCORE_PID
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${1:?pid of the running alignscore-large process}
MAIN=data/benchmark_v2/natural_20261116.jsonl
OUT=results/natural_round1_20261116
echo $$ > "$OUT/queue_v2b.pid"
echo "$(date -Is) waiting for alignscore-large (pid $WAIT_PID)"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
complete() {  # every item of the input has a written row
  envs/main/bin/python - "$OUT/$1/natural_20261116/meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
sys.exit(0 if m["n_items"] and m["n_written"] == m["n_items"] else 1)
PY
}
for cfg in alignscore-large summac-zs-vitc-fullread infuse; do
  if [ -f "$OUT/$cfg.done" ]; then echo "$(date -Is) skip $cfg (done)"; continue; fi
  if [ -f "$OUT/$cfg/natural_20261116/meta.json" ] && complete "$cfg"; then
    echo "$(date -Is) $cfg already complete"; date -Is > "$OUT/$cfg.done"; continue
  fi
  echo "$(date -Is) start $cfg input=$MAIN"
  PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$MAIN" \
      --out "$OUT" --resume >> "$OUT/$cfg.log" 2>&1
  rc=$?
  echo "$(date -Is) end $cfg rc=$rc"
  if [ $rc -eq 0 ]; then date -Is > "$OUT/$cfg.done"; else echo "$cfg failed, see $OUT/$cfg.log"; fi
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
