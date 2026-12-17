#!/usr/bin/env bash
# Round-1 verifiers on the natural split, one GPU job at a time (clean timing).
# Usage (project root): bash scripts/run_natural_round1.sh smoke|full
set -u
cd "$(dirname "$0")/.."
MODE=${1:?smoke|full}
DATA=data/benchmark_v1
if [ "$MODE" = smoke ]; then
  OUT=results/natural_round1_20261114_smoke
  MAIN=$DATA/natural_20261114_smoke.jsonl; SUB=$MAIN
else
  OUT=results/natural_round1_20261114
  MAIN=$DATA/natural_20261114.jsonl; SUB=$DATA/natural_20261114_infuse_subset.jsonl
fi
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"
CONFIGS="factcg-official minicheck-ft5 hhem-2.1-open alignscore-large summac-zs-vitc-fullread infuse"
for cfg in $CONFIGS; do
  input=$MAIN; [ "$cfg" = infuse ] && input=$SUB
  if [ -f "$OUT/$cfg.done" ]; then echo "$(date -Is) skip $cfg (done)"; continue; fi
  echo "$(date -Is) start $cfg input=$input"
  PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$input" \
      --out "$OUT" --resume > "$OUT/$cfg.log" 2>&1
  rc=$?
  echo "$(date -Is) end $cfg rc=$rc"
  if [ $rc -eq 0 ]; then date -Is > "$OUT/$cfg.done"; else echo "$cfg failed, see $OUT/$cfg.log"; fi
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
