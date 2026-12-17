#!/usr/bin/env bash
# Round-1 verifiers on the 2026-11-16 core set (43,161 targets), one GPU job at a time (clean timing).
# Same queue as run_natural_round1.sh (2026-11-14); new input and output, nothing reused from the old run.
# Usage (project root): bash scripts/run_natural_round1_v2.sh smoke|full
set -u
cd "$(dirname "$0")/.."
MODE=${1:?smoke|full}
DATA=data/benchmark_v2
MAIN=$DATA/natural_20261116.jsonl; SUB=$DATA/natural_20261116_infuse_subset.jsonl
if [ "$MODE" = smoke ]; then OUT=results/natural_round1_20261116_smoke; EXTRA=--smoke
else OUT=results/natural_round1_20261116; EXTRA=; fi
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"
[ -f "$OUT/device.txt" ] || nvidia-smi -q > "$OUT/device.txt"
[ -f "$OUT/harness_sha256.txt" ] || find src/svb -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$OUT/harness_sha256.txt"
CONFIGS="factcg-official minicheck-ft5 hhem-2.1-open alignscore-large summac-zs-vitc-fullread infuse"
for cfg in $CONFIGS; do
  input=$MAIN; [ "$cfg" = infuse ] && input=$SUB
  if [ -f "$OUT/$cfg.done" ]; then echo "$(date -Is) skip $cfg (done)"; continue; fi
  echo "$(date -Is) start $cfg input=$input"
  PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$input" \
      --out "$OUT" --resume $EXTRA > "$OUT/$cfg.log" 2>&1
  rc=$?
  echo "$(date -Is) end $cfg rc=$rc"
  if [ $rc -eq 0 ]; then date -Is > "$OUT/$cfg.done"; else echo "$cfg failed, see $OUT/$cfg.log"; fi
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
