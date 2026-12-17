#!/bin/bash
# Full A/B track run of the non-generative paper methods, one run at a time (timings must not overlap).
# --resume makes the script safe to restart: finished chunks are kept, the rest is scored.
cd ~/projects/summary-verification-benchmark
OUT=results/tracks_20261014
run() {  # env config extra-args...
  local env=$1 cfg=$2; shift 2
  for t in A B; do
    echo "=== $(date -u +%FT%TZ) $cfg $t"
    PYTHONPATH=src envs/$env/bin/python -m svb.run --config $cfg --track $t --chunk 500 --resume --out $OUT "$@" 2>&1 \
      | grep -vE "Warning|warnings.warn|Loading weights|^\s*$" | tail -2
  done
}
run main wecheck
run main summac-conv-vitc
run main alignscore-large
run main minicheck-ft5
run main factcg-official
run main infuse
run fenice fenice-coref-off
run main mqag-race-n10
echo "=== $(date -u +%FT%TZ) ENCODER QUEUE DONE"
