#!/bin/bash
# Pilot of the 10 selected methods on stratified samples of both tracks (8 items per dataset x source bin),
# one run at a time so timings do not interfere. Output: results/pilot_20261014/<config>/<track>/
cd ~/projects/summary-verification-benchmark
OUT=results/pilot_20261014
run() {  # env config extra-args...
  local env=$1 cfg=$2; shift 2
  for t in A B; do
    echo "=== $(date -u +%FT%TZ) $cfg $t"
    PYTHONPATH=src envs/$env/bin/python -m svb.run --config $cfg --track $t --sample 8 --out $OUT --overwrite "$@" 2>&1 \
      | grep -vE "Warning|warnings.warn|Loading weights|^\s*$" | tail -3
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
run main halluguard-4b --set batch_size=32
run main faithlens-8b --set batch_size=32
echo "=== $(date -u +%FT%TZ) PILOT DONE"
