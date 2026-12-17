#!/bin/bash
# ECSP LLM calibration, queued after the verifier pilot so GPU timings do not overlap.
# 1) prefix-cache equivalence check (Llama-3.1-8B, 20 Choi examples, cache on vs off)
# 2) Choi et al. 2021 test, 200 majority-DONE examples, 4 local LLMs -> paper metrics (Table 1 / A5 anchors)
# 3) our B targets, 40 parent summaries, same LLMs -> behaviour on summary sentences (context = S only)
cd ~/projects/summary-verification-benchmark
until grep -q "PILOT DONE" logs/pilot_20261014.log; do sleep 60; done
OUT=results/ecsp_20261014
run() { echo "=== $(date -u +%FT%TZ) $*"; PYTHONPATH=src envs/main/bin/python scripts/run_ecsp.py "$@" 2>&1 | grep -vE "Warning|warn|Loading weights" | tail -8; }
run --data choi-test --llm meta-llama/Llama-3.1-8B-Instruct --limit 20 --out $OUT/cachecheck/cache_on
run --data choi-test --llm meta-llama/Llama-3.1-8B-Instruct --limit 20 --no-prefix-cache --out $OUT/cachecheck/cache_off
for m in meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3-8B Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
  n=$(basename $m | tr A-Z a-z)
  run --data choi-test --llm $m --limit 200 --out $OUT/choi/$n
  run --data tracks-B --llm $m --limit 40 --out $OUT/tracksB/$n
done
envs/main/bin/python scripts/eval_ecsp_choi.py $OUT/choi/*/ 2>&1 | grep -v Warning | tail -8
echo "=== $(date -u +%FT%TZ) ECSP CALIB DONE"
