#!/bin/bash
# ECSP calibration, queued after the verifier pilot so GPU timings do not overlap.
cd ~/projects/summary-verification-benchmark
until grep -q 'PILOT DONE' logs/pilot_20261014.log; do sleep 60; done
OUT=results/ecsp_20261014
run() { echo "=== $(date -u +%FT%TZ) $*"; PYTHONPATH=src envs/main/bin/python scripts/run_ecsp.py "$@" 2>&1 | grep -vE 'Warning|warn|Loading weights' | tail -8; }
# 1) prefix-cache equivalence and 2) FP8 effect, both on Llama-3.1-8B, 20 Choi examples
run --data choi-test --llm meta-llama/Llama-3.1-8B-Instruct --limit 20 --out $OUT/check/bf16_cache_on
run --data choi-test --llm meta-llama/Llama-3.1-8B-Instruct --limit 20 --no-prefix-cache --out $OUT/check/bf16_cache_off
run --data choi-test --llm meta-llama/Llama-3.1-8B-Instruct --limit 20 --quant fp8 --out $OUT/check/fp8_cache_on
# 3) reference points: the paper's 8B setting and the strongest local model without extra access
for m in meta-llama/Llama-3.1-8B-Instruct Qwen/Qwen3.5-27B; do
  n=$(basename $m | tr A-Z a-z)
  run --data choi-test --llm $m --limit 200 --out $OUT/choi/$n
  run --data tracks-B --llm $m --limit 40 --out $OUT/tracksB/$n
done
envs/main/bin/python scripts/eval_ecsp_choi.py $OUT/choi/*/ $OUT/check/*/ 2>&1 | grep -v Warning | tail -8
# 4) the chosen model once downloaded: Llama-3.3-70B-Instruct (official ECSP default), FP8
until grep -q 'LLAMA33 DOWNLOAD DONE' logs/fetch_llama33_20261014.log 2>/dev/null; do sleep 300; done
run --data choi-test --llm meta-llama/Llama-3.3-70B-Instruct --quant fp8 --batch-size 8 --limit 200 --out $OUT/choi/llama-3.3-70b-instruct-fp8
run --data tracks-B --llm meta-llama/Llama-3.3-70B-Instruct --quant fp8 --batch-size 8 --limit 40 --out $OUT/tracksB/llama-3.3-70b-instruct-fp8
envs/main/bin/python scripts/eval_ecsp_choi.py $OUT/choi/*/ $OUT/check/*/ 2>&1 | grep -v Warning | tail -8
echo "=== $(date -u +%FT%TZ) ECSP CALIB DONE"
