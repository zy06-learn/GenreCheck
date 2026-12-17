#!/bin/bash
# E1 main experiment (2026-10-21): 6 verifiers x {A: whole summary, S: one sentence per item} on 5 datasets.
# Output: results/e1_20261021/<config>/<A|S>/. Every step uses --resume, so rerunning this script continues
# where it stopped and retries failed items. GPU methods run one at a time (timings must not interfere);
# the API judge runs in parallel because it does not use the GPU.
#   ANTHROPIC_API_KEY=... setsid nohup bash scripts/run_e1_20261021.sh > logs/e1_20261021.log 2>&1 &
cd ~/projects/summary-verification-benchmark
OUT=results/e1_20261021
DS=AggreFact,RAGTruth-Summary,UniSumEval,TofuEval,DiverseSumm-LongFormFact
run() {  # config track extra-args...
  local cfg=$1 t=$2; shift 2
  echo "=== $(date -u +%FT%TZ) $cfg $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config $cfg --track $t --datasets $DS --out $OUT --resume "$@" 2>&1 \
    | grep -vE "Warning|warnings.warn|Loading weights|tensor_new|histograms|^\s*$" | tail -3
}
if [ -n "$ANTHROPIC_API_KEY" ]; then
  (for t in A S; do run judge-claude-haiku-5.5-whole $t; done; echo "=== $(date -u +%FT%TZ) E1 API DONE") &
else
  echo "ANTHROPIC_API_KEY not set: skipping judge-claude-haiku-5.5-whole"
fi
for cfg in summac-conv-vitc alignscore-large factcg-official minicheck-ft5; do
  for t in A S; do run $cfg $t; done
done
for t in A S; do run hhem-2.1-open $t --gpu-mem-fraction 0.85; done
for t in A S; do run judge-qwen3.5-9b-whole $t; done
wait
echo "=== $(date -u +%FT%TZ) E1 GPU DONE"
touch $OUT/.E1_DONE  # stops scripts/autoresume_e1.sh (crontab @reboot) from relaunching
