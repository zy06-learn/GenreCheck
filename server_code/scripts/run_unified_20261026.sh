#!/bin/bash
# Unified evidence-unit x claim-unit grid (2026-10-26) on the E2 subset (300 parent summaries per dataset).
# Claim unit: track A = whole summary, track S = one sentence. Evidence unit: sent / win128 / win384 / doc.
# Every backbone sees identical units (svb/methods/unified.py); per-unit scores are kept, so top-k and other
# aggregations are computed offline. Output: results/unified_20261026/<config>/<A|S>/. Rerunnable (--resume).
# Run after E1 has released the GPU:
#   [ANTHROPIC_API_KEY=...] setsid nohup bash scripts/run_unified_20261026.sh > logs/unified_20261026.log 2>&1 &
cd ~/projects/summary-verification-benchmark
OUT=results/unified_20261026
DS=AggreFact,RAGTruth-Summary,UniSumEval,TofuEval,DiverseSumm-LongFormFact
run() {  # config track extra-args...
  local cfg=$1 t=$2; shift 2
  echo "=== $(date -u +%FT%TZ) $cfg $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config "$cfg" --track $t --datasets $DS --parents 300 \
    --out $OUT --resume "$@" 2>&1 | grep -vE "Warning|warnings.warn|Loading weights|tensor_new|histograms|^\s*$" | tail -3
}
UNITS="win384 win128 doc sent"
if [ -n "$ANTHROPIC_API_KEY" ]; then
  (for u in $UNITS; do for t in A S; do run "u-$u:judge-claude-haiku-5.5-whole" $t; done; done
   echo "=== $(date -u +%FT%TZ) UNIFIED API DONE") &
else
  echo "ANTHROPIC_API_KEY not set: skipping the Haiku judge"
fi
for base in hhem-2.1-open factcg-official minicheck-ft5 alignscore-large-nli summac-zs-vitc-doc; do
  for u in $UNITS; do for t in A S; do run "u-$u:$base" $t --gpu-mem-fraction 0.85; done; done
done
for u in $UNITS; do for t in A S; do run "u-$u:judge-qwen3.5-9b-whole" $t; done; done
wait
echo "=== $(date -u +%FT%TZ) UNIFIED GPU DONE"
