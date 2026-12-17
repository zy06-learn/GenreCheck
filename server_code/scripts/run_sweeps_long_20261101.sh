#!/bin/bash
# T/F sweep on the two long-document datasets (2026-11-01): AggreFact + DiverseSumm, 100 parents each, same
# parent_sample(100) rule and T configs as the local T sweep on RAGTruth/UniSumEval/TofuEval (run_sweeps_small_20261031.sh).
# Haiku T was already run on all five datasets (300 parents), so only the local backbones are run here.
# Output goes to its own tree results/sweeps_20261026/T_long so the finished T runs stay untouched; analysis merges both.
cd ~/projects/summary-verification-benchmark
OUT=results/sweeps_20261026
DS=AggreFact,DiverseSumm-LongFormFact
run() {  # config track
  local cfg=$1 t=$2
  [ -f "$OUT/T_long/$cfg/$t/meta.json" ] && return 0
  echo "=== $(date -u +%FT%TZ) [T_long] $cfg $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config "$cfg" --track $t --datasets $DS --parents 100 \
    --out $OUT/T_long --resume --gpu-mem-fraction 0.85 2>&1 | grep -vE "Warning|warnings.warn|Loading weights|tensor_new|histograms|^\s*$" | tail -3
}
T_CFGS=$(PYTHONPATH=src envs/main/bin/python -c "from svb.configs import CONFIGS; print(' '.join(k for k in CONFIGS if k.startswith('T') and ':' in k and 'haiku' not in k))")
# cheaper first: encoders, then the Qwen judge
for cfg in $(echo $T_CFGS | tr ' ' '\n' | grep -v qwen) $(echo $T_CFGS | tr ' ' '\n' | grep qwen); do
  for t in A S; do run "$cfg" $t; done
done
echo "=== $(date -u +%FT%TZ) T_LONG DONE"
touch $OUT/.T_LONG_DONE
