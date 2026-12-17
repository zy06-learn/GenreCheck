#!/bin/bash
# Compute-budget sweeps (2026-10-31). L: 300 parents x 5 datasets (aligned with finished L runs); local T: 3 datasets x 100 parents.
# Replaces scripts/run_sweeps_20261026.sh (300 parents x 5 datasets; Qwen alone needed ~10 more days, and
# DiverseSumm was 65% of all tokens). parent_sample(100) is a prefix of parent_sample(300), so runs already
# finished on the larger subset cover this one: a run with meta.json is skipped, an unfinished run resumes
# and keeps the rows it already has (analysis must filter by parent_sample(100)).
# Output: results/sweeps_20261026/{L,T,smoke} (same tree as before).
cd ~/projects/summary-verification-benchmark
OUT=results/sweeps_20261026
DS5=AggreFact,RAGTruth-Summary,UniSumEval,TofuEval,DiverseSumm-LongFormFact   # L sweep: same 300 parents x 5 datasets
DS3=RAGTruth-Summary,UniSumEval,TofuEval                                         # T sweep (local): 100 parents x 3
run() {  # out-subdir config track extra-args...
  local sub=$1 cfg=$2 t=$3; shift 3
  local DS=$DS3 N=100
  [ "$sub" = "L" ] && DS=$DS5 && N=300   # aligned with the L runs already finished for the other five verifiers
  [ -f "$OUT/$sub/$cfg/$t/meta.json" ] && return 0
  echo "=== $(date -u +%FT%TZ) [$sub] $cfg $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config "$cfg" --track $t --datasets $DS --parents $N \
    --out $OUT/$sub --resume "$@" 2>&1 | grep -vE "Warning|warnings.warn|Loading weights|tensor_new|histograms|^\s*$" | tail -3
}
LOCAL="summac-conv-vitc alignscore-large factcg-official minicheck-ft5 hhem-2.1-open judge-qwen3.5-9b-whole"
T_CFGS=$(PYTHONPATH=src envs/main/bin/python -c "from svb.configs import CONFIGS; print(' '.join(k for k in CONFIGS if k.startswith('T') and ':' in k and 'haiku' not in k))")
# smoke for the three AlignScore T configs whose first smoke hit a (since fixed) wrapper bug
for cfg in T128:alignscore-large-nli T256:alignscore-large-nli T448:alignscore-large-nli; do run smoke "$cfg" S --smoke --limit 10; done
# L sweep: only runs that are not finished yet (the five cheaper verifiers are done). Qwen: single-forward log-odds
# judge (the JSON-generating judge collapses once layers are cut; see configs.py).
L_BASES="summac-conv-vitc alignscore-large factcg-official minicheck-ft5 hhem-2.1-open llm-qwen3.5-9b-direct"
for b in $L_BASES; do for pct in 100 88 75 62 50; do for t in A S; do run L "L$pct:$b" $t --gpu-mem-fraction 0.85; done; done; done
# T sweep, local backbones, cheaper first
for cfg in $T_CFGS; do for t in A S; do run T "$cfg" $t --gpu-mem-fraction 0.85; done; done
echo "=== $(date -u +%FT%TZ) SWEEPS DONE"
touch $OUT/.SWEEPS_DONE
