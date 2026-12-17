#!/bin/bash
# Compute-budget sweeps (2026-10-26) on the E2 subset (300 parent summaries per dataset), tracks A and S.
#   L: depth budget on the native E1 recipes, frac in {1.0, .875, .75, .625, .5}  -> results/sweeps_20261026/L
#   T: unified evidence windows of T cl100k tokens, all windows read             -> results/sweeps_20261026/T
#      (F = top-F windows by BM25 is derived offline from the per-window scores)
# A quick smoke pass on 10 items per config runs first (results/sweeps_20261026/smoke). Rerunnable (--resume).
# Haiku runs last and reads its key from ~/.config/svb/anthropic.env (export ANTHROPIC_API_KEY=...).
# Started by scripts/autoresume_e1.sh after E1 has finished, or by hand:
#   setsid nohup bash scripts/run_sweeps_20261026.sh >> logs/sweeps_20261026.log 2>&1 &
cd ~/projects/summary-verification-benchmark
OUT=results/sweeps_20261026
DS=AggreFact,RAGTruth-Summary,UniSumEval,TofuEval,DiverseSumm-LongFormFact
run() {  # out-subdir config track extra-args...
  local sub=$1 cfg=$2 t=$3; shift 3
  echo "=== $(date -u +%FT%TZ) [$sub] $cfg $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config "$cfg" --track $t --datasets $DS --out $OUT/$sub --resume "$@" \
    2>&1 | grep -vE "Warning|warnings.warn|Loading weights|tensor_new|histograms|^\s*$" | tail -3
}
LOCAL="summac-conv-vitc alignscore-large factcg-official minicheck-ft5 hhem-2.1-open judge-qwen3.5-9b-whole"
T_CFGS=$(PYTHONPATH=src envs/main/bin/python -c "from svb.configs import CONFIGS; print(' '.join(k for k in CONFIGS if k.startswith('T') and ':' in k and 'haiku' not in k))")
T_API=$(PYTHONPATH=src envs/main/bin/python -c "from svb.configs import CONFIGS; print(' '.join(k for k in CONFIGS if k.startswith('T') and ':' in k and 'haiku' in k))")

# 0) smoke: every new config on 10 items, so a systematic failure shows up before the long runs
for b in $LOCAL; do run smoke "L50:$b" S --smoke --limit 10; done
for cfg in $T_CFGS; do run smoke "$cfg" S --smoke --limit 10; done

# 1) L sweep (native recipes)
for b in $LOCAL; do
  for pct in 100 88 75 62 50; do for t in A S; do run L "L$pct:$b" $t --parents 300 --gpu-mem-fraction 0.85; done; done
done
# 2) T sweep (unified windows), cheaper backbones first
for cfg in $T_CFGS; do for t in A S; do run T "$cfg" $t --parents 300 --gpu-mem-fraction 0.85; done; done
# 3) Haiku last (API, fast): the key is read from ~/.config/svb/anthropic.env at this point if not in the environment
[ -z "$ANTHROPIC_API_KEY" ] && [ -f "$HOME/.config/svb/anthropic.env" ] && . "$HOME/.config/svb/anthropic.env"
if [ -n "$ANTHROPIC_API_KEY" ]; then
  export ANTHROPIC_API_KEY
  for cfg in $T_API; do for t in A S; do run T "$cfg" $t --parents 300; done; done
else
  echo "=== $(date -u +%FT%TZ) ANTHROPIC_API_KEY not available: Haiku T configs skipped (rerun this script once the key file exists)"
fi
echo "=== $(date -u +%FT%TZ) SWEEPS DONE"
touch $OUT/.SWEEPS_DONE
