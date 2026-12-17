#!/bin/bash
# Haiku T configs of the compute-budget sweeps, run ahead of the GPU queue (API only, does not touch the GPU).
# Waits until ~/.config/svb/anthropic.env exists (ANTHROPIC_API_KEY=...), then runs; --resume, so the later
# pass in run_sweeps_20261026.sh skips what is done here.
cd ~/projects/summary-verification-benchmark
until [ -f "$HOME/.config/svb/anthropic.env" ]; do sleep 30; done
set -a; . "$HOME/.config/svb/anthropic.env"; set +a
DS=AggreFact,RAGTruth-Summary,UniSumEval,TofuEval,DiverseSumm-LongFormFact
for t_size in 448 1024 1536 256 128; do for t in A S; do
  echo "=== $(date -u +%FT%TZ) [T] T$t_size:judge-claude-haiku-5.5-whole $t"
  PYTHONPATH=src envs/main/bin/python -m svb.run --config "T$t_size:judge-claude-haiku-5.5-whole" --track $t --datasets $DS \
    --parents 300 --out results/sweeps_20261026/T --resume 2>&1 | grep -vE "Warning|^\s*$" | tail -2
done; done
echo "=== $(date -u +%FT%TZ) HAIKU SWEEPS DONE"
