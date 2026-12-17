#!/usr/bin/env bash
# Second stage of the ladder pilot (after run_verifiers.sh was stopped at the generative verifiers):
# HHEM retries its L5 CUDA-OOM items with a higher memory cap; the two reasoning verifiers run a subset of levels
# because batched thinking-mode generation takes ~40 min per level (see the pilot report).
set -u
cd "$(dirname "$0")/../.."
OUT=results/ladder_20261103
run() { echo "=== $(date -Is) $*"; PYTHONPATH=src envs/main/bin/python -m svb.run --input data/ladder_20261103/ladder.jsonl --out "$OUT" --resume "$@" || echo "!!! $* exited with $?"; }
run --config hhem-2.1-open --gpu-mem-fraction 0.85
run --config halluguard-4b --levels L0,L2,L4,L5,ORIG
echo "=== $(date -Is) faithlens-8b on 30 parents (ladder_fl)"; PYTHONPATH=src envs/main/bin/python -m svb.run --input data/ladder_20261103/ladder_fl.jsonl --out "$OUT" --resume --config faithlens-8b --levels L0,L3,L5 || echo "!!! faithlens exited with $?"
echo "=== $(date -Is) all done"
