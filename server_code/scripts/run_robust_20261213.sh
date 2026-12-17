#!/usr/bin/env bash
# Robustness queue (2026-12-13; user: "do every experiment a top-venue benchmark needs now"). No API, no paid calls.
# Phase 1 (CPU, before any timing run so nothing competes with the GPU timings):
#   a) RQ1 / RQ3 / RQ4 analyses repeated without ExpertQA (same scripts, a filtered copy of the RQ1 table;
#      latency cells unchanged, since latency is measured per genre x length batch)
#   b) multiple-comparison check of the RQ1 genre tests
# Phase 2 (GPU, one job at a time, nothing else running):
#   c) latency repeatability: the nine local verifiers of the main results, twice, on a stratified sample
#      (<= 50 targets per genre x length cell), each cell one timed batch as in the main runs
#   d) prompt sensitivity: Qwen3.5-9B with the direct prompt (log P(yes) - log P(no)) on the same sample
# Usage (project root): bash scripts/run_robust_20261213.sh   (run inside tmux; resumable: finished steps skipped)
set -u
cd "$(dirname "$0")/.."
PY=envs/main/bin/python
R=results/robust_20261213
mkdir -p "$R"
echo $$ > "$R/queue.pid"
[ -f "$R/git_state.txt" ] || { git rev-parse HEAD 2>&1; git status --short 2>&1 | head -50; } > "$R/git_state.txt"
[ -f "$R/harness_sha256.txt" ] || find src/svb -type f -name "*.py" -print0 | sort -z | xargs -0 sha256sum > "$R/harness_sha256.txt"
log() { echo "$(date -Is) $*" | tee -a "$R/queue.log"; }

# ---------------------------------------------------------------- phase 1
T=results/rq1_natural_noexpertqa_20261213
if [ ! -f "$T/targets.csv" ]; then
  mkdir -p "$T"
  $PY - <<'EOF'
import pandas as pd, shutil
S, T = "results/rq1_natural_20261203", "results/rq1_natural_noexpertqa_20261213"
d = pd.read_csv(f"{S}/targets.csv")
d[d.dataset != "expertqa"].to_csv(f"{T}/targets.csv", index=False)
for f in ["batches.csv", "verifiers.json"]:
    shutil.copy(f"{S}/{f}", f"{T}/{f}")
print("noexpertqa targets", (d.dataset != "expertqa").sum(), "of", len(d))
EOF
fi
NE=results/noexpertqa_20261213
mkdir -p "$NE"
run_cpu() {  # name script out
  if [ -f "$NE/$1.done" ]; then log "skip $1"; return; fi
  log "start $1"
  nice -n 10 env PYTHONUNBUFFERED=1 $PY -u "$2" "$T" "$3" > "$NE/$1.log" 2>&1 && date -Is > "$NE/$1.done" \
    && log "end $1 ok" || log "end $1 FAILED (see $NE/$1.log)"
}
run_cpu rq1 scripts/analyze_rq1_v17_20261211.py "$NE/rq1" &
run_cpu rq3 scripts/analyze_rq3_20261213b.py "$NE/rq3" &
run_cpu rq4 scripts/analyze_rq4_20261213.py "$NE/rq4" &
if [ ! -f results/mult_20261213.done ]; then
  log "start mult"
  nice -n 10 env PYTHONUNBUFFERED=1 $PY -u scripts/analyze_mult_20261213.py results/rq1_natural_20261203 results/mult_20261213 \
    > results/mult_20261213.log 2>&1 && date -Is > results/mult_20261213.done && log "end mult ok" || log "end mult FAILED" &
fi
wait
log "phase 1 finished"

# ---------------------------------------------------------------- phase 2
S=data/benchmark_v2/robust_sample_20261213.jsonl
[ -f "$S" ] || python3 scripts/robust_sample_20261213.py "$S" 50 | tee -a "$R/queue.log"
[ -f "$R/device.txt" ] || nvidia-smi -q > "$R/device.txt"
LOCAL9="summac-conv-vitc infuse alignscore-large minicheck-bespoke7b factcg-official factcc-chunked hhem-2.1-open judge-qwen3.5-9b-aggrefact lex-rougeL-p"
run_gpu() {  # outdir config
  mkdir -p "$1"
  if [ -f "$1/$2.done" ]; then log "skip $1 $2"; return; fi
  log "start $1 $2"
  PYTHONPATH=src PYTHONUNBUFFERED=1 $PY -u -m svb.run --config "$2" --input "$S" --out "$1" --resume >> "$1/$2.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then date -Is > "$1/$2.done"; log "end $1 $2 ok"; else log "end $1 $2 FAILED rc=$rc"; fi
}
for cfg in $LOCAL9; do run_gpu "$R/rep1" "$cfg"; done
run_gpu "$R/prompt" llm-qwen3.5-9b-direct
for cfg in $LOCAL9; do run_gpu "$R/rep2" "$cfg"; done
log "queue finished"
date -Is > "$R/queue.done"
