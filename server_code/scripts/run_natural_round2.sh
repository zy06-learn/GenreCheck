#!/usr/bin/env bash
# Round-2 verifiers on the 2026-11-16 core set (43,161 targets, full set, no subset), one GPU job at a time.
# User decision 2026-11-22: stage 1 (classic configs already in the registry) + stage 2 (LLMs, thinking off).
# New-adapter classics (stage 3) and thinking-on LLMs (stage 4) are cancelled. The Sonnet 5.5 API judge runs
# separately (not in this queue). Nothing from round 1 is reused or overwritten.
# Usage (project root): bash scripts/run_natural_round2.sh smoke|full
set -u
cd "$(dirname "$0")/.."
MODE=${1:?smoke|full}
INPUT=data/benchmark_v2/natural_20261116.jsonl
if [ "$MODE" = smoke ]; then OUT=results/natural_round2_20261122_smoke; EXTRA=--smoke
else OUT=results/natural_round2_20261122; EXTRA=; fi
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"
[ -f "$OUT/device.txt" ] || nvidia-smi -q > "$OUT/device.txt"
[ -f "$OUT/harness_sha256.txt" ] || find src/svb -type f -name "*.py" -print0 | sort -z | xargs -0 sha256sum > "$OUT/harness_sha256.txt"
[ -f "$OUT/git_state.txt" ] || { git rev-parse HEAD 2>&1; git status --short 2>&1 | head -50; } > "$OUT/git_state.txt"
STAGE1="summac-conv-vitc alignscore-base minicheck-rbta minicheck-dbta hhem-1.0-open factcc-official factcc-chunked lex-rougeL-p"
STAGE2="llm-qwen3.5-0.8b-direct llm-qwen3.5-2b-direct llm-qwen3.5-4b-direct llm-qwen3.5-9b-direct llm-qwen3.5-27b-direct llm-qwen3.8-27b-direct minicheck-bespoke7b"
DL_LOG=logs/download_qwen3.8-27b_20261122.log
for cfg in $STAGE1 $STAGE2; do
  if [ -f "$OUT/$cfg.done" ]; then echo "$(date -Is) skip $cfg (done)"; continue; fi
  if [ "$cfg" = llm-qwen3.8-27b-direct ]; then
    while ! grep -q "^DONE" "$DL_LOG" 2>/dev/null; do
      tmux has-session -t dl_qwen38 2>/dev/null || { echo "$(date -Is) Qwen3.8 download not running and not DONE; skip $cfg"; continue 2; }
      echo "$(date -Is) waiting for Qwen3.8-27B download"; sleep 300
    done
  fi
  echo "$(date -Is) start $cfg input=$INPUT"
  PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$cfg" --input "$INPUT" \
      --out "$OUT" --resume $EXTRA >> "$OUT/$cfg.log" 2>&1
  rc=$?
  echo "$(date -Is) end $cfg rc=$rc"
  if [ $rc -eq 0 ]; then date -Is > "$OUT/$cfg.done"; else echo "$cfg failed, see $OUT/$cfg.log"; fi
done
echo "$(date -Is) queue finished"
date -Is > "$OUT/queue.done"
