#!/usr/bin/env bash
# Claude Sonnet 5.5 judge (judge-claude-sonnet-5.5-whole) on the 2026-11-16 core set (43,161 targets, full set).
# User decision 2026-11-22/23: Sonnet replaces Haiku; total spend cap $350 (user, 2026-11-23; raised from $300 after a token-count estimate of ~$280-310). Runs beside the
# round-2 GPU queue (API only, no GPU). The cap is cumulative across resumes: spend already recorded in this
# output dir (aux.usd) is subtracted before each launch. The key is sourced from ~/.config/svb/anthropic.env.
# Usage (project root): bash scripts/run_natural_sonnet_20261123.sh smoke|full
set -u
cd "$(dirname "$0")/.."
MODE=${1:?smoke|full}
CFG=judge-claude-sonnet-5.5-whole
CAP=350
INPUT=data/benchmark_v2/natural_20261116.jsonl
if [ "$MODE" = smoke ]; then OUT=results/natural_sonnet_20261123_smoke; EXTRA=--smoke
else OUT=results/natural_sonnet_20261123; EXTRA=; fi
mkdir -p "$OUT"
echo $$ > "$OUT/queue.pid"
[ -f "$OUT/harness_sha256.txt" ] || find src/svb -type f -name "*.py" -print0 | sort -z | xargs -0 sha256sum > "$OUT/harness_sha256.txt"
[ -f "$OUT/git_state.txt" ] || { git rev-parse HEAD 2>&1; git status --short 2>&1 | head -50; } > "$OUT/git_state.txt"
set -a; . ~/.config/svb/anthropic.env; set +a
SPENT=$(envs/main/bin/python - "$OUT/$CFG/natural_20261116/scores.jsonl" <<PY
import json, sys, os
p = sys.argv[1]
print(round(sum(json.loads(l)["aux"].get("usd", 0) for l in open(p)) if os.path.exists(p) else 0.0, 4))
PY
)
LEFT=$(envs/main/bin/python -c "print(max(0.0, $CAP - $SPENT))")
echo "$(date -Is) start $CFG mode=$MODE cap=$CAP spent_before=$SPENT max_usd_this_segment=$LEFT"
PYTHONPATH=src PYTHONUNBUFFERED=1 envs/main/bin/python -u -m svb.run --config "$CFG" --input "$INPUT" \
    --out "$OUT" --resume --set max_usd=$LEFT $EXTRA >> "$OUT/$CFG.log" 2>&1
rc=$?
echo "$(date -Is) end $CFG rc=$rc"
[ $rc -eq 0 ] && date -Is > "$OUT/$CFG.done"
