#!/usr/bin/env bash
# Append-only orchestration. Rerun only after reviewing the last stage and its artifacts.
set -euo pipefail
set +x
PROJECT=$(realpath "$1")
STAGE=$(realpath "$2")
DATA=$(realpath "$3")
CODE=$(cd "$(dirname "$0")" && pwd)
PY="$PROJECT/envs/main/bin/python"
cd "$PROJECT"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

stamp() { TZ=Asia/Shanghai date -Is; }
log() { printf '%s %s\n' "$(stamp)" "$*"; }
trap 'rc=$?; log "pipeline exit=$rc"; exit "$rc"' EXIT

prepare() {
    local name=$1 ids=$2 dir="$STAGE/$1"
    if [ ! -f "$dir/plan.complete.json" ]; then
        log "prepare $name from $ids"
        CUDA_VISIBLE_DEVICES= "$PY" -u "$CODE/table_plan.py" "$DATA" "$dir" \
            --candidates v4 --d7 --sample-file "$STAGE/$ids" >> "$STAGE/$name.prepare.log" 2>&1
    fi
}

annotate() {
    local name=$1 budget=$2 dir="$STAGE/$1"
    if [ ! -f "$dir/complete.json" ]; then
        log "Claude Message Batches $name budget_usd=$budget"
        (
            set -a
            . ~/.config/svb/anthropic.env
            set +a
            exec env CUDA_VISIBLE_DEVICES= "$PY" -u "$CODE/source_tracing.py" run "$dir" --budget-usd "$budget"
        ) >> "$STAGE/$name.api.log" 2>&1
    fi
}

test -f "$STAGE/data_audit.json"
test -f "$STAGE/samples.json"
log "pipeline start project=$PROJECT stage=$STAGE data=$DATA code=$CODE"
prepare source_smoke smoke_ids.txt
annotate source_smoke 0.10
prepare pilot_setting pilot_ids.txt
if [ ! -f "$STAGE/pilot_shared/plan.complete.json" ]; then
    "$PY" "$CODE/next_stage.py" clone "$STAGE/pilot_setting" "$STAGE/pilot_shared"
fi
annotate pilot_setting 0.55
annotate pilot_shared 0.55
prepare screen_eval screeneval_ids.txt
annotate screen_eval 0.80
if [ ! -f "$STAGE/pilot_review.json" ]; then
    "$PY" "$CODE/next_stage.py" pilot-qc "$DATA" "$STAGE/pilot_setting" "$STAGE/pilot_shared" \
        "$STAGE/screen_eval" "$STAGE/pilot_review.json"
fi
"$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' \
    "$STAGE/pilot_review.json"

prepare source_full full_source_ids.txt
annotate source_full 30.00
if [ ! -f "$STAGE/verifier_input/inputs.complete.json" ]; then
    "$PY" "$CODE/next_stage.py" verifiers "$DATA" "$STAGE/source_full" "$STAGE/verifier_input"
fi

# Allow active research jobs to finish outside the controlled measurement window.
while pgrep -f 'unified_evidence_annotation_v3[.]py prepare|prepare_screeneval_v4[.]py|svb[.]run' >/dev/null ||
      nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '^[0-9]'; do
    log "waiting for the controlled CPU/GPU window"
    sleep 300
done
log "verifier queue starting from scratch"
exec bash "$CODE/run_verifiers.sh" "$PROJECT" "$STAGE"
