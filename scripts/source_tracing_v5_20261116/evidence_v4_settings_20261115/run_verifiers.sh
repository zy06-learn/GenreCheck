#!/usr/bin/env bash
set -euo pipefail
set +x
PROJECT=$(realpath "$1")
STAGE=$(realpath "$2")
cd "$PROJECT"
PY="$PROJECT/envs/main/bin/python"
export PYTHONPATH="$PROJECT/src" CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
configs=(factcg-official minicheck-ft5 hhem-2.1-open alignscore-large summac-zs-vitc-fullread infuse)
input="$STAGE/verifier_input/common.jsonl"
extra="$STAGE/verifier_input/ragtruth_non_test.jsonl"
test -f "$STAGE/verifier_input/inputs.complete.json"
mkdir "$STAGE/verifiers"
date -Is > "$STAGE/verifiers/launched_at"
nvidia-smi -q > "$STAGE/verifiers/device.txt"
find src/svb -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$STAGE/verifiers/harness_sha256.txt"

run() {
    local model=$1 supplied=$2 lane=$3
    shift 3
    local output="$STAGE/verifiers/$lane" meta="$STAGE/verifiers/$lane/$model/$(basename "$supplied" .jsonl)/meta.json"
    local -a cmd=("$PY" -u -m svb.run --config "$model" --input "$supplied" --out "$output" --chunk 1 "$@")
    printf '%q ' "${cmd[@]}" > "$STAGE/verifiers/$lane.$model.command"
    printf '\n' >> "$STAGE/verifiers/$lane.$model.command"
    "${cmd[@]}" > "$STAGE/verifiers/$lane.$model.log" 2>&1
    "$PY" - "$meta" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    m = json.load(f)
if not (m["n_items"] and m["n_written"] == m["n_items"] and m["n_failed"] < m["n_written"]):
    raise SystemExit("Unexpected result coverage. Inspect the score, cost, and meta files.")
PY
    date -Is > "$STAGE/verifiers/$lane.$model.done"
}

for model in "${configs[@]}"; do
    run "$model" "$input" smoke --smoke
done
for model in "${configs[@]}"; do
    run "$model" "$input" common
done
for model in "${configs[@]}"; do
    if [ "$model" != hhem-2.1-open ] && [ -s "$extra" ]; then
        run "$model" "$extra" ragtruth_non_test
    fi
done
date -Is > "$STAGE/verifiers/queue.done"
