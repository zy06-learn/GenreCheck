#!/usr/bin/env bash
# Build envs/fenice: FENICE's pinned stack (transformers ~=4.38.2, spacy 3.7.4 + en_core_web_sm 3.7.0,
# fastcoref 2.1.6, sentencepiece 0.2.0, scikit-learn 1.5.0) on the same torch build as envs/main.
set -uo pipefail
ROOT=~/projects/summary-verification-benchmark
ENV=$ROOT/envs/fenice
PY=$ENV/bin/python
LOG=$ROOT/logs/env_fenice
mkdir -p "$LOG"
step() { echo "== $(date -Is) $1"; }
run() { step "$1"; shift; "$@" && echo "OK" || echo "FAILED rc=$?"; }

run venv uv venv --python 3.12 "$ENV"
run torch uv pip install --python "$PY" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
run fenice-deps uv pip install --python "$PY" "transformers~=4.38.2" "spacy==3.7.4" "fastcoref==2.1.6" \
    "sentencepiece==0.2.0" "scikit-learn==1.5.0" "numpy<2" psutil nltk tqdm \
    "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.0/en_core_web_sm-3.7.0-py3-none-any.whl"
run check "$PY" -c "import torch, transformers, spacy, fastcoref, numpy; spacy.load('en_core_web_sm'); print(torch.__version__, transformers.__version__, spacy.__version__, numpy.__version__, torch.cuda.is_available())"
step freeze
uv pip freeze --python "$PY" > "$LOG/freeze.txt"
step done
