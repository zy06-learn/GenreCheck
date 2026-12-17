#!/usr/bin/env bash
# Build envs/main: one PyTorch runtime for every verifier that is not version-pinned
# (LLM judges, Bespoke, MiniCheck, FactCG, SummaC, AlignScore, lexical), with fused kernels:
# flash-attn (attention), flash-linear-attention + causal-conv1d (Qwen3.5 linear-attention layers).
# Existing venvs are not touched. Each step is logged; a failed kernel step does not stop the rest.
set -uo pipefail
ROOT=~/projects/summary-verification-benchmark
ENV=$ROOT/envs/main
LOG=$ROOT/logs/env_main
PY=$ENV/bin/python
mkdir -p "$LOG"
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
# GB10 is sm_121; sm_120 cubins run on it (same major), and building one arch keeps compile time down.
export MAX_JOBS=6 NVCC_THREADS=2 TORCH_CUDA_ARCH_LIST="12.0" FLASH_ATTN_CUDA_ARCHS="120"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE FLASH_ATTENTION_FORCE_BUILD=TRUE

step() { echo "== $(date -Is) $1"; }
run() { step "$1"; shift; "$@" && echo "OK" || echo "FAILED rc=$?"; }

run venv uv venv --python 3.12 "$ENV"
run torch uv pip install --python "$PY" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
run base uv pip install --python "$PY" transformers==5.7.0 accelerate sentencepiece protobuf \
    tiktoken==0.12.0 nltk scikit-learn pandas rouge-score einops ninja packaging psutil setuptools wheel
run triton-check "$PY" -c "import triton; print('triton', triton.__version__)"
run fla uv pip install --python "$PY" flash-linear-attention
run causal-conv1d nice -n 10 uv pip install --python "$PY" --no-build-isolation causal-conv1d
run flash-attn nice -n 10 uv pip install --python "$PY" --no-build-isolation flash-attn
step freeze
uv pip freeze --python "$PY" > "$LOG/freeze.txt"
step done
