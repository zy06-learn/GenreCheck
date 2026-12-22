#!/usr/bin/env bash
# All tables and figures of the paper from the released tables (CPU only).
#   bash scripts/run_analysis.sh [tables] [output directory]
set -euo pipefail
cd "$(dirname "$0")/.."
tables=${1:-results/tables}
out=${2:-results/reproduced}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
for rq in rq1 rq2 rq2_controlled rq3 rq4; do
  echo "== $rq"
  python -m genrecheck.analysis.$rq --tables "$tables" --out "$out/$rq"
done
python -m genrecheck.figures.frontier --results "$out/rq1" --out "$out/figures/rq1_frontier.pdf"
python -m genrecheck.figures.combination --results "$out/rq4" --out "$out/figures/rq4_curves.pdf"
python -m genrecheck.figures.combination --results "$out/rq4" --out "$out/figures/rq4_curves_all.pdf" \
  --genres news papers reports web meetings interviews dialogue narrative
