#!/usr/bin/env bash
# Run smoke tests one after another (never two GPU jobs at once). Usage: smoke_queue.sh <pid-to-wait-for|0> <env> <config>...
ROOT=~/projects/summary-verification-benchmark
cd "$ROOT" && export PYTHONPATH=src
WAIT=$1; shift
while [ "$WAIT" != 0 ] && kill -0 "$WAIT" 2>/dev/null; do sleep 20; done
for c in "$@"; do
  case $c in fenice-*) PY=envs/fenice/bin/python ;; *) PY=envs/main/bin/python ;; esac
  echo "== $c $(date -Is)"
  $PY -W ignore -m svb.run --config "$c" --split dev --smoke --out results/smoke_20261006 --overwrite 2>&1 \
    | grep -v "Loading weights\|it/s\]" | tail -4
done
echo ALLDONE
