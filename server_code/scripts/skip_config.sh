#!/usr/bin/env bash
# Skip one queued smoke test: kill its run as soon as it starts and remove its partial output.
ROOT=~/projects/summary-verification-benchmark
NAME=$1
until P=$(pgrep -f "svb[.]run --config $NAME( |$)"); do sleep 5; done
kill $P && sleep 2 && rm -rf "$ROOT/results/smoke_20261006/$NAME" && echo "skipped $NAME"
