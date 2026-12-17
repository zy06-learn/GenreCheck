#!/bin/bash
# Reboot hook (crontab @reboot) for the 2026-11-14 jobs: round-1 verifier queue, v3 evidence prepare/run.
# Each job is resumed only if it is unfinished and not already running. Remove the crontab line to disable.
cd ~/projects/summary-verification-benchmark || exit 0
[ "$1" = "--now" ] || sleep 120  # at boot: let the GPU driver and filesystems come up
log() { echo "$(date -Is) $*"; }
C=$PWD/results/evidence_annotation_v3h1_20261115_code
export XDG_RUNTIME_DIR=/run/user/$(id -u)
# cap PROP... -- CMD: run CMD in a user cgroup scope when the user bus exists (no lingering at boot), else uncapped
cap() { local props=(); while [ "$1" != "--" ]; do props+=(-p "$1"); shift; done; shift
  if [ -S "$XDG_RUNTIME_DIR/bus" ]; then setsid nohup systemd-run --user --scope "${props[@]}" "$@"; else setsid nohup "$@"; fi; }

# 1. Round-1 verifier queue (resumable; trailing half-written lines are backed up, then trimmed)
Q=results/natural_round1_20261114
if [ ! -f $Q/queue.done ] && ! pgrep -f "run_natural_round1.sh full" >/dev/null; then
  B=$Q/_crash_backup_$(date +%Y%m%dT%H%M)
  envs/main/bin/python - "$Q" "$B" <<'EOF'
import json, shutil, sys
from pathlib import Path
q, b = Path(sys.argv[1]), Path(sys.argv[2])
for p in list(q.glob("*/*/scores.jsonl")) + list(q.glob("*/*/cost.jsonl")):
    raw = p.read_bytes(); keep = []
    for line in raw.split(b"\n"):
        if not line:
            continue
        try:
            json.loads(line.decode()); keep.append(line)
        except Exception:
            break
    out = b"\n".join(keep) + (b"\n" if keep else b"")
    if out != raw:
        dst = b / p.relative_to(q); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
        p.write_bytes(out); print(f"trimmed {p}: {len(raw)} -> {len(out)} bytes (backup {dst})")
EOF
  log "RESTART verifier queue after reboot" >> logs/natural_round1_20261114.log
  cap MemoryMax=64G -- bash scripts/run_natural_round1.sh full \
    >> logs/natural_round1_20261114.log 2>&1 < /dev/null &
  log "verifier queue resumed"
fi

# 2. v3 evidence runs (pilot/full): resume only where an approved budget was recorded at launch
for R in results/evidence_annotation_v3h1_20261115_pilot results/evidence_annotation_v3h1_20261115_full; do
  [ -f $R/plan.complete.json ] && [ -f $R/approved_budget_usd ] && [ ! -f $R/complete.json ] || continue
  pgrep -f "unified_evidence_annotation_v3.py run $R" >/dev/null && continue
  L=logs/$(basename $R)_run.log; [ "$R" = results/evidence_annotation_v3h1_20261115_pilot ] && L=logs/evidence_annotation_v3h1_pilot_run.log
  log "RESTART after reboot; resuming" >> $L
  cap MemoryMax=8G -- bash $C/launch.sh $R "$(cat $R/approved_budget_usd)" \
    >> $L 2>&1 < /dev/null &
  log "evidence run resumed: $R"
done

# 3. v3 full prepare (not resumable): set the partial directory aside and start again
F=results/evidence_annotation_v3s_20261115_full
if [ -d $F ] && [ ! -f $F/plan.complete.json ] && ! pgrep -f "unified_evidence_annotation_v3.py prepare" >/dev/null; then
  S=$(date +%Y%m%dT%H%M); mv $F ${F}_aborted_$S; mv logs/evidence_annotation_v3s_full_prepare.log logs/evidence_annotation_v3s_full_prepare_aborted_$S.log
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$C OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 TOKENIZERS_PARALLELISM=false \
    cap MemoryMax=24G CPUQuota=1000% -- envs/main/bin/python -u \
    $C/unified_evidence_annotation_v3.py prepare data/verifier_efficiency_relational_20261113/benchmark.sqlite \
    data/genre_expansion_20261114/ready_v4 $F --scope core_and_supplement \
    > logs/evidence_annotation_v3s_full_prepare.log 2>&1 < /dev/null &
  log "full prepare restarted (partial set aside as ${F}_aborted_$S)"
fi
