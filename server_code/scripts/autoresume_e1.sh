#!/bin/bash
# Reboot hook (crontab @reboot) and queue runner: E1 first, then the compute-budget sweeps.
# Resumes whichever stage is unfinished (both use --resume); does nothing if that stage is already running.
# Without ANTHROPIC_API_KEY the API judge is skipped (E1's is complete).
cd ~/projects/summary-verification-benchmark || exit 0
[ "$1" = "--now" ] || sleep 120  # at boot: let the GPU driver and filesystems come up
if [ ! -f results/e1_20261021/.E1_DONE ]; then
  pgrep -f "scripts/run_e1_20261021.sh" >/dev/null && exit 0
  echo "=== $(date -u +%FT%TZ) AUTO-RESUME E1" >> logs/e1_20261021.log
  setsid nohup bash -c 'bash scripts/run_e1_20261021.sh >> logs/e1_20261021.log 2>&1; bash scripts/autoresume_e1.sh --now' \
    < /dev/null > /dev/null 2>&1 &
  exit 0
fi
if [ ! -f results/sweeps_20261026/.SWEEPS_DONE ]; then
  pgrep -f "scripts/run_sweeps_small_20261031.sh" >/dev/null && exit 0
  echo "=== $(date -u +%FT%TZ) START/RESUME SWEEPS" >> logs/sweeps_20261026.log
  setsid nohup bash scripts/run_sweeps_small_20261031.sh >> logs/sweeps_20261026.log 2>&1 < /dev/null &
  exit 0
fi
# T/F on the long-document datasets (AggreFact, DiverseSumm), queued after the other sweeps
[ -f results/sweeps_20261026/.T_LONG_DONE ] && exit 0
pgrep -f "scripts/run_sweeps_long_20261101.sh" >/dev/null && exit 0
echo "=== $(date -u +%FT%TZ) START/RESUME T_LONG" >> logs/sweeps_long_20261101.log
setsid nohup bash scripts/run_sweeps_long_20261101.sh >> logs/sweeps_long_20261101.log 2>&1 < /dev/null &
