#!/bin/bash
set -euo pipefail
root="$SCRATCH/w3-router"
mode=$1
cd "$root/pd22-pilot/$mode"
exec 9>pilot.lock
flock -n 9 || exit 0
# Let the existing 3k series and their transitions retain their interactive slots.
while pgrep -u "$USER" -fx 'bash interactive-retry.sh 8' >/dev/null || pgrep -u "$USER" -fx 'bash interactive.sh 14' >/dev/null; do sleep 30; done
while pgrep -u "$USER" -fx 'bash schedule.sh' >/dev/null && ! grep -qs 'Granted job allocation' "$root"/q4-router-pilot-1k/allocation.*; do sleep 30; done
while true; do
    log=$(mktemp allocation.XXXXXXXX)
    if salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 --gpus-per-node=4 \
        -t 04:00:00 -J "i-$mode-1k" srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none \
        bash one.sh qsub60 2>"$log"; then exit 0; fi
    if grep -q 'QOSMaxSubmitJobPerUserLimit' "$log" && ! grep -q 'Granted job allocation' "$log"; then sleep 30; else cat "$log" >&2; exit 1; fi
done
