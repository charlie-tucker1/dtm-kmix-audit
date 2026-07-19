#!/bin/bash
# Detached K_mix sweep launcher.
# Usage: launch_kmix.sh <model_saving_dir> <epoch> <out_csv> <log> [beta_modes]
cd "$(dirname "$0")/.."
source .venv/bin/activate
SRC=$1; EPOCH=$2; OUT=$3; LOG=$4; MODES=${5:-}

pgrep -f "[p]owerlog.py" >/dev/null || { nohup setsid python -u dtm/powerlog.py dtm/logs/power_resume.csv >/dev/null 2>&1 & echo "powerlog pid $!"; }
# restart babysitter: a running instance may predate the kmix/ddpm watch pattern
pkill -f "[p]ower_babysitter" 2>/dev/null
nohup setsid bash dtm/power_babysitter.sh >/dev/null 2>&1 &
echo "babysitter pid $!"
nohup setsid python -u dtm/kmix_sweep.py "$SRC" "$EPOCH" "$OUT" ${MODES:+"$MODES"} > "$LOG" 2>&1 &
echo "kmix-sweep pid $!"
