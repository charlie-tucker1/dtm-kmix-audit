#!/bin/bash
# Detached launcher for the DTM training run.
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p dtm/logs
# power logger (idempotent: kill any old one first)
pkill -f "powerlog.py" 2>/dev/null
nohup setsid python -u dtm/powerlog.py dtm/logs/power_training.csv >/dev/null 2>&1 &
echo "powerlog pid $!"
nohup setsid python -u dtm/train_dtm_fmnist.py > dtm/logs/train_grid60_f1.log 2>&1 &
echo "train pid $!"
