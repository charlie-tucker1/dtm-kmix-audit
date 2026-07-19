#!/bin/bash
# Detached launcher: resume DTM training from run-2 epoch 5 + support stack.
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p dtm/logs

SRC=${1:?usage: launch_resume.sh <model_saving_dir> (printed by your launch_train.sh run)}

nohup setsid python -u dtm/powerlog.py dtm/logs/power_resume.csv >/dev/null 2>&1 &
echo "powerlog pid $!"
nohup setsid bash dtm/power_babysitter.sh >/dev/null 2>&1 &
echo "babysitter pid $!"
nohup setsid python -u dtm/resume_train.py "$SRC" 5 15 > dtm/logs/train_resume.log 2>&1 &
echo "resume-train pid $!"
