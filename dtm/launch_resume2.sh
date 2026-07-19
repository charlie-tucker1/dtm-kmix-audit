#!/bin/bash
# Resume #2: from resume-run internal epoch 5 (global 10), ACP lambda seeded 0.02.
cd "$(dirname "$0")/.."
source .venv/bin/activate

SRC=${1:?usage: launch_resume2.sh <model_saving_dir>}

pgrep -f "[p]owerlog.py" >/dev/null || { nohup setsid python -u dtm/powerlog.py dtm/logs/power_resume.csv >/dev/null 2>&1 & echo "powerlog pid $!"; }
pgrep -f "[p]ower_babysitter" >/dev/null || { nohup setsid bash dtm/power_babysitter.sh >/dev/null 2>&1 & echo "babysitter pid $!"; }
nohup setsid python -u dtm/resume_train.py "$SRC" 5 10 0.02 > dtm/logs/train_resume2.log 2>&1 &
echo "resume2-train pid $!"
