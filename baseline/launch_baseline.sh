#!/bin/bash
# Detached DDPM baseline chain: train -> sample -> frozen-FID eval.
cd "$(dirname "$0")/.."
source .venv/bin/activate

pgrep -f "[p]owerlog.py" >/dev/null || { nohup setsid python -u dtm/powerlog.py dtm/logs/power_resume.csv >/dev/null 2>&1 & echo "powerlog pid $!"; }
pgrep -f "[p]ower_babysitter" >/dev/null || { nohup setsid bash dtm/power_babysitter.sh >/dev/null 2>&1 & echo "babysitter pid $!"; }

nohup setsid bash -c '
  python -u baseline/tiny_ddpm.py train &&
  python -u baseline/tiny_ddpm.py sample &&
  python -u baseline/fid_eval.py "baseline/out/ddpm_samples_S*.npy" &&
  echo "[baseline] ALL DONE"
' > dtm/logs/baseline.log 2>&1 &
echo "baseline-chain pid $!"
