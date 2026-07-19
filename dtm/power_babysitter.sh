#!/bin/bash
# Duty-cycle babysitter: keeps DTM training alive on a flaky charger.
# - battery <= PAUSE_AT and discharging -> SIGSTOP training (GPU idles, battery recovers)
# - battery >= RESUME_AT (or fully charged) -> SIGCONT training
# Logs actions to dtm/logs/babysitter.log. Detach with setsid.

PAUSE_AT=30
RESUME_AT=60
LOG="$(dirname "$0")/logs/babysitter.log"

log() { echo "$(date '+%H:%M:%S') $*" >> "$LOG"; }

log "babysitter started (pause<=${PAUSE_AT}%, resume>=${RESUME_AT}%)"
while true; do
  PID=$(pgrep -f "train_dtm_fmnist.py|resume_train.py|kmix_sweep.py|tiny_ddpm.py" | head -1)
  if [ -z "$PID" ]; then
    # training gone: either finished or crashed; check every 5 min, exit after 30 min absent
    ABSENT=$((${ABSENT:-0}+1))
    [ "$ABSENT" -ge 6 ] && log "training absent 30min; exiting" && exit 0
    sleep 300; continue
  fi
  ABSENT=0
  CAP=$(cat /sys/class/power_supply/BAT1/capacity 2>/dev/null || echo 100)
  ST=$(cat /sys/class/power_supply/BAT1/status 2>/dev/null || echo Unknown)
  STATE=$(ps -o stat= -p "$PID" | head -c1)
  if [ "$STATE" != "T" ]; then
    # running: pause if low and draining
    if [ "$ST" = "Discharging" ] && [ "$CAP" -le "$PAUSE_AT" ]; then
      kill -STOP "$PID" && log "PAUSED at ${CAP}% (discharging)"
    fi
  else
    # paused: resume when recovered
    if [ "$CAP" -ge "$RESUME_AT" ] || [ "$ST" = "Full" ]; then
      kill -CONT "$PID" && log "RESUMED at ${CAP}% (${ST})"
    fi
  fi
  sleep 30
done
