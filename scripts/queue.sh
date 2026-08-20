#!/bin/bash
# Autonomous experiment queue. Keeps MAXJ jobs on the GPU at all times, runs the
# priority list top-to-bottom, never lets the GPU idle. Launch detached:
#   cd ~/Desktop/saam-engram && nohup setsid bash scripts/queue.sh > logs/queue.log 2>&1 </dev/null &
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python
MAXJ=2
mkdir -p logs runs reports

# arm | seeds | steps  --- most important first
QUEUE=(
  "E1-margin|0,1,2|1000"        # Phase 5: does the margin loss flip it WITHOUT ordinal?
  "E1-ord-margin|1,2|1000"      # replicate the ordinal+margin flip
  "E1-ord-const|0|1000"         # Phase 8: clock frozen, does order carry it?
  "E1-ord|2|1200"               # finish the 3-seed ordinal replication
  "E1-ord-margin-lo|0|1000"     # Phase 5 lambda grid: 0.1
  "E1-ord-margin-hi|0|1000"     # Phase 5 lambda grid: 0.5
  "E1|1,2|1200"                 # baseline 3-seed (fair comparison)
  "E1-ord-margin|3,4|1000"      # extend winning arm toward the 10-seed final
  "E1-ord|3,4|1200"             # extend ordinal seeds
  "E1-margin|3,4|1000"          # extend margin-only seeds
)

nrun(){ pgrep -fc "python scripts/run_seeds.py" 2>/dev/null || echo 0; }
echo "[$(date +%H:%M)] QUEUE START: ${#QUEUE[@]} jobs, max $MAXJ concurrent"
for item in "${QUEUE[@]}"; do
  IFS='|' read -r arm seeds steps <<< "$item"
  while [ "$(nrun)" -ge "$MAXJ" ]; do sleep 30; done
  log="logs/q_${arm}_${seeds//,/-}.log"
  echo "[$(date +%H:%M)] LAUNCH $arm seeds=$seeds steps=$steps -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/run_seeds.py --arm "$arm" --seeds "$seeds" --steps "$steps" > "$log" 2>&1 </dev/null &
  sleep 25
done
echo "[$(date +%H:%M)] QUEUE: all launched, waiting for the last jobs"
while [ "$(nrun)" -gt 0 ]; do sleep 60; done
echo "[$(date +%H:%M)] QUEUE DONE"
