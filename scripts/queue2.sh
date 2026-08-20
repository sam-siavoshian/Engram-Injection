#!/bin/bash
# Extension queue: complete the 10-seed final for the winner + margin-alone, plus
# control replication and baseline seeds. Coordinates with queue.sh via the same
# 2-slot cap. Launch: cd ~/Desktop/saam-engram && nohup setsid bash scripts/queue2.sh > logs/queue2.log 2>&1 </dev/null &
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python
MAXJ=2
QUEUE=(
  "E1-ord-margin|5,6,7|1000"   # complete winner toward 10 seeds
  "E1-ord-margin|8,9|1000"
  "E1-margin|5,6,7|1000"       # complete margin-alone toward 10 seeds
  "E1-margin|8,9|1000"
  "E1-ord-const|1,2|1000"      # replicate the clock-freeze control (kills the flip?)
  "E1|3,4,5|1200"              # baseline seeds for the comparison
  "E1|6,7,8,9|1200"
)
nrun(){ pgrep -fc "python scripts/run_seeds.py" 2>/dev/null || echo 0; }
echo "[$(date +%H:%M)] QUEUE2 START: ${#QUEUE[@]} jobs, max $MAXJ concurrent"
for item in "${QUEUE[@]}"; do
  IFS='|' read -r arm seeds steps <<< "$item"
  while [ "$(nrun)" -ge "$MAXJ" ]; do sleep 30; done
  log="logs/q2_${arm}_${seeds//,/-}.log"
  echo "[$(date +%H:%M)] LAUNCH $arm seeds=$seeds -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/run_seeds.py --arm "$arm" --seeds "$seeds" --steps "$steps" > "$log" 2>&1 </dev/null &
  sleep 25
done
echo "[$(date +%H:%M)] QUEUE2 all launched"
while [ "$(nrun)" -gt 0 ]; do sleep 60; done
echo "[$(date +%H:%M)] QUEUE2 DONE"
