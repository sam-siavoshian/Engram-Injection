#!/bin/bash
# Phase 11: does the flip hold at 100 update pairs (4x scale)? Plus control + baseline
# at scale. Launch: cd ~/Desktop/saam-engram && nohup setsid bash scripts/queue3.sh > logs/queue3.log 2>&1 </dev/null &
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python
MAXJ=2
# arm | seeds | steps | pairs
QUEUE=(
  "E1-ord-margin|0,1,2|1200|100"   # winner at 100 pairs -- the scale robustness test
  "E1-margin|0,1,2|1200|100"       # margin-alone at 100 pairs
  "E1-ord-const|0|1200|100"        # clock frozen at scale (flip should still die)
  "E1|0,1|1200|100"                # baseline at scale (should not flip)
)
nrun(){ pgrep -fc "python scripts/run_seeds.py" 2>/dev/null || echo 0; }
echo "[$(date +%H:%M)] QUEUE3 (scale) START: ${#QUEUE[@]} jobs"
for item in "${QUEUE[@]}"; do
  IFS='|' read -r arm seeds steps pairs <<< "$item"
  while [ "$(nrun)" -ge "$MAXJ" ]; do sleep 30; done
  log="logs/q3_${arm}_${seeds//,/-}_p${pairs}.log"
  echo "[$(date +%H:%M)] LAUNCH $arm seeds=$seeds pairs=$pairs -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/run_seeds.py --arm "$arm" --seeds "$seeds" --steps "$steps" --pairs "$pairs" > "$log" 2>&1 </dev/null &
  sleep 25
done
echo "[$(date +%H:%M)] QUEUE3 all launched"
while [ "$(nrun)" -gt 0 ]; do sleep 60; done
echo "[$(date +%H:%M)] QUEUE3 DONE"
