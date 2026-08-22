#!/bin/bash
# Priority: run Omar's joint semantic-temporal experiment for real (3 seeds), then resume
# model scaling (32B + Llama via the extra queue). Launch:
#   cd ~/Desktop/saam-engram && nohup bash scripts/joint_then_scale.sh > logs/joint_then_scale.log 2>&1 </dev/null & disown
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python

echo "[$(date +%H:%M)] REAL JOINT RUN (seeds 0,1,2) starting"
CUDA_VISIBLE_DEVICES=0 $PY scripts/joint_run.py --seeds 0,1,2 > logs/joint_real.log 2>&1
echo "[$(date +%H:%M)] JOINT DONE (exit $?) -> resuming model scaling (32B + Llama)"
exec bash scripts/scale_queue_extra.sh
