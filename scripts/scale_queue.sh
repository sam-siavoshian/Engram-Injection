#!/bin/bash
# Model-size scaling: run the three STRONG results (temporal flip, CounterFact supersession,
# TOFU deletion) at each model size, tagged by size, VRAM captured in each report.
# E1 auto-resolves injection to all-but-final layers; E2 scales its band to model depth.
# 32B is added by scale_queue_32b.sh once its weights finish downloading.
# Launch: cd ~/Desktop/saam-engram && nohup bash scripts/scale_queue.sh > logs/scale_queue.log 2>&1 </dev/null & disown
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python
MAXJ=2

nrun(){ pgrep -fc "scripts/(run_seeds|counterfact_run|tofu_run)\.py" 2>/dev/null || echo 0; }

M3=Qwen/Qwen2.5-3B-Instruct
M7=Qwen/Qwen2.5-7B-Instruct
M14=Qwen/Qwen2.5-14B-Instruct

QUEUE=(
  "run_seeds.py --arm E1-ord-margin --seeds 0,1,2 --steps 1000 --base-model $M3 --tag 3B"
  "counterfact_run.py --arm E1-ord-margin --n 200 --hold 200 --steps 1200 --base-model $M3 --tag 3B"
  "tofu_run.py --forget 60 --retain 120 --steps 800 --base-model $M3 --tag 3B"
  "run_seeds.py --arm E1-ord-margin --seeds 0,1,2 --steps 1000 --base-model $M7 --tag 7B"
  "counterfact_run.py --arm E1-ord-margin --n 200 --hold 200 --steps 1200 --base-model $M7 --tag 7B"
  "tofu_run.py --forget 60 --retain 120 --steps 800 --base-model $M7 --tag 7B"
  "run_seeds.py --arm E1-ord-margin --seeds 0,1,2 --steps 1000 --base-model $M14 --tag 14B"
  "counterfact_run.py --arm E1-ord-margin --n 200 --hold 200 --steps 1200 --base-model $M14 --tag 14B"
  "tofu_run.py --forget 60 --retain 120 --steps 800 --base-model $M14 --tag 14B"
)

echo "[$(date +%H:%M)] SCALE QUEUE START, ${#QUEUE[@]} jobs (3B/7B/14B x flip/CF/TOFU), MAXJ=$MAXJ"
i=0
for item in "${QUEUE[@]}"; do
  while [ "$(nrun)" -ge "$MAXJ" ]; do sleep 30; done
  i=$((i+1))
  tag=$(echo "$item" | grep -oE "tag [0-9A-Za-z-]+" | cut -d' ' -f2)
  task=$(echo "$item" | grep -oE "^[a-z_]+")
  log="logs/scale_${i}_${task}_${tag}.log"
  echo "[$(date +%H:%M)] LAUNCH [$i/${#QUEUE[@]}] $task @ $tag -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/$item > "$log" 2>&1 </dev/null &
  sleep 25
done
while [ "$(nrun)" -ge 1 ]; do sleep 60; done
echo "[$(date +%H:%M)] SCALE QUEUE DONE"
