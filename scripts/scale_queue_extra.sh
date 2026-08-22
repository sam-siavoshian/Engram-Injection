#!/bin/bash
# Second wave of the model-size scaling: 32B (big, runs alone) + Llama-3.1-8B (cross-family).
# Self-gating: waits for the main 3B/7B/14B queue to drain, then for each model's weights to
# finish downloading, before running its {flip, CounterFact, TOFU} suite one at a time.
# Launch: cd ~/Desktop/saam-engram && nohup bash scripts/scale_queue_extra.sh > logs/scale_extra.log 2>&1 </dev/null & disown
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python

nrun(){ pgrep -fc "scripts/(run_seeds|counterfact_run|tofu_run)\.py" 2>/dev/null || echo 0; }
wait_dl(){ echo "[$(date +%H:%M)] waiting for weights: $1"; while ! grep -q "DONE" "$1" 2>/dev/null; do
  grep -qiE "Traceback|Error|No space" "$1" 2>/dev/null && { echo "[$(date +%H:%M)] DOWNLOAD FAILED: $1"; return 1; }
  sleep 60; done; echo "[$(date +%H:%M)] weights ready: $1"; }

run_model(){   # $1=model  $2=tag
  for job in \
    "run_seeds.py --arm E1-ord-margin --seeds 0,1,2 --steps 1000 --base-model $1 --tag $2" \
    "counterfact_run.py --arm E1-ord-margin --n 200 --hold 200 --steps 1200 --base-model $1 --tag $2" \
    "tofu_run.py --forget 60 --retain 120 --steps 800 --base-model $1 --tag $2"; do
    while [ "$(nrun)" -ge 1 ]; do sleep 60; done          # big models: strictly one at a time
    task=$(echo "$job" | grep -oE "^[a-z_]+")
    echo "[$(date +%H:%M)] LAUNCH $2 $task"
    CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/$job > "logs/scale_${2}_${task}.log" 2>&1 </dev/null &
    sleep 25
  done
  while [ "$(nrun)" -ge 1 ]; do sleep 60; done
}

echo "[$(date +%H:%M)] EXTRA: waiting for any GPU job to finish"
while [ "$(nrun)" -ge 1 ]; do sleep 60; done

# 14B TOFU gap first (was deprioritized so Omar's joint run had the GPU)
if [ ! -f reports/tofu_14B_s0.json ]; then
  echo "[$(date +%H:%M)] LAUNCH 14B tofu (deferred gap)"
  CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/tofu_run.py --forget 60 --retain 120 --steps 800 \
    --base-model Qwen/Qwen2.5-14B-Instruct --tag 14B > logs/scale_14B_tofu.log 2>&1 </dev/null &
  while [ "$(nrun)" -ge 1 ]; do sleep 60; done
fi

# weights come from ModelScope (HF throttled); load from the local dirs ms_download.sh writes
wait_dl logs/ms_32b.log   && run_model "$HOME/models/Qwen2.5-32B-Instruct" 32B
wait_dl logs/ms_llama.log && run_model "$HOME/models/Meta-Llama-3.1-8B-Instruct" llama8b

echo "[$(date +%H:%M)] EXTRA QUEUE DONE"
