#!/bin/bash
# Real-benchmark queue for Spark (GB10). One job at a time = each runs at full GPU speed.
# Auto-waits for any currently-running benchmark (e.g. the in-flight TAQA) before starting.
# Launch: cd ~/Desktop/saam-engram && nohup bash scripts/bench_queue.sh > logs/bench_queue.log 2>&1 </dev/null & disown
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python

# pattern matches only the actual python jobs, never this shell (cmdline is "bash scripts/bench_queue.sh")
nrun(){ pgrep -fc "scripts/(taqa_run|templama_run|counterfact_run|tofu_run|longmemeval_run)\.py" 2>/dev/null || echo 0; }

QUEUE=(
  "templama_run.py --arm E1-ord-margin --n 300 --steps 1500 --split val --seed 0"   # temporal #2, full scale on GB10
  "counterfact_run.py --arm E1-ord-margin --n 300 --hold 300 --steps 1500 --seed 0" # supersession + locality (model-editing metrics)
  "tofu_run.py --forget 100 --retain 200 --steps 900 --seed 0"                       # deletion: forget-quality x utility via exact delete
  "taqa_run.py --arm E1-ord-margin --n 60 --steps 1500 --seed 0"                     # TAQA right-sized (high-churn: ~16 eras/q, keep facts <~1k for rank-8)
  "longmemeval_run.py --tenants 20 --max-sessions 8 --steps 500 --seed 0"            # assistant memory (dated sessions -> weights)
  "templama_run.py --arm E1-ord-margin --n 300 --steps 1500 --split val --seed 1"    # TempLAMA 2nd seed
  "counterfact_run.py --arm E1 --n 300 --hold 300 --steps 1500 --seed 0"             # CounterFact time-only ablation
  "templama_run.py --arm E1 --n 300 --steps 1500 --split val --seed 0"               # TempLAMA time-only ablation
)
echo "[$(date +%H:%M)] BENCH QUEUE START, ${#QUEUE[@]} jobs; waiting for any in-flight benchmark"
i=0
for item in "${QUEUE[@]}"; do
  while [ "$(nrun)" -ge 1 ]; do sleep 30; done
  i=$((i+1))
  log="logs/bench_$(printf '%02d' $i)_$(echo "$item" | grep -oE '^[a-z_]+' ).log"
  echo "[$(date +%H:%M)] LAUNCH [$i/${#QUEUE[@]}] $item -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/$item > "$log" 2>&1 </dev/null &
  sleep 20
done
while [ "$(nrun)" -ge 1 ]; do sleep 60; done
echo "[$(date +%H:%M)] BENCH QUEUE DONE"
