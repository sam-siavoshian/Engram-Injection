#!/bin/bash
# Omar's work-order completion: the numbers he needs to write the paper.
#   Phase 10  true 10-seed of the winner (sharded 0-4 / 5-9 for parallelism, merged after)
#   Phase 11  scale to 100 update pairs, 5 seeds + clock-freeze control + baseline
#   Phase 6   LR sweep {1e-4, 1e-3} and LoRA-capacity sweep {4, 16} on the winner
# Distinct output files per job => safe to run 2 concurrently on the GB10.
# Waits for the in-flight TAQA to finish, then chains bench_queue.sh (the external benchmarks).
# Launch: cd ~/Desktop/saam-engram && nohup bash scripts/omar_queue.sh > logs/omar_queue.log 2>&1 </dev/null & disown
cd ~/Desktop/saam-engram || exit 1
PY=~/Desktop/Time-Model-repo/.venv/bin/python
MAXJ=2

nrs(){ pgrep -fc "scripts/run_seeds\.py" 2>/dev/null || echo 0; }
ntaqa(){ pgrep -fc "scripts/taqa_run\.py" 2>/dev/null || echo 0; }

QUEUE=(
  "--arm E1-ord-margin --seeds 0,1,2,3,4 --steps 1000 --tag A"          # Phase 10 shard A
  "--arm E1-ord-margin --seeds 5,6,7,8,9 --steps 1000 --tag B"          # Phase 10 shard B
  "--arm E1-ord-margin --seeds 0,1,2,3,4 --steps 1200 --pairs 100"      # Phase 11 winner @100 pairs
  "--arm E1-ord-const  --seeds 0        --steps 1200 --pairs 100"       # Phase 11 clock-freeze control
  "--arm E1           --seeds 0,1       --steps 1200 --pairs 100"       # Phase 11 baseline
  "--arm E1-ord-margin --seeds 0        --steps 1000 --lr 1e-4 --tag lr1e4"   # Phase 6 LR
  "--arm E1-ord-margin --seeds 0        --steps 1000 --lr 1e-3 --tag lr1e3"
  "--arm E1-ord-margin --seeds 0        --steps 1000 --rank 4  --tag r4"      # Phase 6 LoRA capacity
  "--arm E1-ord-margin --seeds 0        --steps 1000 --rank 16 --tag r16"
)

echo "[$(date +%H:%M)] OMAR QUEUE: waiting for in-flight TAQA to finish"
while [ "$(ntaqa)" -ge 1 ]; do sleep 30; done
echo "[$(date +%H:%M)] TAQA done. Launching ${#QUEUE[@]} work-order jobs (MAXJ=$MAXJ)"
i=0
for item in "${QUEUE[@]}"; do
  while [ "$(nrs)" -ge "$MAXJ" ]; do sleep 30; done
  i=$((i+1))
  log="logs/omar_$(printf '%02d' $i).log"
  echo "[$(date +%H:%M)] LAUNCH [$i/${#QUEUE[@]}] $item -> $log"
  CUDA_VISIBLE_DEVICES=0 nohup $PY scripts/run_seeds.py $item > "$log" 2>&1 </dev/null &
  sleep 20
done
while [ "$(nrs)" -ge 1 ]; do sleep 60; done

# Phase 10: merge the two 10-seed shards into one report
echo "[$(date +%H:%M)] merging 10-seed shards"
$PY - <<'PYEOF'
import json, glob
seeds=[]
for f in ["reports/w2_multiseed_E1-ord-margin_A.json","reports/w2_multiseed_E1-ord-margin_B.json"]:
    try: seeds += json.load(open(f)).get("seeds",[])
    except Exception as e: print("skip",f,e)
if seeds:
    pna=[s.get("prefers_new_after") for s in seeds if s.get("prefers_new_after") is not None]
    out={"arm":"E1-ord-margin","n_seeds":len(seeds),"seeds":seeds,
         "prefers_new_after_mean": round(sum(pna)/len(pna),4) if pna else None,
         "prefers_new_after_all": pna,
         "mean_delta_across_seeds": round(sum(s.get("mean_delta",0) for s in seeds)/len(seeds),4)}
    json.dump(out, open("reports/w2_multiseed_E1-ord-margin_10seed.json","w"), indent=2)
    print("10-SEED MERGED:", json.dumps({k:out[k] for k in ["n_seeds","prefers_new_after_mean","prefers_new_after_all"]}))
PYEOF

echo "[$(date +%H:%M)] OMAR QUEUE DONE -> chaining external benchmark queue"
exec bash scripts/bench_queue.sh
