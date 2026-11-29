#!/usr/bin/env bash
# Usage: run_gen_jobs.sh "model:dataset:split" ...   (each job takes the GPU lock separately;
# the 30-minute timeout applies to compute time only, i.e., it starts after the lock is acquired)
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
for job in "$@"; do
  IFS=: read m d s lim <<< "$job"; lim=${lim:-0}
  echo "[$(date +%T)] QUEUE $m $d $s"
  /home/zyc/auto/research/_shared/gpu_run.sh bash -c "echo \"[\$(date +%T)] LOCKED $m $d $s\"; timeout 1800 nice -n 10 $PY code/gen_debate.py $m $d $s --limit $lim > logs/gen_${m}_${d}_${s}.log 2>&1; echo \"[\$(date +%T)] END $m $d $s rc=\$?\""
  grep -E '^saved|^exists' logs/gen_${m}_${d}_${s}.log | cut -c1-160
done
