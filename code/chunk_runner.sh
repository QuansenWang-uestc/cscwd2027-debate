#!/usr/bin/env bash
# Repeatedly acquires the shared GPU lock and runs a chunk of queued jobs (see chunk_inner.sh).
Q=/home/zyc/auto/research/2026-11-19_cscwd27_debate/code/queue.txt
while [ -s "$Q" ]; do
  echo "[$(date +%T)] waiting for lock ($(wc -l < $Q) jobs left)"
  /home/zyc/auto/research/_shared/gpu_run.sh bash /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/chunk_inner.sh $Q
  echo "[$(date +%T)] lock released"
  sleep 2
done
echo "[$(date +%T)] ALL DONE"
