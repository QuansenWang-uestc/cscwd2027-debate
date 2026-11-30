#!/usr/bin/env bash
# v3 GPU chunk: one command under the shared GPU lock, hard 30-minute timeout, lock-held time appended to logs/gpu_v3.log.
# Usage: gpu_chunk.sh LABEL command [args...]
LABEL=$1; shift
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 TORCH_NUM_THREADS=5
cd $ROOT
/home/zyc/auto/research/_shared/gpu_run.sh bash -c '
  s=$(date +%s); echo "[$(date "+%F %T")] LOCK '"$LABEL"'" >> logs/gpu_v3.log
  timeout 1800 nice -n 10 "$@"; rc=$?
  e=$(date +%s); echo "[$(date "+%F %T")] FREE '"$LABEL"' rc=$rc held_s=$((e-s))" >> logs/gpu_v3.log
  exit $rc' _ "$@"
