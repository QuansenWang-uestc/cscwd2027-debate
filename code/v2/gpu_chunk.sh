#!/usr/bin/env bash
# v2 GPU chunk: runs one command under the shared GPU lock, with a hard 60-minute timeout, and appends the
# lock-held wall time to logs/gpu_v2.log (the v2 GPU budget is 3 h, REDESIGN_2026-11-23.md).
# Usage: gpu_chunk.sh LABEL command [args...]
LABEL=$1; shift
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
/home/zyc/auto/research/_shared/gpu_run.sh bash -c '
  s=$(date +%s); echo "[$(date "+%F %T")] LOCK '"$LABEL"'" >> logs/gpu_v2.log
  timeout 3540 nice -n 10 "$@"; rc=$?
  e=$(date +%s); echo "[$(date "+%F %T")] FREE '"$LABEL"' rc=$rc held_s=$((e-s))" >> logs/gpu_v2.log
  exit $rc' _ "$@"
