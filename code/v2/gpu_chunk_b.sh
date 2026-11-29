#!/usr/bin/env bash
# Like gpu_chunk.sh, but the hard timeout is an argument (the caller sets min(3540 s, remaining v2 GPU budget)).
# Usage: gpu_chunk_b.sh LABEL TIMEOUT_S command [args...]
LABEL=$1; TO=$2; shift 2
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
/home/zyc/auto/research/_shared/gpu_run.sh bash -c '
  s=$(date +%s); echo "[$(date "+%F %T")] LOCK '"$LABEL"' timeout_s='"$TO"'" >> logs/gpu_v2.log
  timeout '"$TO"' nice -n 10 "$@"; rc=$?
  e=$(date +%s); echo "[$(date "+%F %T")] FREE '"$LABEL"' rc=$rc held_s=$((e-s))" >> logs/gpu_v2.log
  exit $rc' _ "$@"
