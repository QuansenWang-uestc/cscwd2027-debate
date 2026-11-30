#!/usr/bin/env bash
# run a CPU job detached with the paper's CPU limits; usage: bg.sh LOG cmd...
LOG=$1; shift
cd /home/zyc/auto/research/2026-11-19_cscwd27_debate
setsid nohup env -u PYTHONPATH OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 nice -n 10 "$@" > "$LOG" 2>&1 < /dev/null &
