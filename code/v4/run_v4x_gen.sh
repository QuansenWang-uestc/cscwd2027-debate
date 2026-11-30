#!/usr/bin/env bash
# EXTENSION v4x (400 more per benchmark); starts after the v4 runner has finished.
until [ -f /home/zyc/auto/research/2026-11-19_cscwd27_debate/logs/v4/gen.done ]; do sleep 30; done
# v4 fresh held-out transcripts (labels sealed) + fast signals; identical generation code and settings as v3
# (code/v3/gen_team.py, code/v3/gen_fast.py). GPU chunks <= 20 min under the shared lock; scripts skip finished files.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
G=$ROOT/results/v4/gen; H="--gendir $G --datadir $ROOT/data/v4_heldout --outd $ROOT/results/v4/fast_heldout"
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  for attempt in 1 2 3 4 5; do
    n=$(ls $G/${m}__*__v4x__*.jsonl.gz 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] && break
    bash code/v3/teamb/gpu_chunk20.sh v4x_gen_${m}_$attempt $PY code/v3/gen_team.py $m gsm8k:v4x:0 arc:v4x:0 mmlu:v4x:0 --datadir $ROOT/data/v4_heldout --outd $G --budget_s 1050 > logs/v4/genx_${m}_$attempt.log 2>&1
  done
done
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  bash code/v3/teamb/gpu_chunk20.sh v4x_direct_$m $PY code/v3/gen_fast.py direct $m gsm8k:v4x arc:v4x mmlu:v4x $H > logs/v4/directx_$m.log 2>&1
done
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  bash code/v3/teamb/gpu_chunk20.sh v4x_score_$m $PY code/v3/gen_fast.py score $m gsm8k:v4x $H > logs/v4/scorex_$m.log 2>&1
done
echo ALLDONE $(date '+%F %T') > logs/v4/genx.done
