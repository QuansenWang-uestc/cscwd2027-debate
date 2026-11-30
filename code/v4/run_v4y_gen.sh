#!/usr/bin/env bash
# SECOND EXTENSION v4y (800 more per benchmark, 2026-11-29 23:00). Identical generation code and settings as v3/v4
# (code/v3/gen_team.py, code/v3/gen_fast.py). GPU chunks <= 20 min under the shared lock; scripts skip finished files.
# Retries every missing file (host OOM kills of the vLLM engine) up to 6 rounds.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
G=$ROOT/results/v4/gen; F=$ROOT/results/v4/fast_heldout; H="--gendir $G --datadir $ROOT/data/v4_heldout --outd $F"
for round in 1 2 3 4 5 6; do
  miss=0
  for m in qwen25-3b gemma2-2b qwen3-1.7b; do
    for d in gsm8k arc mmlu; do
      if ! ls $G/${m}__${d}__v4y__*.jsonl.gz >/dev/null 2>&1; then miss=1
        bash code/v3/teamb/gpu_chunk20.sh v4y_gen_${m}_${d}_$round $PY code/v3/gen_team.py $m $d:v4y:0 --datadir $ROOT/data/v4_heldout --outd $G --budget_s 1150 > logs/v4/geny_${m}_${d}_$round.log 2>&1; fi
    done
  done
  for m in qwen25-3b gemma2-2b qwen3-1.7b; do
    n=$(ls $F/${m}__*__v4y__direct-*.jsonl.gz 2>/dev/null | wc -l)
    if [ "$n" -lt 3 ]; then miss=1
      bash code/v3/teamb/gpu_chunk20.sh v4y_direct_${m}_$round $PY code/v3/gen_fast.py direct $m gsm8k:v4y arc:v4y mmlu:v4y $H > logs/v4/directy_${m}_$round.log 2>&1; fi
    if ! ls $F/${m}__gsm8k__v4y__score-*.jsonl.gz >/dev/null 2>&1; then miss=1
      bash code/v3/teamb/gpu_chunk20.sh v4y_score_${m}_$round $PY code/v3/gen_fast.py score $m gsm8k:v4y $H > logs/v4/scorey_${m}_$round.log 2>&1; fi
  done
  [ "$miss" = 0 ] && break
done
echo "ALLDONE miss=$miss $(date '+%F %T')" > logs/v4/geny.done
