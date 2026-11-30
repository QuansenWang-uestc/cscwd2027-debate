#!/usr/bin/env bash
# Fill-up: after run_v4_gen.sh and run_v4x_gen.sh have finished, retry every missing transcript / fast / score file
# (host OOM kills of the vLLM engine). Same scripts and settings; finished files are skipped by the scripts.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
until [ -f logs/v4/gen.done ] && [ -f logs/v4/genx.done ]; do sleep 30; done
G=$ROOT/results/v4/gen; F=$ROOT/results/v4/fast_heldout
for round in 1 2 3 4 5 6; do
  miss=0
  for sp in v4 v4x; do
    for m in qwen25-3b gemma2-2b qwen3-1.7b; do
      for d in gsm8k arc mmlu; do
        if ! ls $G/${m}__${d}__${sp}__*.jsonl.gz >/dev/null 2>&1; then miss=1
          bash code/v3/teamb/gpu_chunk20.sh fill_gen_${m}_${d}_${sp}_$round $PY code/v3/gen_team.py $m $d:$sp:0 --datadir $ROOT/data/v4_heldout --outd $G --budget_s 1050 > logs/v4/fill_gen_${m}_${d}_${sp}_$round.log 2>&1; fi
      done
    done
  done
  for sp in v4 v4x; do
    for m in qwen25-3b gemma2-2b qwen3-1.7b; do
      n=$(ls $F/${m}__*__${sp}__direct-*.jsonl.gz 2>/dev/null | wc -l)
      if [ "$n" -lt 3 ]; then miss=1
        bash code/v3/teamb/gpu_chunk20.sh fill_direct_${m}_${sp}_$round $PY code/v3/gen_fast.py direct $m gsm8k:$sp arc:$sp mmlu:$sp --gendir $G --datadir $ROOT/data/v4_heldout --outd $F > logs/v4/fill_direct_${m}_${sp}_$round.log 2>&1; fi
      if ! ls $F/${m}__gsm8k__${sp}__score-*.jsonl.gz >/dev/null 2>&1; then miss=1
        bash code/v3/teamb/gpu_chunk20.sh fill_score_${m}_${sp}_$round $PY code/v3/gen_fast.py score $m gsm8k:$sp --gendir $G --datadir $ROOT/data/v4_heldout --outd $F > logs/v4/fill_score_${m}_${sp}_$round.log 2>&1; fi
    done
  done
  [ "$miss" = 0 ] && break
done
echo "FILLDONE miss=$miss $(date '+%F %T')" > logs/v4/fill.done
