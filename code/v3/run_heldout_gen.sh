#!/usr/bin/env bash
# v3 held-out transcripts (labels sealed) + fast signals. One GPU chunk (<= 30 min) per model and step;
# gen_team.py / gen_fast.py skip finished files, so a chunk that hits its budget is simply rerun.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
H="--gendir $ROOT/results/v3/gen --datadir $ROOT/data/heldout --outd $ROOT/results/v3/fast_heldout"
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  for attempt in 1 2 3; do
    n=$(ls results/v3/gen/${m}__*__heldout__*.jsonl.gz 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] && break
    bash code/v3/gpu_chunk.sh heldout_gen_${m}_$attempt $PY code/v3/gen_team.py $m gsm8k:heldout:0 arc:heldout:0 mmlu:heldout:0 --budget_s 1500 > logs/v3/heldout_gen_${m}_$attempt.log 2>&1
  done
done
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  bash code/v3/gpu_chunk.sh heldout_direct_$m $PY code/v3/gen_fast.py direct $m gsm8k:heldout arc:heldout mmlu:heldout $H > logs/v3/heldout_direct_$m.log 2>&1
done
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  bash code/v3/gpu_chunk.sh heldout_score_$m $PY code/v3/gen_fast.py score $m gsm8k:heldout $H > logs/v3/heldout_score_$m.log 2>&1
done
echo ALLDONE > logs/v3/heldout_gen.done
