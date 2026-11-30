#!/usr/bin/env bash
# restart of run_fast_dev.sh after the first Qwen2.5 chunk failed (CUDA initialised before vLLM -> spawn error).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
ITEMS="gsm8k:dev gsm8k:test gsm8k:fresh arc:dev arc:test arc:fresh mmlu:dev mmlu:test mmlu:fresh"
while pgrep -f "gen_fast.py direct gemma2-2b" > /dev/null; do sleep 10; done
for m in qwen3-1.7b qwen25-3b gemma2-2b; do
  bash code/v3/gpu_chunk.sh "v3_direct_$m" $PY code/v3/gen_fast.py direct $m $ITEMS >> logs/v3/fast_direct_$m.log 2>&1
done
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  bash code/v3/gpu_chunk.sh "v3_score_$m" $PY code/v3/gen_fast.py score $m gsm8k:dev gsm8k:test gsm8k:fresh >> logs/v3/fast_score_$m.log 2>&1
done
echo ALLDONE >> logs/v3/fast_dev.done
