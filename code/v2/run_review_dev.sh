#!/usr/bin/env bash
# v2 pilot on DEVELOPMENT data: review signals for every old dev+test transcript (all now development data).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  files=$(ls results/gen/${m}__*__dev__*.jsonl.gz results/gen/${m}__*__test__*.jsonl.gz)
  code/v2/gpu_chunk.sh review_dev_$m $PY code/v2/gen_review.py $m $files --budget_s 3000 > logs/v2_review_dev_$m.log 2>&1
  grep -E "^saved|ALL DONE|Error" logs/v2_review_dev_$m.log | cut -c1-220
done
echo FINISHED
