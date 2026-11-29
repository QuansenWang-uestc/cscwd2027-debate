#!/usr/bin/env bash
# Resume (2026-11-23 18:15): review signals for the two models whose dev review runs never started
# (qwen25-3b finished at 16:26 before the session dropped; it is not rerun).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
for m in gemma2-2b qwen3-1.7b; do
  files=$(ls results/gen/${m}__*__dev__*.jsonl.gz results/gen/${m}__*__test__*.jsonl.gz)
  code/v2/gpu_chunk.sh review_dev_$m $PY code/v2/gen_review.py $m $files --budget_s 3000 > logs/v2_review_dev_$m.log 2>&1
  grep -E "^saved|ALL DONE|Error" logs/v2_review_dev_$m.log | cut -c1-220
done
echo FINISHED
