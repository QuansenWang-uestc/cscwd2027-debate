#!/usr/bin/env bash
# v2 dev: direct-answer signals (gen_score.py) for every development transcript (old dev + old test), all 3 models.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
code/v2/gpu_chunk.sh smoke_score $PY code/v2/gen_score.py qwen25-3b results/gen/qwen25-3b__gsm8k__dev__2d08b3c8c2.jsonl.gz results/gen/qwen25-3b__arc__dev__dda2f05a08.jsonl.gz --limit 5 --outd $ROOT/results/v2/smoke_score > logs/v2_smoke_score.log 2>&1 || { echo SMOKE FAILED; exit 1; }
grep -E "^saved|Error" logs/v2_smoke_score.log | cut -c1-200
for m in qwen25-3b gemma2-2b qwen3-1.7b; do
  files=$(ls results/gen/${m}__*__dev__*.jsonl.gz results/gen/${m}__*__test__*.jsonl.gz)
  code/v2/gpu_chunk.sh score_dev_$m $PY code/v2/gen_score.py $m $files --budget_s 3000 > logs/v2_score_dev_$m.log 2>&1
  grep -E "^saved|ALL DONE|Error" logs/v2_score_dev_$m.log | cut -c1-220
done
echo FINISHED
