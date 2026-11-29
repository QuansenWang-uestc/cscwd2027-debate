#!/usr/bin/env bash
# v2 fresh test (experiments/preregistration_v2.md section 7): transcripts with the unchanged gen_multi.py, then the
# fast-agent signals with the unchanged gen_score.py. One GPU chunk per (model, step); a missing job is rerun once
# with identical config (gen_multi.py skips finished jobs).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
for m in qwen25-3b qwen3-1.7b gemma2-2b; do
  for attempt in 1 2; do
    n=$(ls results/gen/${m}__*__fresh__*.jsonl.gz 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] && break
    code/v2/gpu_chunk.sh fresh_gen_${m}_$attempt $PY code/gen_multi.py $m gsm8k:fresh:0 arc:fresh:0 mmlu:fresh:0 --budget_s 2100 > logs/v2_fresh_gen_${m}_$attempt.log 2>&1
    grep -E "^saved|^DONE|budget reached|Error" logs/v2_fresh_gen_${m}_$attempt.log | cut -c1-200
  done
  files=$(ls results/gen/${m}__*__fresh__*.jsonl.gz)
  code/v2/gpu_chunk.sh fresh_score_$m $PY code/v2/gen_score.py $m $files --budget_s 3000 > logs/v2_fresh_score_$m.log 2>&1
  grep -E "^saved|ALL DONE|Error" logs/v2_fresh_score_$m.log | cut -c1-200
done
echo FINISHED
