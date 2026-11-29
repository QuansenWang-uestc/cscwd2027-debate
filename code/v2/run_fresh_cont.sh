#!/usr/bin/env bash
# Continuation of run_fresh.sh after the 18:37 session disconnect killed its parent shell (the qwen25-3b generation
# process survived, holding the GPU lock). Waits for that process ($1), then runs every still-missing fresh step with
# the identical config. New log names; nothing is overwritten. Launched detached (setsid nohup).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
if [ -n "$1" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 10; done
  echo "[$(date "+%F %T")] NOTE fresh_gen_qwen25-3b_1 (pid $1) ended; its wrapper died in the 18:37 disconnect, so no FREE line: lock held from 18:28:16 to this note" >> logs/gpu_v2.log
fi
for m in qwen25-3b qwen3-1.7b gemma2-2b; do
  for attempt in c1 c2; do
    n=$(ls results/gen/${m}__*__fresh__*.jsonl.gz 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] && break
    code/v2/gpu_chunk.sh fresh_gen_${m}_$attempt $PY code/gen_multi.py $m gsm8k:fresh:0 arc:fresh:0 mmlu:fresh:0 --budget_s 2100 > logs/v2_fresh_gen_${m}_$attempt.log 2>&1
    grep -E "^saved|^DONE|budget reached|Error" logs/v2_fresh_gen_${m}_$attempt.log | cut -c1-200
  done
  ns=$(ls results/v2/score/${m}__*__fresh__*__score-3551efa1.jsonl.gz 2>/dev/null | wc -l)
  if [ "$ns" -lt 3 ]; then
    files=$(ls results/gen/${m}__*__fresh__*.jsonl.gz)
    code/v2/gpu_chunk.sh fresh_score_$m $PY code/v2/gen_score.py $m $files --budget_s 3000 > logs/v2_fresh_score_$m.log 2>&1
    grep -E "^saved|ALL DONE|Error" logs/v2_fresh_score_$m.log | cut -c1-200
  fi
done
echo "[$(date "+%F %T")] FINISHED"
