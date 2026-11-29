#!/usr/bin/env bash
# Replaces run_fresh_cont.sh at 18:49 (coordinator check 18:46: enforce the 3 h v2 GPU cap = 10800 s held in
# logs/gpu_v2.log, which includes all dev runs since 16:22). Waits for the running chunk wrapper ($1, qwen3-1.7b
# attempt c1 started by run_fresh_cont.sh), then runs every missing fresh step with the identical config. Before each
# chunk: remaining = 10800 - used (code/v2/gpu_budget.py); timeout = min(3540, remaining); if remaining < 120 s,
# stop and record the missing jobs (no silent cut). Retry policy unchanged: at most 2 generation attempts per model.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
rem() { env -u PYTHONPATH $CPY code/v2/gpu_budget.py | awk '{print $2}'; }
report_missing() {
  for mm in qwen25-3b qwen3-1.7b gemma2-2b; do for d in gsm8k arc mmlu; do
    ls results/gen/${mm}__${d}__fresh__*.jsonl.gz >/dev/null 2>&1 || echo "MISSING transcript $mm $d"
    ls results/v2/score/${mm}__${d}__fresh__*__score-3551efa1.jsonl.gz >/dev/null 2>&1 || echo "MISSING score $mm $d"
  done; done
}
stop_budget() {
  echo "[$(date "+%F %T")] BUDGET STOP before $1: remaining $(rem) s < 120 s"
  echo "[$(date "+%F %T")] NOTE budget stop before $1 (3 h cap)" >> logs/gpu_v2.log
  report_missing; exit 0
}
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
echo "[$(date "+%F %T")] start; budget used/remaining: $(env -u PYTHONPATH $CPY code/v2/gpu_budget.py)"
for m in qwen25-3b qwen3-1.7b gemma2-2b; do
  case $m in qwen3-1.7b) attempts="c2";; gemma2-2b) attempts="c1 c2";; *) attempts="c2";; esac
  for attempt in $attempts; do
    n=$(ls results/gen/${m}__*__fresh__*.jsonl.gz 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] && break
    r=$(rem); [ "$r" -lt 120 ] && stop_budget fresh_gen_${m}_$attempt
    to=$(( r < 3540 ? r : 3540 )); bs=$(( to < 2100 ? to : 2100 ))
    code/v2/gpu_chunk_b.sh fresh_gen_${m}_$attempt $to $PY code/gen_multi.py $m gsm8k:fresh:0 arc:fresh:0 mmlu:fresh:0 --budget_s $bs > logs/v2_fresh_gen_${m}_$attempt.log 2>&1
    grep -E "^saved|^DONE|budget reached|Error" logs/v2_fresh_gen_${m}_$attempt.log | cut -c1-200
  done
  ns=$(ls results/v2/score/${m}__*__fresh__*__score-3551efa1.jsonl.gz 2>/dev/null | wc -l)
  n=$(ls results/gen/${m}__*__fresh__*.jsonl.gz 2>/dev/null | wc -l)
  if [ "$n" -gt "$ns" ]; then
    r=$(rem); [ "$r" -lt 120 ] && stop_budget fresh_score_$m
    to=$(( r < 3540 ? r : 3540 ))
    files=$(ls results/gen/${m}__*__fresh__*.jsonl.gz)
    code/v2/gpu_chunk_b.sh fresh_score_${m}_b $to $PY code/v2/gen_score.py $m $files --budget_s 3000 > logs/v2_fresh_score_${m}_b.log 2>&1
    grep -E "^saved|^exists|ALL DONE|Error" logs/v2_fresh_score_${m}_b.log | cut -c1-200
  fi
done
report_missing
echo "[$(date "+%F %T")] FINISHED; budget used/remaining: $(env -u PYTHONPATH $CPY code/v2/gpu_budget.py)"
