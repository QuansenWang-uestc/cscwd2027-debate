#!/usr/bin/env bash
# TEAM B (post hoc, 2026-11-29): Granite-3.3-2B slow votes (12 per question) on development and held-out questions, then
# fast votes. Same sampling as the frozen team. GPU chunks <= 20 min under the shared lock (logs/gpu_v3.log).
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
M=granite33-2b; G=$ROOT/results/v3/teamb/gen
DEV="gsm8k:dev:0 gsm8k:test:0 gsm8k:fresh:0 arc:dev:0 arc:test:0 arc:fresh:0 mmlu:dev:0 mmlu:test:0 mmlu:fresh:0"
for attempt in 1 2 3 4 5 6 7 8; do
  n=$(ls $G/${M}__*__d*.jsonl.gz $G/${M}__*__test__*.jsonl.gz $G/${M}__*__fresh__*.jsonl.gz 2>/dev/null | wc -l)
  [ "$n" -ge 9 ] && break
  bash code/v3/teamb/gpu_chunk20.sh teamb_dev_$attempt $PY code/v3/teamb/gen_team_b.py $M $DEV --datadir $ROOT/data --outd $G --budget_s 1050 > logs/v3/teamb/gen_dev_$attempt.log 2>&1
done
for attempt in 1 2 3 4; do
  n=$(ls $G/${M}__*__heldout__*.jsonl.gz 2>/dev/null | wc -l)
  [ "$n" -ge 3 ] && break
  bash code/v3/teamb/gpu_chunk20.sh teamb_ho_$attempt $PY code/v3/teamb/gen_team_b.py $M gsm8k:heldout:0 arc:heldout:0 mmlu:heldout:0 --datadir $ROOT/data/heldout --outd $G --budget_s 1050 > logs/v3/teamb/gen_ho_$attempt.log 2>&1
done
bash code/v3/teamb/gpu_chunk20.sh teamb_fast_dev $PY code/v3/gen_fast.py direct $M gsm8k:dev gsm8k:test gsm8k:fresh arc:dev arc:test arc:fresh mmlu:dev mmlu:test mmlu:fresh --datadir $ROOT/data --gendir $G --outd $ROOT/results/v3/teamb/fast > logs/v3/teamb/fast_dev.log 2>&1
bash code/v3/teamb/gpu_chunk20.sh teamb_fast_ho $PY code/v3/gen_fast.py direct $M gsm8k:heldout arc:heldout mmlu:heldout --datadir $ROOT/data/heldout --gendir $G --outd $ROOT/results/v3/teamb/fast_heldout > logs/v3/teamb/fast_ho.log 2>&1
echo DONE $(date '+%F %T') > logs/v3/teamb/gen.done
