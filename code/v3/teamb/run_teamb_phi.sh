#!/usr/bin/env bash
# TEAM B (post hoc robustness, 2026-11-29 23:10; model switched 23:35 to SmolLM3-3B because Phi-3.5-mini does not fit
# the 0.29 GPU-memory share at max_model_len 8192): TB_MODEL replaces Qwen3-1.7B (team B = Qwen2.5-3B,
# Gemma-2-2B, SmolLM3-3B). Multiple-choice tasks only (ARC, MMLU). Same sampling and prompts as the frozen team.
# Development splits (dev, test, fresh, v3 held-out) and the fresh v4/v4x/v4y questions (labels stay sealed; generation
# reads no labels). Starts after the v4y generation. GPU chunks <= 20 min under the shared lock.
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh; cd $ROOT
until [ -f logs/v4/geny.done ]; do sleep 30; done
M=${TB_MODEL:-smollm3-3b}; G=$ROOT/results/v4/teamb/gen; F=$ROOT/results/v4/teamb/fast; mkdir -p $G $F logs/v4/teamb
for round in 1 2 3 4 5; do
  miss=0
  for spec in "data:arc:dev" "data:arc:test" "data:arc:fresh" "data/heldout:arc:heldout" "data:mmlu:dev" "data:mmlu:test" "data:mmlu:fresh" "data/heldout:mmlu:heldout" \
              "data/v4_heldout:arc:v4" "data/v4_heldout:arc:v4x" "data/v4_heldout:arc:v4y" "data/v4_heldout:mmlu:v4" "data/v4_heldout:mmlu:v4x" "data/v4_heldout:mmlu:v4y"; do
    IFS=: read dd d sp <<< "$spec"
    if ! ls $G/${M}__${d}__${sp}__*.jsonl.gz >/dev/null 2>&1; then miss=1
      bash code/v3/teamb/gpu_chunk20.sh tb_gen_${d}_${sp}_$round $PY code/v3/teamb/gen_team_b.py $M $d:$sp:0 --datadir $ROOT/$dd --outd $G --budget_s 1150 > logs/v4/teamb/gen_${d}_${sp}_$round.log 2>&1; fi
    if ! ls $F/${M}__${d}__${sp}__direct-*.jsonl.gz >/dev/null 2>&1; then miss=1
      bash code/v3/teamb/gpu_chunk20.sh tb_direct_${d}_${sp}_$round $PY code/v3/gen_fast.py direct $M $d:$sp --datadir $ROOT/$dd --gendir $G --outd $F > logs/v4/teamb/direct_${d}_${sp}_$round.log 2>&1; fi
  done
  [ "$miss" = 0 ] && break
done
echo "DONE miss=$miss $(date '+%F %T')" > logs/v4/teamb/gen.done
