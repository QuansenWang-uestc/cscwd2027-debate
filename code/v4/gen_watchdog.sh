#!/usr/bin/env bash
# Kills MY hung generation chunk (gen_team.py / gen_fast.py of this paper) when its vLLM engine core was OOM-killed by
# the host (the main process would otherwise hang until the 20-min timeout). Only processes whose command line
# contains this paper's data/v4_heldout path are touched. Logs to logs/v4/watchdog.log.
cd /home/zyc/auto/research/2026-11-19_cscwd27_debate
while [ ! -f logs/v4/genx.done ]; do
  f=$(ls -t logs/v4/gen_*.log logs/v4/genx_*.log logs/v4/direct*.log logs/v4/score*.log 2>/dev/null | head -1)
  if [ -n "$f" ] && grep -aq "engine core exited unexpectedly" "$f" && ! grep -aq "WATCHDOG" "$f"; then
    for p in $(pgrep -f "v4_heldout"); do
      if ps -o args= -p $p | grep -q "^/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python code/v3/gen_"; then
        kill $p && echo "$(date '+%F %T') killed $p after engine death ($f)" >> logs/v4/watchdog.log
      fi
    done
    echo "WATCHDOG $(date '+%F %T')" >> "$f"
  fi
  sleep 20
done
