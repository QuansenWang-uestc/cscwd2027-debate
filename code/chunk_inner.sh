#!/usr/bin/env bash
# Runs while holding the GPU lock. Takes the jobs at the head of the queue that share the first job's model,
# runs them in ONE process (model loaded once, gen_multi.py stops starting new jobs after 21 min), then removes
# the finished ones from the queue. Queue lines: model:dataset:split:limit
source /home/zyc/auto/research/2026-11-19_cscwd27_debate/code/env.sh
cd $ROOT
Q=$1
[ -s "$Q" ] || exit 0
m0=$(head -n1 "$Q" | cut -d: -f1)
specs=""
while read -r line; do
  m=$(echo "$line" | cut -d: -f1); [ "$m" != "$m0" ] && break
  specs="$specs $(echo "$line" | cut -d: -f2-4)"
done < "$Q"
echo "[$(date +%T)] RUN $m0 :$specs"
timeout 1740 nice -n 10 $PY code/gen_multi.py $m0 $specs --budget_s 1140 > logs/gen_multi_${m0}_$(date +%H%M%S).log 2>&1
echo "[$(date +%T)] END $m0 rc=$? done: $(grep -c '^DONE' logs/gen_multi_${m0}_*.log | tail -1)"
# drop finished jobs (those whose output exists) from the queue
env -u PYTHONPATH $CPY - "$Q" <<'PY'
import sys, json, os
sys.path.insert(0, '/home/zyc/auto/research/2026-11-19_cscwd27_debate/code')
from common import gen_path
q = sys.argv[1]; keep = []
for line in open(q).read().split():
    m, d, s, l = line.split(':')
    cfg = dict(model=m, dataset=d, split=s, limit=int(l), n_agents=3, rounds=3, n_sc=12, temperature=0.7, top_p=0.95,
               max_tokens=512, max_model_len=8192, prompt_version='du2023-v1', seed_base=20261119,
               data_version='v2-dev-from-test-pool', kv_cache_dtype='auto', gpu_mem=0.29)
    if not os.path.exists(gen_path(cfg)):
        keep.append(line)
    else:
        print('done:', line)
open(q, 'w').write('\n'.join(keep) + ('\n' if keep else ''))
PY
