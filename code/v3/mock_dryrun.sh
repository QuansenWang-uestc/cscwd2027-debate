#!/usr/bin/env bash
# MOCK dry run of code/v3/run_confirm.py with RANDOM labels, outside the project folder; deleted afterwards.
set -e
ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
M=/tmp/claude-0/-workspace-home-zyc-auto/b35ec977-6d2f-4c88-bf9f-7e38547ee2a4/scratchpad/MOCK_c1_dryrun
rm -rf $M; mkdir -p $M
# random labels: MC -> random option letter; GSM8K -> random integer (ids only from the question files, no labels read)
env -u PYTHONPATH $PY - <<PYEOF
import json, random
r = random.Random(7); out = open('$M/MOCK_labels.jsonl', 'w')
for b in ('gsm8k', 'arc', 'mmlu'):
    for l in open('$ROOT/data/heldout/%s_heldout.jsonl' % b):
        q = json.loads(l)
        a = str(r.randint(0, 200)) if q['type'] == 'num' else 'ABCDE'[r.randrange(q.get('n_opts', 4))]
        out.write(json.dumps({'id': q['id'], 'answer': a}) + '\n')
PYEOF
cd $ROOT
env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 $PY code/v3/run_confirm.py --dry --labels $M/MOCK_labels.jsonl --out $M/MOCK_out --nb 300 2>&1 | tail -12
env -u PYTHONPATH $PY code/v3/post_confirm.py --confirm $M/MOCK_out | tail -3
env -u PYTHONPATH $PY code/v3/write_numbers_v3.py --confirm $M/MOCK_out --out $M/MOCK_numbers.tex
rm -rf $M
echo "MOCK removed; residue search:"; find /tmp /home/zyc -name 'MOCK_*' 2>/dev/null | grep -i c1 || echo "none"
