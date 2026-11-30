#!/usr/bin/env bash
# MOCK dry run of code/v4/run_confirm_v4.py with RANDOM labels, outside the project folder; deleted afterwards.
set -e
ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
M=/tmp/claude-0/-workspace-home-zyc-auto/fea21ed3-67be-4199-8fd7-db685d812083/scratchpad/MOCK_c1_v4_dryrun
rm -rf $M; mkdir -p $M
# random labels: MC -> random option letter; GSM8K -> random integer (ids only from the question files, no labels read)
env -u PYTHONPATH $PY - <<PYEOF
import json, random
r = random.Random(7); out = open('$M/MOCK_labels.jsonl', 'w')
for b in ('gsm8k', 'arc', 'mmlu'):
    for sp in ('v4', 'v4x', 'v4y'):
        for l in open('$ROOT/data/v4_heldout/%s_%s.jsonl' % (b, sp)):
            q = json.loads(l)
            a = str(r.randint(0, 200)) if q['type'] == 'num' else 'ABCDE'[r.randrange(q.get('n_opts', 4))]
            out.write(json.dumps({'id': q['id'], 'answer': a}) + '\n')
PYEOF
cd $ROOT
env -u PYTHONPATH OMP_NUM_THREADS=3 nice -n 10 $PY code/v4/run_confirm_v4.py --dry --labels $M/MOCK_labels.jsonl --out $M/MOCK_out --nb 300 2>&1 | tail -12
env -u PYTHONPATH OMP_NUM_THREADS=3 C1_CONFIRM=$M/MOCK_out C1_LABELS=$M/MOCK_labels.jsonl C1_POSTOUT=$M/MOCK_post C1_SKIP_REFITS=1 nice -n 10 $PY code/v4/post_v4.py 2>&1 | tail -8
env -u PYTHONPATH $PY code/v4/write_numbers_v4.py --confirm $M/MOCK_out --post $M/MOCK_post --out $M/MOCK_numbers.tex | tail -2
env -u PYTHONPATH $PY code/v4/write_main_table.py --confirm $M/MOCK_out --out $M/MOCK_table.tex
env -u PYTHONPATH $PY code/v4/write_supp_tables_v4.py --confirm $M/MOCK_out --out $M/MOCK_supp.tex
env -u PYTHONPATH $PY review/recompute_v4.py $M/MOCK_out $M/MOCK_numbers.tex || true
rm -rf $M
echo "MOCK removed; residue search:"; r=$(find /tmp/claude-0 $ROOT -name 'MOCK_*' 2>/dev/null); [ -z "$r" ] && echo none || echo "$r"
