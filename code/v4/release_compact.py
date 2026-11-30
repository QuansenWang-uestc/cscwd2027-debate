"""Write the size-reduced files of the release archive into STAGE (called by make_submission.sh).
1. results/v4/confirm/per_question_frozen.pkl: the per-question outcomes of the confirmatory run (per_question.pkl,
   874 MB, every knob of every method) restricted to the knobs that the paper uses: the frozen knob of every method at
   every budget (frozen_v4.json) and the ablation knobs (frozen_v4_abl.json), and the spend-matched CTP knobs of the post hoc check at B=4 (posthoc_r3.json). Same keys as per_question.pkl; each value
   keeps (correct, cost) for baselines and (correct, cost, stopping step, top posterior) for CTP;
   review/recompute_v4.py runs on it unchanged. The full file is re-created by run_confirm_v4.py (--dry, see README).
2. results/v4/post/post.json: the descriptive analyses reported in the paper and the supplement.
3. Generations of the development questions and of team B without the chain-of-thought text field (in 'rounds' and 'sc'; all fields the
   pipeline reads are kept: pred, n_gen, n_prompt, mean_p, mean_lp, finish). Held-out generations of the main team are
   shipped unchanged by make_submission.sh (their sha256 are listed in experiments/prespec_v4.md).
Usage: release_compact.py STAGE"""
import os, sys, json, pickle, gzip, glob, shutil
import numpy as np, ast
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ST = sys.argv[1]
K_ = lambda k: tuple(k) if isinstance(k, list) else k
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
AB = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_abl.json')))
R3 = json.load(open(os.path.join(ROOT, 'results', 'v4', 'posthoc_r3', 'posthoc_r3.json')))
PQ = pickle.load(open(os.path.join(ROOT, 'results', 'v4', 'confirm', 'per_question.pkl'), 'rb'))
out = {}
for ds in PQ:
    keep = set()
    for B, v in FZ['budgets'].items():
        for m, k in v['knobs'][ds].items(): keep.add((m, K_(k)))
    for name, kv in AB.items():
        for B, kd in kv.items(): keep.add(('CTP4', K_(kd[ds])))
    for B, v in R3['spend'].items():                                   # spend-matched CTP knobs of the post hoc check (B=4, reported)
        if B != '4': continue
        for X, r in v.items():
            if r is not None: keep.add(('CTP4', ast.literal_eval(r['knobs'][ds])))
    def slim(k):   # baselines: (correct, cost); CTP: (correct, cost, stopping step, top posterior at the stop)
        v = PQ[ds][k]; r = (np.asarray(v[0]).astype(np.uint8), np.asarray(v[1]).astype(np.float32))
        return r + (np.asarray(v[2]).astype(np.int16), np.asarray(v[3]).astype(np.float32)) if k[0] == 'CTP4' else r
    out[ds] = {k: slim(k) for k in keep if k in PQ[ds]}
    miss = [k for k in keep if k not in PQ[ds]]
    assert not miss, (ds, miss[:3])
os.makedirs(os.path.join(ST, 'results', 'v4', 'confirm'), exist_ok=True)
pickle.dump(out, open(os.path.join(ST, 'results', 'v4', 'confirm', 'per_question_frozen.pkl'), 'wb'))
print('per_question_frozen.pkl', {ds: len(v) for ds, v in out.items()})
P = json.load(open(os.path.join(ROOT, 'results', 'v4', 'post', 'post.json')))
P = {k: v for k, v in P.items() if k in ('calib', 'escalation', 'costmodels', 'learning')}
P['costmodels'] = {k: v for k, v in P['costmodels'].items() if k == 'out'}
P['learning'] = {ds: {n: r for n, r in v.items() if n != '100'} for ds, v in P['learning'].items()}
os.makedirs(os.path.join(ST, 'results', 'v4', 'post'), exist_ok=True)
json.dump(P, open(os.path.join(ST, 'results', 'v4', 'post', 'post.json'), 'w'), indent=1)
def strip(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src_dir, '*.jsonl.gz'))):
        with gzip.open(f, 'rt') as fi, gzip.open(os.path.join(dst_dir, os.path.basename(f)), 'wt') as fo:
            for line in fi:
                r = json.loads(line)
                for rnd in r.get('rounds', []):
                    for s in rnd: s.pop('text', None)
                for s in r.get('sc', []): s.pop('text', None)
                fo.write(json.dumps(r) + '\n')
        shutil.copy(f.replace('.jsonl.gz', '.meta.json'), dst_dir)
strip(os.path.join(ROOT, 'results', 'v3', 'gen'), os.path.join(ST, 'results', 'v3', 'gen'))
strip(os.path.join(ROOT, 'results', 'v4', 'teamb', 'gen'), os.path.join(ST, 'results', 'v4', 'teamb', 'gen'))
print('stripped generations written')
# post hoc round-3 file: the composite baseline at every budget and the spend-matched check at B=4 (the one reported)
os.makedirs(os.path.join(ST, 'results', 'v4', 'posthoc_r3'), exist_ok=True)
R3o = dict(R3); R3o['spend'] = {'4': R3['spend']['4']}
json.dump(R3o, open(os.path.join(ST, 'results', 'v4', 'posthoc_r3', 'posthoc_r3.json'), 'w'), indent=1)
