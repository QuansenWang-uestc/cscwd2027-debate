"""Descriptive development-data statistics that motivate CTP (all earlier questions; no held-out data).
Writes results/v3/dev_insight.json."""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
from ctp import Task, _isnum
J = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
def _fast_pred(t, i, m):
    f = t.fast[i][m]
    if t.typ == 'mc': return max(f['direct'], key=f['direct'].get)
    p = f['pred']
    return repr(round(float(p), 6)) if _isnum(p) else p

out = {}
for ds in ('gsm8k', 'arc', 'mmlu'):
    D = J[ds]; t = Task(D, [os.path.join(ROOT, 'results', 'v3', 'fast')], ('dev', 'test', 'fresh'))
    n = t.n; C = D['corr']; P = D['pred']
    order = [int(x) for x in np.argsort(-C.mean(axis=(0, 2)))]; b, b2 = order[0], order[1]
    r = dict(n=n, order=order, cot_acc=C.mean(axis=(0, 2)).tolist())
    # agreement as evidence: two samples of the best model agree vs first samples of the two best models agree
    same = [(P[i, b, 0] is not None and P[i, b, 0] == P[i, b, 1], C[i, b, 0]) for i in range(n)]
    cross = [(P[i, b, 0] is not None and P[i, b, 0] == P[i, b2, 0], C[i, b, 0]) for i in range(n)]
    r['same_agree_frac'] = float(np.mean([s for s, c in same])); r['same_agree_acc'] = float(np.mean([c for s, c in same if s]))
    r['cross_agree_frac'] = float(np.mean([s for s, c in cross])); r['cross_agree_acc'] = float(np.mean([c for s, c in cross if s]))
    # fast votes
    fa = np.array([[t.correct(i, _fast_pred(t, i, m)) for m in range(3)] for i in range(n)])
    r['fast_acc'] = fa.mean(0).tolist()
    preds = [[_fast_pred(t, i, m) for m in range(3)] for i in range(n)]
    un = np.array([p[0] is not None and p[0] == p[1] == p[2] for p in preds])
    r['fast_unanimous_frac'] = float(un.mean()); r['fast_unanimous_acc'] = float(np.mean([t.correct(i, preds[i][0]) for i in range(n) if un[i]])) if un.any() else None
    r['fast_tokens'] = float(np.mean([sum(f['ntok'] for f in t.fast[i]) for i in range(n)]))
    r['cot_tokens'] = float(np.mean(t.T)); r['cot_gen_tokens'] = float(np.mean(D['ng']))
    # pass@36 and plurality over all 36 CoT samples
    r['pass36'] = float(C.any(axis=(1, 2)).mean())
    out[ds] = r; print(ds, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
json.dump(out, open(os.path.join(ROOT, 'results', 'v3', 'dev_insight.json'), 'w'), indent=1)

