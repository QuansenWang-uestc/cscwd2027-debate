"""Exploration on development data only: answer selection at fixed k (plurality vs confidence-weighted votes)."""
import sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from devdata import *

def agg(preds, w):
    s = defaultdict(float); first = {}
    for j, (p, x) in enumerate(zip(preds, w)):
        if p is None: continue
        s[p] += x; first.setdefault(p, j)
    if not s: return None
    return max(s, key=lambda a: (s[a], -first[a]))

rows = []
for m in MODELS:
    for ds in DATASETS:
        D = load(m, ds)
        res = {}
        for k in [3, 4, 6, 12]:
            acc = defaultdict(list)
            for i in range(D.n):
                P = D.pred[i][:k]; g = D.gold[i]
                cor = lambda a: is_correct(a, g, D.typ)
                acc['plur'].append(cor(agg(P, np.ones(k))))
                acc['mp'].append(cor(agg(P, D.mp[i, :k])))
                for T in [0.05, 0.1, 0.2]:
                    acc[f'exp{T}'].append(cor(agg(P, np.exp(D.lp[i, :k] / T))))
                acc['mp_notr'].append(cor(agg(P, D.mp[i, :k] * (~D.trunc[i, :k]))))
                acc['any'].append(D.corr[i, :k].any())
            res[k] = {a: 100 * np.mean(v) for a, v in acc.items()}
        print(m, ds, D.n, ' | '.join(f"k{k}: " + ' '.join(f"{a}={v:.1f}" for a, v in r.items()) for k, r in res.items()), flush=True)
        rows.append(res)
for k in [3, 4, 6, 12]:
    keys = rows[0][k].keys()
    print('MEAN k', k, ' '.join(f"{a}={np.mean([r[k][a] for r in rows]):.2f}" for a in keys))
