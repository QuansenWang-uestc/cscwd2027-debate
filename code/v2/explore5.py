"""Exploration (development data only): fast-agent (direct answer) signal quality and fixed-k combinations."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib2 import *

rows = []
for m in MODELS:
    for ds in DATASETS:
        S = load_dev(m, ds)
        line = f'{m} {ds} n={S.n}: cot1={100*S.sc_corr_each[:,0].mean():.1f} sc3={100*S.sc_vote_corr[:,3].mean():.1f} sc6={100*S.sc_vote_corr[:,6].mean():.1f} sc12={100*S.sc_vote_corr[:,12].mean():.1f}'
        r = dict(sc3=S.sc_vote_corr[:, 3].mean(), sc6=S.sc_vote_corr[:, 6].mean())
        if S.typ == 'mc':
            fc = fast_correct(S); line += f' fast={100*fc.mean():.1f}'; r['fast'] = fc.mean()
        for k in [3, 6]:
            for b in [0.0, 0.1, 0.3, 0.5, 1.0, 2.0]:
                a = run_fixed_k_fast(S, k, b).mean(); r[f'k{k}_b{b}'] = a
            line += f' | k{k}: ' + ' '.join(f'b{b}={100*r[f"k{k}_b{b}"]:.1f}' for b in [0.0, 0.1, 0.3, 0.5, 1.0, 2.0])
        print(line, flush=True); rows.append(r)
keys = rows[0].keys()
print('MEAN', ' '.join(f'{k}={100*np.mean([r[k] for r in rows if k in r]):.2f}' for k in keys))
