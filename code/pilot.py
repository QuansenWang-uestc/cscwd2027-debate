"""Pilot / Go-No-Go: 5-fold cross-fitting inside dev. Usage: pilot.py MODEL DATASET [DATASET ...] [--tag T]"""
import json, sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib import *

args = [a for a in sys.argv[1:] if not a.startswith('--')]
tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'pilot'
model, datasets = args[0], args[1:]
CANDS = ['ours', 'ours_bud', 'ours_pool', 'ours_shr', 'ours_pool_bud', 'ours_pool_shr', 'ours_shr_bud', 'ours_pool_shr_bud']
ABL = CANDS + ['myopic', 'ours_debate', 'ours_vote', 'debate_pool']
METHODS = BASELINES + ABL
BUDGETS = [4, 6]
rng = np.random.default_rng(0)
res = {}
ALL = {ds: Setting(model, ds, 'dev') for ds in datasets}
for ds in datasets:
    S = ALL[ds]
    print(f'== {ds} n={S.n}  round plurality acc:', np.round(S.d_plur_corr.mean(0), 3),
          ' SC@k:', np.round(S.sc_vote_corr[:, [1, 3, 6, 9, 12]].mean(0), 3),
          ' unanimity rate by round:', np.round(S.d_unan.mean(0), 3))
    folds = np.array_split(rng.permutation(S.n), 5)
    for B in BUDGETS:
        held = {m: dict(corr=np.zeros(S.n, bool), calls=np.zeros(S.n)) for m in METHODS + ['best_base']}
        for f in range(5):
            te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
            calS, teS = S.subset(tr), S.subset(te)
            calS.prior_sets = [ALL[o] for o in datasets if o != ds]
            best = None
            for m in METHODS:
                r = select_and_apply(m, calS, teS, B)
                if r is None:          # no feasible knob within budget on these folds
                    held[m]['corr'][te] = False; held[m]['calls'][te] = np.nan
                    continue
                knob, cacc, ccost, o = r
                held[m]['corr'][te] = o['corr']; held[m]['calls'][te] = o['calls']
                if m in BASELINES and (best is None or cacc > best[0]):
                    best = (cacc, m, o)
            held['best_base']['corr'][te] = best[2]['corr']; held['best_base']['calls'][te] = best[2]['calls']
            held['best_base'].setdefault('which', []).append(best[1])
        res[(ds, B)] = held
        line = '  '.join(f"{m}:{held[m]['corr'].mean()*100:.1f}/{held[m]['calls'].mean():.2f}" for m in METHODS + ['best_base'])
        print(f'B={B} [acc%/calls] {line}  best={held["best_base"]["which"]}')
# pooled difference ours - best baseline, bootstrap over questions within each dataset
for B in BUDGETS:
    for m in ABL:
        d = [res[(ds, B)][m]['corr'].astype(float) - res[(ds, B)]['best_base']['corr'] for ds in datasets]
        point = np.mean([x.mean() for x in d])
        boots = []
        for b in range(10000):
            boots.append(np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in d]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f'B={B} {m} - best_base: {point*100:+.2f} pts  95% CI [{lo*100:+.2f}, {hi*100:+.2f}]')
# R2 selection score: mean over B in {4, 6} of the pooled cross-fitted difference to the strongest baseline
print('--- R2 candidate scores (mean of B=4 and B=6 pooled differences, points)')
for m in CANDS:
    sc = np.mean([np.mean([(res[(ds, B)][m]['corr'].astype(float) - res[(ds, B)]['best_base']['corr']).mean() for ds in datasets]) for B in BUDGETS])
    print(f'{m:22s} {sc*100:+.2f}')
