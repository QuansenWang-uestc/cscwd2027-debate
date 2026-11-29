import sys, os, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib import *
from common import is_correct
model, ds = sys.argv[1], sys.argv[2]
S = Setting(model, ds, 'dev'); T = node_tables(S)
print('node acc', {nd: round(T[nd]['corr'].mean() * 100, 1) for nd in NODES})
# pooled transcript plurality at debate nodes
typ = 'num' if ds == 'gsm8k' else 'mc'
for r in [1, 2]:
    acc = np.mean([is_correct(plurality(sum([S.d_pred[i][t] for t in range(r + 1)], []))[0], S.gold[i], typ) for i in range(S.n)])
    acc_last2 = np.mean([is_correct(plurality(sum([S.d_pred[i][t] for t in range(max(0, r - 1), r + 1)], []))[0], S.gold[i], typ) for i in range(S.n)])
    print(f'debate r{r}: final-round plurality {S.d_plur_corr[:, r].mean()*100:.1f}  pooled all rounds {acc*100:.1f}  pooled last two {acc_last2*100:.1f}')
st = ValueStop().fit(S).states(S)
for name, nd in [('a3', 'a3')]:
    for s in range(6):
        idx = st['a3'] == s
        if idx.sum() == 0: continue
        print(f'a3 state agree={s//2} chg={s%2} n={idx.sum():3d} acc a3={T["a3"]["corr"][idx].mean():.2f} v6={T["v6"]["corr"][idx].mean():.2f} v9={T["v9"]["corr"][idx].mean():.2f} v12={T["v12"]["corr"][idx].mean():.2f} d1={T["d1"]["corr"][idx].mean():.2f} d2={T["d2"]["corr"][idx].mean():.2f}')
vs = ValueStop().fit(S)
print('in-sample frontier (lambda, acc, calls):')
seen = set()
for lam in LAMBDAS:
    o, path = vs.run(S, lam)
    key = (round(o['corr'].mean(), 4), round(o['calls'].mean(), 2))
    if key in seen: continue
    seen.add(key); print(f'  {lam:.4f} {key[0]*100:.1f} {key[1]:.2f}', dict(collections.Counter(path)))
