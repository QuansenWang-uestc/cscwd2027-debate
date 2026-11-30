import pickle, numpy as np, sys, glob, gzip, json
from collections import defaultdict
sys.path.insert(0, 'code/v3')
from lib3 import seq_rr
from joint import MODELS
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
def load_scores(ds):
    S = {}
    for m in MODELS:
        d = {}
        for f in glob.glob(f'results/v2/score/{m}__{ds}__*__score-3551efa1.jsonl.gz'):
            for l in gzip.open(f, 'rt'):
                r = json.loads(l); d[r['id']] = r
        S[m] = d
    return S
for ds in ('arc', 'mmlu'):
    D = J[ds]; S = load_scores(ds); n = len(D['ids']); L = 'ABCDEFGHIJ'
    miss = sum(1 for q in D['ids'] for m in MODELS if q not in S[m]); print(ds, 'missing', miss)
    opts = sorted(set(k for q in D['ids'] for m in MODELS for k in S[m][q]['direct']))
    dirp = np.array([[[S[m][q]['direct'].get(o, 1e-12) for o in opts] for m in MODELS] for q in D['ids']])  # n,3,O
    gold = np.array([opts.index(g) for g in D['gold']])
    acc_m = (dirp.argmax(2) == gold[:, None]).mean(0); print('direct acc per model', acc_m.round(3))
    ens = np.log(np.clip(dirp, 1e-9, 1)).sum(1); print('direct ensemble (sum log)', (ens.argmax(1) == gold).mean().round(3), ' (sum p)', (dirp.sum(1).argmax(1) == gold).mean().round(3))
    a = D['corr'].mean(axis=(0, 2)); order = list(np.argsort(-a))
    for k in (0, 1, 2, 3, 6, 9, 12):
        seq = seq_rr(order)[:k]
        for c in (0.0, 0.5, 1.0, 2.0):
            acc = []
            for i in range(n):
                v = np.zeros(len(opts))
                for (m, kk) in seq:
                    p = D['pred'][i, m, kk]
                    if p is not None and p in opts: v[opts.index(p)] += 1
                v = v + c * dirp[i].sum(0) + 1e-6 * dirp[i].sum(0)
                acc.append(v.argmax() == gold[i])
            print(f'  k={k} c={c}: {np.mean(acc)*100:.1f}', end='')
        print()
    # agreement of direct answers
    da = dirp.argmax(2); allagree = (da[:, 0] == da[:, 1]) & (da[:, 1] == da[:, 2])
    print('direct all agree frac', allagree.mean().round(3), 'acc when agree', (da[allagree, 0] == gold[allagree]).mean().round(3))
