"""Exploration (development data only): learned aggregation over the debate transcript (peer-review signals)
at 6 calls (rounds 0-1) and 9 calls (rounds 0-2), vs plurality of 6/9 independent votes and transcript vote."""
import sys, os
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(__file__))
from devdata import *
from explore2 import LogisticRegression

def dfeats(rec, R, typ):
    rd = rec['rounds']
    P = [[s['pred'] for s in rd[t]] for t in range(R + 1)]
    LP = [[(s['mean_lp'] if s['mean_lp'] is not None else -5) for s in rd[t]] for t in range(R + 1)]
    cands = sorted({p for t in range(R + 1) for p in P[t] if p is not None}, key=str)
    out, ans = [], []
    pool = Counter(p for t in range(R + 1) for p in P[t] if p is not None)
    top = max(pool.values()) if pool else 0
    for a in cands:
        c0 = sum(p == a for p in P[0]); cl = sum(p == a for p in P[R])
        kept = sum(1 for t in range(1, R + 1) for j in range(3) if P[t - 1][j] == a and P[t][j] == a)
        gained = sum(1 for t in range(1, R + 1) for j in range(3) if P[t - 1][j] != a and P[t][j] == a)
        lost = sum(1 for t in range(1, R + 1) for j in range(3) if P[t - 1][j] == a and P[t][j] != a)
        lp = np.mean([LP[t][j] for t in range(R + 1) for j in range(3) if P[t][j] == a])
        out.append([c0, cl, pool[a], float(pool[a] == top), kept, gained, lost, lp, len(cands)]); ans.append(a)
    return out, ans

def evaluate(R):
    per = {}
    for m in MODELS:
        for ds in DATASETS:
            D = load(m, ds); X, y, q = [], [], []
            for i, rec in enumerate(D.recs):
                f, ans = dfeats(rec, R, D.typ)
                for ff, a in zip(f, ans):
                    X.append(ff); y.append(is_correct(a, D.gold[i], D.typ)); q.append(i)
            per[(m, ds)] = (np.array(X, float), np.array(y), np.array(q), D)
    res = []
    for key, (X, y, q, D) in per.items():
        Xo = np.vstack([per[o][0] for o in per if o != key]); yo = np.concatenate([per[o][1] for o in per if o != key])
        clf = LogisticRegression(C=1.0).fit(Xo, yo); sc = clf.decision_function(X)
        fold = np.random.default_rng(0).permutation(D.n) % 5; sw = np.zeros(len(y))
        for f in range(5):
            tr = fold[q] != f
            sw[~tr] = LogisticRegression(C=1.0).fit(X[tr], y[tr]).decision_function(X[~tr])
        def pick(score):
            best = {}
            for s, qi, yy in zip(score, q, y):
                if qi not in best or s > best[qi][0]: best[qi] = (s, yy)
            return np.mean([best[i][1] if i in best else False for i in range(D.n)])
        k = 3 * (R + 1)
        vote = np.mean([is_correct(Counter([p for p in D.pred[i][:k] if p is not None]).most_common(1)[0][0] if any(p is not None for p in D.pred[i][:k]) else None, D.gold[i], D.typ) for i in range(D.n)])
        tv = pick(X[:, 2] + 1e-3 * X[:, 1])   # transcript vote (ties by last round)
        res.append([pick(sc), pick(sw), tv, vote])
    a = np.array(res) * 100
    print(f'R={R} ({3*(R+1)} calls): learned-lodo {a[:,0].mean():.2f} learned-within {a[:,1].mean():.2f} transcript-vote {a[:,2].mean():.2f} independent-vote {a[:,3].mean():.2f}')
    print('   per setting lodo - vote:', np.round(a[:, 0] - a[:, 3], 1))

for R in [1, 2]:
    evaluate(R)
