"""Headroom of learned answer selection on a mixed team (cross-fitted logistic candidate scorer)."""
import pickle, numpy as np, sys
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, 'code/v3')
from lib3 import seq_rr
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
def cands(D, i, seq):
    P, C, LP = D['pred'], D['corr'], D['lp']
    by = defaultdict(list)
    for (m, k) in seq:
        p = P[i, m, k]
        if p is not None: by[p].append((m, LP[i, m, k], C[i, m, k]))
    nm = np.bincount([m for m, k in seq], minlength=3).astype(float)
    out = []
    tot = len(seq)
    for a, L in by.items():
        f = []
        cnt = np.zeros(3); lps = np.zeros(3)
        for (m, lp, c) in L: cnt[m] += 1; lps[m] += lp
        frac = cnt / np.maximum(nm, 1)
        f += list(frac) + list((cnt > 0).astype(float)) + list(np.where(cnt > 0, lps / np.maximum(cnt, 1), 0))
        f += [len(L) / tot, (cnt > 0).sum()]
        out.append((a, np.array(f), L[0][2]))
    return out
rng = np.random.default_rng(0)
for ds, D in J.items():
    n = len(D['ids']); a = D['corr'].mean(axis=(0, 2)); order = list(np.argsort(-a))
    for k in (3, 6, 9, 12, 36):
        seq = seq_rr(order)[:k]
        C_ = [cands(D, i, seq) for i in range(n)]
        plural = np.mean([max(c, key=lambda x: x[1][9])[2] if c else 0 for c in C_])
        folds = rng.permutation(n) % 5; accs = []
        for f in range(5):
            tr = [i for i in range(n) if folds[i] != f]; te = [i for i in range(n) if folds[i] == f]
            X = np.array([x[1] for i in tr for x in C_[i]]); y = np.array([x[2] for i in tr for x in C_[i]])
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
            for i in te:
                if not C_[i]: accs.append(0); continue
                s = clf.decision_function(np.array([x[1] for x in C_[i]]))
                accs.append(C_[i][int(np.argmax(s))][2])
        orc = np.mean([any(x[2] for x in c) for c in C_])
        print(f'{ds} k={k:2d} plurality {plural*100:.1f} learned {np.mean(accs)*100:.1f} oracle {orc*100:.1f}')
