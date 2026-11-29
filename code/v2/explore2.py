"""Exploration (development data only): learned per-answer scorer at fixed k, 5-fold cross-fitted within setting
and pooled-across-settings variants."""
import sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from devdata import *

class LogisticRegression:
    """Small L2-regularised logistic regression (Newton steps) on standardised features; no sklearn in the venv."""
    def __init__(self, C=1.0, max_iter=50):
        self.C, self.it = C, max_iter
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd]); y = y.astype(float)
        w = np.zeros(Z.shape[1]); lam = 1.0 / self.C; R = np.eye(len(w)) * lam; R[0, 0] = 0
        for _ in range(self.it):
            p = 1 / (1 + np.exp(-Z @ w)); g = Z.T @ (p - y) + R @ w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + R
            step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-8: break
        self.w = w; return self
    def decision_function(self, X):
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd]) @ self.w

def feats(D, i, k, med_ng):
    P = D.pred[i][:k]
    groups = defaultdict(list)
    for j, p in enumerate(P):
        if p is not None: groups[p].append(j)
    if not groups: return [], []
    nd = len(groups); out, ans = [], []
    order = sorted(groups, key=lambda a: (-len(groups[a]), groups[a][0]))
    for rank, a in enumerate(order):
        J = np.array(groups[a]); c = len(J)
        lp = D.lp[i, J]; ng = D.ng[i, J] / med_ng
        others = np.array([j for j in range(k) if j not in set(J)])
        f = [c / k, c, float(rank == 0), float(rank == 1), nd / k, lp.mean(), lp.max(),
             (lp.mean() - D.lp[i, :k].mean()), ng.mean(), ng.min(), D.trunc[i, J].mean(), float(0 in J),
             (len(groups[order[0]]) - c) / k]
        out.append(f); ans.append(a)
    return out, ans

def run(models=MODELS, k_list=(3, 4, 6, 12)):
    allres = defaultdict(list)
    data = {(m, ds): load(m, ds) for m in models for ds in DATASETS}
    for k in k_list:
        # build per-setting design matrices
        per = {}
        for key, D in data.items():
            med = np.median(D.ng)
            X, y, q, A = [], [], [], []
            for i in range(D.n):
                f, ans = feats(D, i, k, med)
                for ff, a in zip(f, ans):
                    X.append(ff); y.append(is_correct(a, D.gold[i], D.typ)); q.append(i); A.append(a)
            per[key] = (np.array(X), np.array(y), np.array(q), A, D)
        for mode in ['within', 'pooled_lodo']:
            accs = []
            for key, (X, y, q, A, D) in per.items():
                score = np.zeros(len(y))
                if mode == 'within':
                    fold = np.random.default_rng(0).permutation(D.n) % 5
                    for f in range(5):
                        tr = fold[q] != f; te = ~tr
                        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
                        score[te] = clf.decision_function(X[te])
                else:   # train on the other 8 settings (leave-one-setting-out)
                    Xo = np.vstack([per[o][0] for o in per if o != key]); yo = np.concatenate([per[o][1] for o in per if o != key])
                    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xo, yo); score = clf.decision_function(X)
                best = {}
                for s, qi, yy in zip(score, q, y):
                    if qi not in best or s > best[qi][0]: best[qi] = (s, yy)
                acc = np.mean([best[i][1] if i in best else False for i in range(D.n)])
                plur = np.mean([y[(q == i)][0] if (q == i).any() else False for i in range(D.n)])  # rank-0 = plurality
                accs.append((acc, plur))
            a = np.array(accs) * 100
            print(f'k={k} {mode}: learned {a[:,0].mean():.2f} plurality {a[:,1].mean():.2f} diff {a[:,0].mean()-a[:,1].mean():+.2f} per-setting', np.round(a[:,0]-a[:,1], 1), flush=True)

run()
