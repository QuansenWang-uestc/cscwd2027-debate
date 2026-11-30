"""Diversity escalation: start with the dev-best model; on within-model disagreement switch to other models."""
import pickle, numpy as np, sys
from collections import defaultdict
from scipy.special import betainc
sys.path.insert(0, 'code/v3')
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
def evalpol(D, policy):
    n = len(D['ids']); P, C, T = D['pred'], D['corr'], D['ng'] + D['npr']
    acc = []; cc = []; tt = []
    for i in range(n):
        hist = []; used = [0, 0, 0]
        while True:
            m = policy(hist)
            if m is None: break
            k = used[m]; used[m] += 1
            hist.append((m, P[i, m, k], C[i, m, k], T[i, m, k]))
            if len(hist) >= 12: break
        c = defaultdict(float); first = {}
        for (m, p, ok, t) in hist:
            if p is not None: c[p] += 1; first.setdefault(p, ok)
        a = max(c.items(), key=lambda x: x[1])[0] if c else None
        acc.append(first.get(a, False)); cc.append(len(hist)); tt.append(sum(h[3] for h in hist))
    return np.mean(acc) * 100, np.mean(cc), np.mean(tt)
def counts(hist):
    c = defaultdict(int)
    for h in hist:
        if h[1] is not None: c[h[1]] += 1
    v = sorted(c.values(), reverse=True) + [0, 0]; return v
def ac_stop(hist, thr):
    v = counts(hist); return len(hist) > 0 and 1 - betainc(v[0] + 1, v[1] + 1, 0.5) > thr
for ds, D in J.items():
    a = D['corr'].mean(axis=(0, 2)); order = [int(x) for x in np.argsort(-a)]; best = order[0]
    print('==', ds)
    for thr in (0.8, 0.9, 0.95):
        single = lambda h, thr=thr: None if ac_stop(h, thr) else best
        rr = lambda h, thr=thr: None if ac_stop(h, thr) else order[len(h) % 3]
        def esc(h, thr=thr):
            if ac_stop(h, thr): return None
            if len(h) < 2: return best
            if len(h) == 2 and h[0][1] == h[1][1]: return best
            return order[len(h) % 3]
        def esc2(h, thr=thr):  # first two from best; then alternate the other two models
            if ac_stop(h, thr): return None
            if len(h) < 2: return best
            return order[1 + (len(h) % 2)]
        for name, pol in (('AC-single', single), ('AC-mixed', rr), ('AC-escalate', esc), ('AC-escalate2', esc2)):
            r = evalpol(D, pol); print(f'thr={thr} {name:13s} acc {r[0]:.1f} calls {r[1]:.2f} tok {r[2]:.0f}')
