"""Frontiers: accuracy vs mean calls / tokens for single-best AC, mixed AC, cross-model consensus stopping."""
import pickle, numpy as np, sys
from collections import defaultdict
from scipy.special import betainc
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
KMAX = 12

def seq_single(D, i, m):
    return [(m, k) for k in range(KMAX)]
def seq_rr(order):
    return [(order[t % 3], t // 3) for t in range(36)]

def run(D, rule, seq, kmax):
    n = len(D['ids']); P = D['pred']; C = D['corr']; NG = D['ng']
    acc = np.zeros(n); calls = np.zeros(n); tok = np.zeros(n)
    for i in range(n):
        votes = defaultdict(float); hist = []
        s = seq if not callable(seq) else seq(i)
        for t in range(kmax):
            m, k = s[t]; p = P[i, m, k]; hist.append((m, p))
            tok[i] += NG[i, m, k]
            if rule(hist, D) or t == kmax - 1:
                break
        calls[i] = len(hist)
        c = defaultdict(float)
        for (m, p) in hist:
            if p is not None: c[p] += 1
        a = max(c.items(), key=lambda x: x[1])[0] if c else None
        # correctness of a
        ok = False
        if a is not None:
            for (m, k) in s[:len(hist)]:
                if P[i, m, k] == a: ok = C[i, m, k]; break
        acc[i] = ok
    return acc, calls, tok

def ac_rule(thr):
    def r(hist, D):
        c = defaultdict(int)
        for m, p in hist:
            if p is not None: c[p] += 1
        v = sorted(c.values(), reverse=True) + [0, 0]
        return 1.0 - betainc(v[0] + 1, v[1] + 1, 0.5) > thr
    return r

def xm_rule(nagree):
    """stop when nagree DISTINCT models have produced the same answer (after first sample of each?)"""
    def r(hist, D):
        by = defaultdict(set)
        for m, p in hist:
            if p is not None: by[p].add(m)
        return max((len(v) for v in by.values()), default=0) >= nagree
    return r

for ds, D in J.items():
    a = D['corr'].mean(axis=(0, 2)); best = int(np.argmax(a)); order = list(np.argsort(-a))
    print('==', ds, 'best', best, 'order', order)
    for thr in (0.5, 0.8, 0.9, 0.95):
        r1 = run(D, ac_rule(thr), [(best, k) for k in range(KMAX)], 12)
        r2 = run(D, ac_rule(thr), seq_rr(order), 12)
        print(f'AC thr={thr}: single acc {r1[0].mean():.3f} calls {r1[1].mean():.2f} tok {r1[2].mean():.0f} | mixed acc {r2[0].mean():.3f} calls {r2[1].mean():.2f} tok {r2[2].mean():.0f}')
    for na in (2, 3):
        r2 = run(D, xm_rule(na), seq_rr(order), 12)
        print(f'XM agree>={na} distinct models: acc {r2[0].mean():.3f} calls {r2[1].mean():.2f} tok {r2[2].mean():.0f}')
