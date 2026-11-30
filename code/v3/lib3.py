"""v3 rules on the joint cache. A 'state' is the list of (model, answer, lp) seen so far."""
import numpy as np
from collections import defaultdict
from scipy.special import betainc

def plural(hist, w=None):
    c = defaultdict(float)
    for (m, p, lp) in hist:
        if p is not None: c[p] += 1.0 if w is None else w[m]
    if not c: return None, c
    return max(c.items(), key=lambda x: x[1])[0], c

def rule_ac(thr):
    def r(hist):
        _, c = plural(hist)
        v = sorted(c.values(), reverse=True) + [0, 0]
        return 1.0 - betainc(v[0] + 1, v[1] + 1, 0.5) > thr
    return r

def rule_fixed(k):
    return lambda hist: len(hist) >= k

def rule_esc(w):
    def r(hist):
        t = len(hist)
        if t % w: return False
        win = [p for (_, p, _) in hist[t - w:]]
        return win[0] is not None and all(p == win[0] for p in win)
    return r

def xscore(hist, w, rho):
    """cross-model evidence: first vote of model m for answer a counts w[m], repeats count rho*w[m]."""
    seen = set(); s = defaultdict(float)
    for (m, p, lp) in hist:
        if p is None: continue
        if (m, p) in seen: s[p] += rho * w[m]
        else: s[p] += w[m]; seen.add((m, p))
    return s

def rule_xm(tau, w, rho):
    def r(hist):
        s = xscore(hist, w, rho)
        v = sorted(s.values(), reverse=True) + [0, 0]
        return v[0] - v[1] >= tau
    return r

def answer_plural(hist):
    return plural(hist)[0]

def answer_x(w, rho):
    def f(hist):
        s = xscore(hist, w, rho)
        return max(s.items(), key=lambda x: x[1])[0] if s else None
    return f

def run(D, idx, seq, rule, answer=answer_plural, kmax=12):
    """seq: list of (model, sample) in call order (same for every question)."""
    P, C, NG, LP = D['pred'], D['corr'], D['ng'], D['lp']
    acc = np.zeros(len(idx)); calls = np.zeros(len(idx)); tok = np.zeros(len(idx))
    for ii, i in enumerate(idx):
        hist = []
        for t in range(kmax):
            m, k = seq[t]; hist.append((m, P[i, m, k], LP[i, m, k])); tok[ii] += NG[i, m, k]
            if rule(hist): break
        a = answer(hist); calls[ii] = len(hist)
        ok = False
        if a is not None:
            for (m, k) in seq[:len(hist)]:
                if P[i, m, k] == a: ok = C[i, m, k]; break
        acc[ii] = ok
    return acc, calls, tok

def seq_single(m, kmax=12):
    return [(m, k) for k in range(kmax)]

def seq_rr(order, kmax=36):
    return [(order[t % len(order)], t // len(order)) for t in range(kmax)]
