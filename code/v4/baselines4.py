"""Baselines (old + round-2 label-using ones), importable copy of the functions in code/v3/r2/r2_baselines.py
(identical code; r2_baselines.py reproduces the confirmatory per-question outcomes of every old baseline knob)."""
import os, sys
import numpy as np
from collections import defaultdict
from scipy.special import betainc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'v3'))
from ctp import mixed_seq, single_seq, KMAX, _isnum
from pipeline import ACT, TMAX
THETAS = [round(x, 3) for x in np.arange(0.0, 8.01, 0.25)]                     # 33 values, like CTP's tau grid
GAMMAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 0.995, 1.01]
TEMPS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

def canon(p):
    if p is None: return None
    return repr(round(float(p), 6)) if _isnum(p) else p

class Q:
    """Per-task arrays along the team sequence and the single-agent sequence, fast votes, costs."""
    def __init__(self, task, J, order, fm):
        self.t = task; n = self.n = task.n; self.typ = task.typ; self.order = order; self.fm = fm
        self.ms, self.ss = mixed_seq(order), single_seq(order[0])
        self.seq = {}
        for name, seq in (('team', self.ms), ('single', self.ss)):
            P = np.empty((n, KMAX), object); TT = np.zeros((n, KMAX)); OO = np.zeros((n, KMAX)); LP = np.zeros((n, KMAX)); AG = np.zeros((n, KMAX), int)
            for j, (m, k) in enumerate(seq):
                P[:, j] = task.P[:, m, k]; TT[:, j] = task.T[:, m, k]; OO[:, j] = J['ng'][:, m, k]; LP[:, j] = J['lp'][:, m, k]; AG[:, j] = m
            self.seq[name] = dict(P=P, T=TT, O=OO, LP=LP, AG=AG)
        # fast votes
        self.fans = np.empty((n, 3), object); self.fconf = np.zeros((n, 3)); self.ftok = np.zeros((n, 3)); self.fout = np.zeros((n, 3))
        self.fteam_ans = np.empty(n, object); self.fteam_conf = np.zeros(n)
        for i in range(n):
            f = task.fast[i]
            for m in range(3):
                self.ftok[i, m] = f[m]['ntok']
                if self.typ == 'mc':
                    d = f[m]['direct']; a = max(sorted(d), key=lambda o: d[o]); s = sum(d.values())
                    self.fans[i, m] = a; self.fconf[i, m] = d[a] / s if s > 0 else 0; self.fout[i, m] = 1
                else:
                    self.fans[i, m] = canon(f[m]['pred']); self.fconf[i, m] = float(np.exp(f[m]['lp'])) if f[m].get('lp') is not None else 0.0
                    self.fout[i, m] = f[m].get('n_gen', 1)
            if self.typ == 'mc':
                opts = sorted(f[0]['direct'].keys())
                s = np.array([sum(np.log(max(f[m]['direct'][o], 1e-6)) for m in range(3)) for o in opts])
                p = np.exp(s - s.max()); p /= p.sum(); self.fteam_ans[i] = opts[int(np.argmax(s))]; self.fteam_conf[i] = p.max()
            else:
                a, _ = plural(list(self.fans[i]))
                self.fteam_ans[i] = a
                self.fteam_conf[i] = np.mean([(self.fans[i, m] == a and a is not None) * self.fconf[i, m] for m in range(3)])
        self.fcorr = np.array([[task.correct(i, self.fans[i, m]) for m in range(3)] for i in range(n)], float)
        self.fteam_corr = np.array([task.correct(i, self.fteam_ans[i]) for i in range(n)], float)
        self.nopt = np.array([len(task.fast[i][0]['direct']) if self.typ == 'mc' else 0 for i in range(n)])
        self._corr_cache = {}

    def corr(self, i, a):
        k = (i, a)
        if k not in self._corr_cache: self._corr_cache[k] = self.t.correct(i, a)
        return self._corr_cache[k]

def plural(preds, w=None):
    c = defaultdict(float); first = {}
    for j, p in enumerate(preds):
        if p is not None: c[p] += 1.0 if w is None else w[j]; first.setdefault(p, j)
    if not c: return None, [0, 0]
    v = sorted(c.values(), reverse=True) + [0, 0]
    return max(c, key=lambda a: (c[a], -first[a])), v

def vote_traj(q, name):
    """per question: plurality answer, its correctness, top-2 counts after t=1..12 votes of the sequence."""
    S = q.seq[name]; n = q.n
    ans = np.empty((n, KMAX), object); cor = np.zeros((n, KMAX)); v0 = np.zeros((n, KMAX)); v1 = np.zeros((n, KMAX)); last_eq = {}
    for i in range(n):
        for t in range(KMAX):
            a, v = plural(list(S['P'][i, :t + 1])); ans[i, t] = a; cor[i, t] = q.corr(i, a); v0[i, t] = v[0]; v1[i, t] = v[1]
    return dict(ans=ans, cor=cor, v0=v0, v1=v1)

def pack(acc, tot, out, calls, lat):
    return (np.asarray(acc, float), np.asarray(tot, float), np.asarray(out, float), np.asarray(calls, float), np.asarray(lat, float))

def sc_like(q, VT, name, kind, knob, pre_tot=None, pre_out=None, pre_lat=None, pre_calls=0):
    """SC@k (parallel), AC / ESC (sequential) on a sequence; optional fixed pre-cost (fast stage)."""
    S = q.seq[name]; n = q.n; t_stop = np.full(n, KMAX - 1)
    if kind == 'sc': t_stop[:] = knob - 1
    elif kind == 'ac':
        st = 1.0 - betainc(VT['v0'] + 1, VT['v1'] + 1, 0.5); hit = st > knob
        t_stop = np.where(hit.any(1), hit.argmax(1), KMAX - 1)
    elif kind == 'esc':
        P = S['P']; hit = np.zeros((n, KMAX), bool)
        for t in range(KMAX):
            if (t + 1) % knob == 0:
                blk = P[:, t + 1 - knob:t + 1]
                hit[:, t] = np.array([blk[i, -1] is not None and all(x == blk[i, -1] for x in blk[i]) for i in range(n)])
        t_stop = np.where(hit.any(1), hit.argmax(1), KMAX - 1)
    idx = np.arange(n)
    acc = VT['cor'][idx, t_stop]
    ctot = np.cumsum(S['T'], 1)[idx, t_stop]; cout = np.cumsum(S['O'], 1)[idx, t_stop]
    if kind == 'sc': lat = np.array([S['O'][i, :t_stop[i] + 1].max() for i in range(n)])       # k samples in parallel
    else: lat = cout.copy()                                                                    # sequential
    calls = t_stop + 1.0
    if pre_tot is not None: ctot = ctot + pre_tot; cout = cout + pre_out; lat = lat + pre_lat; calls = calls + pre_calls
    return pack(acc, ctot, cout, calls, lat)

def old_baselines(q, VTt, VTs):
    R = {}
    for k in range(1, KMAX + 1):
        R[('SC-single', k)] = sc_like(q, VTs, 'single', 'sc', k); R[('SC-team', k)] = sc_like(q, VTt, 'team', 'sc', k)
    for thr in ACT:
        R[('AC-single', thr)] = sc_like(q, VTs, 'single', 'ac', thr); R[('AC-team', thr)] = sc_like(q, VTt, 'team', 'ac', thr)
    for w in (2, 3, 4):
        R[('ESC-single', w)] = sc_like(q, VTs, 'single', 'esc', w); R[('ESC-team', w)] = sc_like(q, VTt, 'team', 'esc', w)
    fm = q.fm; n = q.n
    R[('Fast-best', 0)] = pack(q.fcorr[:, fm], q.ftok[:, fm], q.fout[:, fm], np.ones(n), q.fout[:, fm])
    R[('Fast-team', 0)] = pack(q.fteam_corr, q.ftok.sum(1), q.fout.sum(1), np.full(n, 3.0), q.fout.max(1))
    unan = np.array([q.fans[i, 0] is not None and q.fans[i, 0] == q.fans[i, 1] == q.fans[i, 2] for i in range(n)])
    for thr in ACT:
        a, c, o, cl, l = sc_like(q, VTt, 'team', 'ac', thr, q.ftok.sum(1), q.fout.sum(1), q.fout.max(1), 3)
        R[('Gate-AC', thr)] = pack(np.where(unan, q.fcorr[:, 0], a), np.where(unan, q.ftok.sum(1), c), np.where(unan, q.fout.sum(1), o),
                                   np.where(unan, 3, cl), np.where(unan, q.fout.max(1), l))
    return R, unan

def new_baselines(q, VTt, unan, wts):
    R = {}; n = q.n; S = q.seq['team']
    # ---- WV: weighted vote with margin stopping
    ws, wf = wts
    for mode in ('fast', 'slow'):
        marg = np.full((n, KMAX + 1), -np.inf); cor = np.zeros((n, KMAX + 1))
        for i in range(n):
            sc = defaultdict(float); first = {}
            if mode == 'fast':
                for m in range(3):
                    a = q.fans[i, m]
                    if a is not None: sc[a] += wf[m] + (np.log(q.nopt[i] - 1) if q.typ == 'mc' else 0.0); first.setdefault(a, -3 + m)
            for t in range(KMAX + 1):
                if t > 0:
                    a = S['P'][i, t - 1]; m = S['AG'][i, t - 1]
                    if a is not None: sc[a] += ws[m] + (np.log(q.nopt[i] - 1) if q.typ == 'mc' else 0.0); first.setdefault(a, t)
                if sc:
                    v = sorted(sc.values(), reverse=True) + [0.0]
                    top = max(sc, key=lambda x: (sc[x], -first[x])); marg[i, t] = v[0] - max(v[1], 0.0); cor[i, t] = q.corr(i, top)
        pre_t = q.ftok.sum(1) if mode == 'fast' else np.zeros(n); pre_o = q.fout.sum(1) if mode == 'fast' else np.zeros(n)
        pre_l = q.fout.max(1) if mode == 'fast' else np.zeros(n)
        ctot = np.concatenate([np.zeros((n, 1)), np.cumsum(S['T'], 1)], 1) + pre_t[:, None]
        cout = np.concatenate([np.zeros((n, 1)), np.cumsum(S['O'], 1)], 1) + pre_o[:, None]
        clat = np.concatenate([np.zeros((n, 1)), np.cumsum(S['O'], 1)], 1) + pre_l[:, None]
        for th in THETAS:
            hit = marg >= th
            for cap in TMAX:
                h = hit[:, :cap + 1]; ts = np.where(h.any(1), h.argmax(1), cap); idx = np.arange(n)
                R[('WV', (mode, th, cap))] = pack(cor[idx, ts], ctot[idx, ts], cout[idx, ts], ts + (3 if mode == 'fast' else 0), clat[idx, ts])
    # ---- stage-2 rules (team SC / AC) reused by FCC and Gate+
    stage2 = {('sc', k): sc_like(q, VTt, 'team', 'sc', k) for k in range(1, KMAX + 1)}
    stage2.update({('ac', thr): sc_like(q, VTt, 'team', 'ac', thr) for thr in ACT})
    for (rule, par), (a2, t2, o2, c2, l2) in stage2.items():
        R[('FCC', ('off', 0, rule, par))] = (a2, t2, o2, c2, l2)
        R[('Gate+', ('off', rule, par))] = (a2, t2, o2, c2, l2)
        for src in ('team', 'best'):
            if src == 'team': conf, fa, ft, fo, fl, fc = q.fteam_conf, q.fteam_corr, q.ftok.sum(1), q.fout.sum(1), q.fout.max(1), 3
            else: conf, fa, ft, fo, fl, fc = q.fconf[:, q.fm], q.fcorr[:, q.fm], q.ftok[:, q.fm], q.fout[:, q.fm], q.fout[:, q.fm], 1
            for g in GAMMAS:
                s = conf >= g
                R[('FCC', (src, g, rule, par))] = pack(np.where(s, fa, a2), np.where(s, ft, ft + t2), np.where(s, fo, fo + o2),
                                                      np.where(s, fc, fc + c2), np.where(s, fl, fl + l2))
        maj_ans = [plural(list(q.fans[i]))for i in range(n)]
        maj = np.array([v[0] >= 2 for a, v in maj_ans]); majc = np.array([q.corr(i, maj_ans[i][0]) for i in range(n)], float)
        ft, fo, fl = q.ftok.sum(1), q.fout.sum(1), q.fout.max(1)
        for gate, s, fa in (('unan', unan, q.fcorr[:, 0]), ('maj', maj, majc)):
            R[('Gate+', (gate, rule, par))] = pack(np.where(s, fa, a2), np.where(s, ft, ft + t2), np.where(s, fo, fo + o2),
                                                  np.where(s, 3, 3 + c2), np.where(s, fl, fl + l2))
    # ---- CISC: confidence-weighted team SC
    for T in TEMPS:
        acc = np.zeros((n, KMAX))
        for i in range(n):
            w = np.exp(S['LP'][i] / T)
            for t in range(KMAX):
                a, _ = plural(list(S['P'][i, :t + 1]), w[:t + 1]); acc[i, t] = q.corr(i, a)
        for k in range(1, KMAX + 1):
            a2, t2, o2, c2, l2 = stage2[('sc', k)]
            R[('CISC', (k, T))] = pack(acc[:, k - 1], t2, o2, c2, l2)
    return R


def weights(Jdev, qdev):
    lo = lambda p: float(np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99))))
    return [lo(Jdev['corr'][:, m, :].mean()) for m in range(3)], [lo(qdev.fcorr[:, m].mean()) for m in range(3)]

def all_baselines(q, wts):
    VTt, VTs = vote_traj(q, 'team'), vote_traj(q, 'single')
    R, unan = old_baselines(q, VTt, VTs); R.update(new_baselines(q, VTt, unan, wts)); return R
