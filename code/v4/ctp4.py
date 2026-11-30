"""CTP v4 (development after the round-2 post hoc analysis).
Changes against v3 (frozen in code/v3/):
  * multiple choice: the team may stop after EVERY contribution, including each single fast vote. Sequence 'F1': fast
    votes one at a time (best fast agent first, then by development fast accuracy), then slow votes round-robin.
    Separate thresholds for the fast stage (tau_f) and the slow stage (tau_s); tau_f > 1 never stops in the fast stage.
  * features add per-agent "fast vote seen" indicators, the product-of-experts posterior of the fast votes seen so
    far, the strongest single fast confidence, and the fast-agreement count (folding in the cascade and weighted-vote
    insights); the scorer keeps agent identity, so it learns per-agent weights.
  * numeric (GSM8K): v3 trajectories plus a single-agent slow sequence 'SGL' (best agent only, no fast votes).
Everything else (scorer = mean logit of LR and HistGBM, softmax / open-set sigmoid posterior) as in v3."""
import os, sys, json, pickle
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
V3 = os.path.join(ROOT, 'code', 'v3'); sys.path.insert(0, V3)
from ctp import Task, mixed_seq, single_seq, KMAX, _GBM, FEATS
from joint import build
from pipeline import TAUS, TMAX
NF4 = 25   # 22 base features + 3 per-agent slow-vote confidence masses (zero unless lpf=True)

def merge_tasks(a, b):
    t = object.__new__(Task); t.__dict__.update(a.__dict__)
    t.ids = list(a.ids) + list(b.ids); t.n = a.n + b.n; t.gold = list(a.gold) + list(b.gold)
    t.P = np.concatenate([a.P, b.P]); t.T = np.concatenate([a.T, b.T]); t.fast = a.fast + b.fast
    if a.typ == 'num': t.peer = a.peer + b.peer
    if hasattr(a, 'LP'): t.LP = np.concatenate([a.LP, b.LP])
    return t

def fast_order(fm, facc):
    """best fast agent first, then the others by fast accuracy"""
    return [fm] + [m for m in np.argsort(-np.asarray(facc)) if m != fm]

def seq_f1(forder, order):
    return [('f', int(m), 0) for m in forder] + [('s', m, k) for (m, k) in mixed_seq(order)]

def seq_s(order):
    return [('s', m, k) for (m, k) in mixed_seq(order)]

def traj4(task, i, seq, lpf=False):
    """MC trajectory over an arbitrary sequence of fast ('f') and slow ('s') contributions.
    Returns cands, X [S+1, C, NF4], avail [S+1, C], cost [S+1], nfast_seen [S+1]."""
    f = task.fast[i]; cands = sorted(f[0]['direct'].keys()); C = len(cands); ix = {a: j for j, a in enumerate(cands)}
    lp = np.log(np.clip(np.array([[f[m]['direct'][a] for a in cands] for m in range(3)]), 1e-6, 1)).T    # C x 3
    lp = lp - logsumexp(lp, axis=0, keepdims=True)                                                    # normalise per agent
    top = (lp == lp.max(0, keepdims=True)).astype(float)
    S = len(seq); X = np.zeros((S + 1, C, NF4)); cost = np.zeros(S + 1); nfs = np.zeros(S + 1, int)
    seen = np.zeros(3, bool); cnt = np.zeros((C, 3)); cmass = np.zeros((C, 3)); c = 0.0; LPF = lpf
    for s in range(S + 1):
        if s > 0:
            kind, m, k = seq[s - 1]
            if kind == 'f': seen[m] = True; c += f[m]['ntok']
            else:
                p = task.P[i, m, k]; c += task.T[i, m, k]
                if p is not None and p in ix:
                    cnt[ix[p], m] += 1
                    if LPF: cmass[ix[p], m] += np.exp(task.LP[i, m, k])
        cost[s] = c; nfs[s] = seen.sum(); x = X[s]
        x[:, 0:3] = np.where(seen[None, :], np.clip(lp, -10, 0), 0.0)
        x[:, 3:6] = top * seen[None, :]
        x[:, 6:9] = seen[None, :].astype(float)
        x[:, 9:12] = cnt
        tot = cnt.sum(); x[:, 12] = cnt.sum(1) / max(tot, 1.0); x[:, 13] = (cnt > 0).sum(1); x[:, 14] = tot
        x[:, 15] = (cnt.sum(1) == cnt.sum(1).max()) * (tot > 0)
        if seen.any():
            poe = lp[:, seen].sum(1); poe = np.exp(poe - logsumexp(poe)); x[:, 16] = poe; x[:, 17] = poe == poe.max()
            pr = np.exp(lp[:, seen]); x[:, 18] = pr.max(1); x[:, 20] = pr.max()
            x[:, 21] = top[:, seen].sum(1)
        x[:, 19] = seen.sum()
        if LPF: x[:, 22:25] = cmass
    return cands, X, np.ones((S + 1, C), bool), cost, nfs

def traj_v3(task, i, seq, nofast):
    cands, X, av, cost = task.trajectory(i, seq, nofast)
    return cands, X, av, cost, np.full(X.shape[0], 0 if nofast else 3)

def traj_v3c(task, i, seq, nofast):
    """v3 numeric trajectory plus per-agent slow-vote confidence mass (sum of exp(mean token log-prob)) per candidate"""
    cands, X, av, cost = task.trajectory(i, seq, nofast)
    ix = {a: j for j, a in enumerate(cands)}; E = np.zeros((X.shape[0], X.shape[1], 4)); mass = np.zeros((X.shape[1], 3))
    for t in range(1, X.shape[0]):
        m, k = seq[t - 1]; p = task.P[i, m, k]
        if p is not None and p in ix: mass[ix[p], m] += np.exp(task.LP[i, m, k])
        E[t, :, :3] = mass; E[t, :, 3] = mass.sum(1) / max(mass.sum(), 1e-9)
    return cands, np.concatenate([X, E], 2), av, cost, np.full(X.shape[0], 0 if nofast else 3)

def fit(task, idx, trajs, cols=None, leaf=100):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = [], []
    for i, tr in zip(idx, trajs):
        cands, Xi, av = tr[0], tr[1], tr[2]
        lab = np.array([task.correct(i, a) for a in cands], float) if cands else np.zeros(1)
        for t in range(Xi.shape[0]):
            m = av[t]; X.append(Xi[t][m]); y.append(lab[m])
    X = np.concatenate(X); y = np.concatenate(y)
    if cols is not None: X = X[:, cols]
    g = _GBM(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=leaf,
                                            random_state=0).fit(X, y))
    l = LogisticRegression(C=1.0, max_iter=5000).fit(X, y)
    return (g, l, cols)

def score(model, Xfull):
    g, l, cols = model; X = Xfull if cols is None else Xfull[:, cols]
    return 0.5 * (g.decision_function(X) + l.decision_function(X))

def post(model, tr, open_set):
    cands, Xi, av = tr[0], tr[1], tr[2]; T1, C, nf = Xi.shape
    z = score(model, Xi.reshape(-1, nf)).reshape(T1, C)
    if open_set: return np.where(av, 1 / (1 + np.exp(-z)), 0.0)
    z = np.where(av, z, -np.inf)
    with np.errstate(invalid='ignore'):
        p = np.exp(z - z.max(1, keepdims=True)); p = p / p.sum(1, keepdims=True)
    return np.nan_to_num(p)

def summarize(task, idx, trajs, posts):
    """per question and step: top posterior, correctness of the argmax, cumulative cost, fast votes seen."""
    S1 = max(tr[1].shape[0] for tr in trajs); n = len(idx)
    PM = np.zeros((n, S1)); CO = np.zeros((n, S1)); CS = np.zeros((n, S1)); NFS = np.zeros((n, S1), int)
    for r, (i, tr, pz) in enumerate(zip(idx, trajs, posts)):
        cands = tr[0]
        for s in range(pz.shape[0]):
            PM[r, s] = pz[s].max(); a = cands[int(np.argmax(pz[s]))] if cands and pz[s].max() > 0 else None
            CO[r, s] = task.correct(i, a)
        CS[r] = tr[3]; NFS[r] = tr[4]
    return PM, CO, CS, NFS

TAUF = list(TAUS) + [1.01]
V3COLS = FEATS['ext']
V3CCOLS = list(FEATS['ext']) + [20, 21, 22, 23]
COLS22 = list(range(22))
VARIANTS = {'mc': ['F1', 'S', 'V3F', 'V3S', 'F1c', 'Sc'], 'num': ['V3F', 'V3S', 'SGL', 'V3Sc', 'SGLc']}

def variant_trajs(task, var, order, forder):
    """trajectories of one CTP4 sequence variant -> (trajs, nf = fast steps with their own threshold, smin, cols)"""
    idx = range(task.n)
    if var == 'F1': return [traj4(task, i, seq_f1(forder, order)) for i in idx], 3, 1, COLS22
    if var == 'S': return [traj4(task, i, seq_s(order)) for i in idx], 0, 0, COLS22
    if var == 'F1c': return [traj4(task, i, seq_f1(forder, order), True) for i in idx], 3, 1, None
    if var == 'Sc': return [traj4(task, i, seq_s(order), True) for i in idx], 0, 0, None
    if var == 'V3F': return [traj_v3(task, i, mixed_seq(order), False) for i in idx], 0, 0, V3COLS
    if var == 'V3S': return [traj_v3(task, i, mixed_seq(order), True) for i in idx], 0, 0, V3COLS
    if var == 'SGL': return [traj_v3(task, i, single_seq(order[0]), True) for i in idx], 0, 0, V3COLS
    if var == 'V3Sc': return [traj_v3c(task, i, mixed_seq(order), True) for i in idx], 0, 0, V3CCOLS
    if var == 'SGLc': return [traj_v3c(task, i, single_seq(order[0]), True) for i in idx], 0, 0, V3CCOLS
    raise KeyError(var)

def knob_eval(PM, CO, CS, nf, smin, tf, ts_, cap, dec=1.0, return_t=False):
    """stop at the first step s in [smin, nf+cap] whose top posterior reaches tf (fast stage, s < nf) or
    ts_ * dec**(s - nf) (slow stage; dec < 1 lowers the bar as votes accumulate, i.e. gives up on hard questions)"""
    S1 = PM.shape[1]; last = min(nf + cap, S1 - 1)
    thr = np.array([np.inf if s < smin or s > last else (tf if s < nf else ts_ * dec ** (s - nf)) for s in range(S1)])
    hit = PM >= thr[None, :]; hit[:, last] = True
    t = hit.argmax(1); r = np.arange(PM.shape[0])
    return (CO[r, t].astype(bool), CS[r, t].astype(np.float32), t.astype(np.int16)) if return_t else (CO[r, t].astype(bool), CS[r, t].astype(np.float32))

DECAYS = [1.0]   # decaying thresholds (0.97, 0.94, 0.9) were tried in development (cv_f) and dropped

def all_knobs(var, nf):
    return [(var, tf, t_, cap, dec) for tf in (TAUF if nf > 0 else [None]) for t_ in TAUS for cap in TMAX for dec in DECAYS
            if dec == 1.0 or cap >= 4]

def fast_accs(task):
    return [np.mean([task.correct(i, max(task.fast[i][m]['direct'], key=task.fast[i][m]['direct'].get)) for i in range(task.n)])
            for m in range(3)] if task.typ == 'mc' else [0, 0, 0]
