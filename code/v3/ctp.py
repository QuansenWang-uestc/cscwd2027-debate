"""v3 method and baselines on a heterogeneous team (3 small LLMs), "generate once, evaluate many".
Calibrated Team Posterior (CTP): every agent first casts a FAST vote (direct answer, no reasoning); then agents add SLOW
votes (chain-of-thought samples) in a fixed round-robin order. After each contribution a logistic candidate scorer,
fitted once per task on development data, turns the cross-agent evidence into a posterior over candidate answers;
the team stops as soon as the top posterior reaches tau and answers its argmax.
Cost = total tokens (prompt + generated) of every call, including fast votes and peer scoring calls."""
import os, sys, glob, gzip, json, pickle
import numpy as np
from collections import defaultdict
from scipy.special import betainc, logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from joint import MODELS, build
FAST_H = 'b0d2d1b0'   # placeholder, resolved by glob below
KMAX = 12
NF = 20
FEATS = {'base': list(range(13)), 'ext': list(range(20))}

def _load_fast(dirs, ds, split, mode):
    out = {}
    for m in MODELS:
        d = {}
        for D in dirs:
            for f in glob.glob(os.path.join(D, f'{m}__{ds}__{split}__{mode}-*.jsonl.gz')):
                with gzip.open(f, 'rt') as fh:
                    for r in map(json.loads, fh): d[r['id']] = r
        out[m] = d
    return out

class Task:
    """All signals of one task (benchmark) over a set of questions, as dense arrays."""
    def __init__(self, J, fast_dirs, splits, order=None, labels=None):
        self.ds = J['ds']; self.typ = J['typ']; self.ids = J['ids']; n = self.n = len(self.ids)
        self.gold = J['gold'] if labels is None else [labels[i] for i in self.ids]
        P, NG, NP = J['pred'], J['ng'], J['npr']
        self.P = P; self.T = NG + NP
        fd = {sp: _load_fast(fast_dirs, self.ds, sp, 'direct') for sp in splits}
        self.fast = [fd[sp][m][q] for q, sp in zip(self.ids, J['split']) for m in MODELS]
        self.fast = [self.fast[3 * i:3 * i + 3] for i in range(n)]
        if self.typ == 'num' and os.environ.get('CTP_NOPEER'):      # exploration only: no peer scores
            self.peer = [[{} for m in MODELS] for q in self.ids]
        elif self.typ == 'num':
            fs = {sp: _load_fast(fast_dirs, self.ds, sp, 'score') for sp in splits}
            self.peer = [[fs[sp][m][q]['cand'] for m in MODELS] for q, sp in zip(self.ids, J['split'])]
        self.order = order

    def correct(self, i, a):
        if a is None: return False
        g = self.gold[i]
        if self.typ == 'num':
            try: return abs(float(a) - float(g)) < 1e-6
            except (TypeError, ValueError): return False
        return a == g

    # ---------- per-question evidence trajectories ----------
    def trajectory(self, i, seq, nofast=False):
        """Features for every step t = 0..len(seq) (t = number of slow votes) and the cumulative cost.
        Returns cands (list), X [T+1, C, NF], cost [T+1]. Candidates: MC -> all options; num -> all answers that
        appear in fast or slow votes up to the last step (features of not-yet-seen candidates are masked)."""
        fast = self.fast[i]
        if self.typ == 'mc':
            cands = sorted(fast[0]['direct'].keys())
        else:
            cands = []
            for m in (range(3) if not nofast else []):
                p = fast[m]['pred']
                if p is not None: p = repr(round(float(p), 6)) if _isnum(p) else p
                fast[m]['_c'] = p
                if p is not None and p not in cands: cands.append(p)
            for m in range(3): fast[m].setdefault('_c', None)
            for (m, k) in seq:
                p = self.P[i, m, k]
                if p is not None and p not in cands: cands.append(p)
        C = len(cands); idx = {a: j for j, a in enumerate(cands)}
        X = np.zeros((len(seq) + 1, max(C, 1), NF)); avail = np.zeros((len(seq) + 1, max(C, 1)), bool)
        cost = np.zeros(len(seq) + 1)
        c0 = 0.0 if nofast else sum(f['ntok'] for f in fast)
        seen = np.zeros(max(C, 1), bool); cnt = np.zeros((max(C, 1), 3))
        if self.typ == 'mc':
            fs = np.log(np.clip(np.array([[f['direct'][a] for a in cands] for f in fast]).T, 1e-6, 1))   # C x 3
            fa = np.array([[cands[int(np.argmax([f['direct'][a] for a in cands]))] == a for f in fast] for a in cands], float)
            seen[:] = True
            if nofast: fs = np.zeros_like(fs); fa = np.zeros_like(fa)
        else:
            peer = self.peer[i]
            raw = np.full((max(C, 1), 3), -50.0); ptok = np.zeros((max(C, 1), 3))
            for j, a in enumerate(cands):
                for m in range(3):
                    s = _peer_get(peer[m], a)
                    if s is not None: raw[j, m] = max(s['lp'], -50.0); ptok[j, m] = s['ntok']
            fa = np.array([[fast[m]['_c'] == a for m in range(3)] for a in cands], float).reshape(max(C, 1), 3) if C else np.zeros((1, 3))
            if nofast: fa = np.zeros_like(fa); ptok = np.zeros_like(ptok); raw[:] = 0.0
            for j, a in enumerate(cands):
                if fa[j].any(): seen[j] = True; c0 += ptok[j].sum()
        for t in range(len(seq) + 1):
            if t > 0:
                m, k = seq[t - 1]; p = self.P[i, m, k]; c0 += self.T[i, m, k]
                if p is not None:
                    j = idx[p]; cnt[j, m] += 1
                    if not seen[j]:
                        seen[j] = True
                        if self.typ == 'num': c0 += ptok[j].sum()
            cost[t] = c0
            if C == 0: continue
            if self.typ == 'mc':
                f0 = fs
            else:
                f0 = np.where(seen[:, None], raw, -50.0)
                f0 = f0 - logsumexp(np.where(seen[:, None], raw, -np.inf), axis=0, keepdims=True) if seen.any() else f0
                f0 = np.where(seen[:, None], f0, -10.0)
            tot = max(cnt.sum(), 1.0)
            X[t, :, 0:3] = np.clip(f0, -10, 0)
            X[t, :, 3:6] = fa
            X[t, :, 6:9] = cnt
            X[t, :, 9] = cnt.sum(1) / tot
            X[t, :, 10] = (cnt > 0).sum(1)
            X[t, :, 11] = t
            X[t, :, 12] = (cnt.sum(1) == cnt.sum(1).max()) * (t > 0)
            pr = np.exp(X[t, :, 0:3])
            X[t, :, 13:16] = pr
            X[t, :, 16:19] = np.where(seen[:, None], pr, 0).max(0)[None, :]
            tf = np.where(seen, X[t, :, 0:3].sum(1), -np.inf)
            X[t, :, 19] = (tf == tf.max())
            if nofast: X[t, :, 0:6] = 0; X[t, :, 13:20] = 0
            avail[t] = seen
        return cands, X, avail, cost

def _cols():
    return FEATS[os.environ.get('CTP_FEAT', 'base')]

def _isnum(p):
    try: float(p); return True
    except (TypeError, ValueError): return False

def _peer_get(d, a):
    if a in d: return d[a]
    for k, v in d.items():
        if _isnum(k) and _isnum(a) and abs(float(k) - float(a)) < 1e-6: return v
    return None

def mixed_seq(order, kmax=KMAX):
    return [(order[t % 3], t // 3) for t in range(kmax)]

def single_seq(m, kmax=KMAX):
    return [(m, k) for k in range(kmax)]

# ---------- CTP ----------
def build_traj(task, idx, seq, nofast=False):
    return [task.trajectory(i, seq, nofast) for i in idx]

def fit_scorer(task, idx, trajs, clf=None, feat=None, leaf=None):
    clf = clf or os.environ.get('CTP_CLF', 'lr'); feat = feat or os.environ.get('CTP_FEAT', 'base')
    leaf = leaf or int(os.environ.get('CTP_LEAF', 40)); cols = FEATS[feat]
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for i, (cands, Xi, av, cost) in zip(idx, trajs):
        lab = np.array([task.correct(i, a) for a in cands], float) if cands else np.zeros(1)
        for t in range(Xi.shape[0]):
            m = av[t]
            X.append(Xi[t][m][:, cols]); y.append(lab[m])
    X = np.concatenate(X); y = np.concatenate(y)
    if clf == 'avg':
        from sklearn.ensemble import HistGradientBoostingClassifier
        g = _GBM(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                 min_samples_leaf=leaf, random_state=0).fit(X, y))
        l = LogisticRegression(C=1.0, max_iter=5000).fit(X, y)
        return _Avg([g, l], cols)
    if clf == 'gbm':
        from sklearn.ensemble import HistGradientBoostingClassifier
        return _Wrap(_GBM(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                   min_samples_leaf=leaf, random_state=0).fit(X, y)), cols)
    return _Wrap(LogisticRegression(C=1.0, max_iter=5000).fit(X, y), cols)

class _Wrap:
    """scorer on the full feature matrix (selects its columns)."""
    def __init__(self, m, cols): self.m = m; self.cols = cols
    def score(self, Xfull): return self.m.decision_function(Xfull[:, self.cols])

class _Avg:
    def __init__(self, ms, cols): self.ms = ms; self.cols = cols
    def score(self, Xfull): return np.mean([m.decision_function(Xfull[:, self.cols]) for m in self.ms], axis=0)

class _GBM:
    def __init__(self, m): self.m = m
    def decision_function(self, X):
        p = np.clip(self.m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def posteriors(clf, trajs, open_set=False):
    """Team posterior over the candidates seen so far.
    Closed answer set (multiple choice: exactly one option is correct) -> softmax over the options.
    Open answer set (numeric: the correct answer may not have been seen yet) -> each candidate keeps its own
    calibrated probability sigmoid(g), so the unseen-answer mass is 1 - sum (never forced to zero)."""
    out = []
    for (cands, Xi, av, cost) in trajs:
        T1, C, _ = Xi.shape
        z = clf.score(Xi.reshape(-1, NF)).reshape(T1, C)
        if open_set:
            pz = np.where(av, 1.0 / (1.0 + np.exp(-z)), 0.0)
        else:
            z = np.where(av, z, -np.inf)
            with np.errstate(invalid='ignore'):
                pz = np.exp(z - np.max(z, axis=1, keepdims=True)); pz = pz / pz.sum(1, keepdims=True)
            pz = np.nan_to_num(pz)
        out.append(pz)
    return out

def run_ctp(task, idx, trajs, posts, tau, tmax=KMAX):
    acc = np.zeros(len(idx)); cost = np.zeros(len(idx)); calls = np.zeros(len(idx))
    for ii, (i, (cands, Xi, av, cst), pz) in enumerate(zip(idx, trajs, posts)):
        t = 0
        for t in range(min(tmax, Xi.shape[0] - 1) + 1):
            if pz[t].max() >= tau: break
        a = cands[int(np.argmax(pz[t]))] if cands and pz[t].max() > 0 else None
        acc[ii] = task.correct(i, a); cost[ii] = cst[t]; calls[ii] = t + (3 if cst[0] > 0 else 0)
    return acc, cost, calls

# ---------- baselines ----------
def _plural(preds):
    c = defaultdict(int); first = {}
    for j, p in enumerate(preds):
        if p is not None: c[p] += 1; first.setdefault(p, j)
    if not c: return None, [0, 0]
    v = sorted(c.values(), reverse=True) + [0, 0]
    best = max(c, key=lambda a: (c[a], -first[a]))
    return best, v

def run_vote(task, idx, seq, rule, knob, kmax=KMAX):
    """rule in {'sc','ac','esc'} on the given CoT sequence."""
    acc = np.zeros(len(idx)); cost = np.zeros(len(idx)); calls = np.zeros(len(idx))
    for ii, i in enumerate(idx):
        preds = []; c = 0.0
        for t in range(kmax):
            m, k = seq[t]; preds.append(task.P[i, m, k]); c += task.T[i, m, k]
            a, v = _plural(preds); n = len(preds)
            if rule == 'sc' and n >= knob: break
            if rule == 'ac' and 1.0 - betainc(v[0] + 1, v[1] + 1, 0.5) > knob: break
            if rule == 'esc' and n % knob == 0 and preds[-1] is not None and all(p == preds[-1] for p in preds[-knob:]): break
        a, _ = _plural(preds)
        acc[ii] = task.correct(i, a); cost[ii] = c; calls[ii] = len(preds)
    return acc, cost, calls

def fast_answer(task, i, members):
    """Team fast vote: MC -> argmax of summed log-probs; num -> plurality of direct answers (ties: member order)."""
    f = task.fast[i]
    if task.typ == 'mc':
        opts = sorted(f[0]['direct'].keys())
        s = [sum(np.log(max(f[m]['direct'][a], 1e-6)) for m in members) for a in opts]
        return opts[int(np.argmax(s))]
    preds = [f[m]['pred'] for m in members]
    preds = [repr(round(float(p), 6)) if _isnum(p) else p for p in preds]
    return _plural(preds)[0]

def run_fast(task, idx, members):
    acc = np.array([task.correct(i, fast_answer(task, i, members)) for i in idx], float)
    cost = np.array([sum(task.fast[i][m]['ntok'] for m in members) for i in idx], float)
    return acc, cost, np.full(len(idx), float(len(members)))

def run_gate(task, idx, seq, thr, kmax=KMAX):
    """Escalate-on-disagreement: all three fast votes; stop if unanimous, else mixed AC (thr) on slow votes."""
    acc = np.zeros(len(idx)); cost = np.zeros(len(idx)); calls = np.zeros(len(idx))
    a_ac, c_ac, n_ac = run_vote(task, idx, seq, 'ac', thr, kmax)
    for ii, i in enumerate(idx):
        f = task.fast[i]; c = sum(x['ntok'] for x in f)
        if task.typ == 'mc':
            opts = sorted(f[0]['direct'].keys()); am = [opts[int(np.argmax([x['direct'][o] for o in opts]))] for x in f]
        else:
            am = [repr(round(float(x['pred']), 6)) if _isnum(x['pred']) else x['pred'] for x in f]
        if am[0] is not None and am[0] == am[1] == am[2]:
            acc[ii] = task.correct(i, am[0]); cost[ii] = c; calls[ii] = 3
        else:
            acc[ii] = a_ac[ii]; cost[ii] = c + c_ac[ii]; calls[ii] = 3 + n_ac[ii]
    return acc, cost, calls
