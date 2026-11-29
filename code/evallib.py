"""Offline evaluation of stopping / voting rules on cached debate transcripts ("generate once, evaluate many").
Cost unit: agent calls (one agent response). Token counts are tracked as secondary costs."""
import glob, json, math, os, sys
from collections import Counter
import numpy as np
from scipy.special import betainc
sys.path.insert(0, os.path.dirname(__file__))
from common import GEN, read_gen, is_correct

N_AG, N_RD, N_SC = 3, 3, 12
STAGE_COST = np.array([1, 3, 6, 9])              # cumulative calls after stage k (a1, a3, d1, d2)
K = len(STAGE_COST)


def find_gen(model, dataset, split):
    fs = [f for f in glob.glob(os.path.join(GEN, f'{model}__{dataset}__{split}__*.jsonl.gz'))]
    good = []
    for f in fs:
        meta = f.replace('.jsonl.gz', '.meta.json')
        if os.path.exists(meta):
            cfg = json.load(open(meta))['config']
            if cfg.get('data_version') == 'v2-dev-from-test-pool' and cfg.get('rounds') == 3:
                good.append(f)
    assert len(good) == 1, (model, dataset, split, fs)
    return good[0]


def plurality(preds):
    """Plurality over valid answers; ties broken by earliest position. Returns (answer, count)."""
    valid = [p for p in preds if p is not None]
    if not valid:
        return None, 0
    c = Counter(valid); top = max(c.values())
    for p in valid:
        if c[p] == top:
            return p, top


class Setting:
    """All per-question quantities needed by every rule, precomputed once."""
    def __init__(self, model, dataset, split, path=None):
        self.model, self.dataset, self.split = model, dataset, split
        self.path = path or find_gen(model, dataset, split)
        recs = read_gen(self.path)
        n = self.n = len(recs)
        self.ids = [r['id'] for r in recs]
        typ = recs[0]['type']
        self.gold = [r['gold'] for r in recs]
        # --- self-consistency samples
        self.sc_pred = [[s['pred'] for s in r['sc']] for r in recs]
        self.sc_gen = np.array([[s['n_gen'] for s in r['sc']] for r in recs], float)
        self.sc_tot = np.array([[s['n_gen'] + s['n_prompt'] for s in r['sc']] for r in recs], float)
        self.sc_vote_corr = np.zeros((n, N_SC + 1), bool)    # [:, k] = SC@k correct
        for i in range(n):
            for k in range(1, N_SC + 1):
                a, _ = plurality(self.sc_pred[i][:k])
                self.sc_vote_corr[i, k] = is_correct(a, self.gold[i], typ)
        self.sc_corr_each = np.array([[is_correct(p, self.gold[i], typ) for p in self.sc_pred[i]] for i in range(n)])
        # --- debate
        self.d_pred = [[[s['pred'] for s in rd] for rd in r['rounds']] for r in recs]
        self.d_gen = np.array([[[s['n_gen'] for s in rd] for rd in r['rounds']] for r in recs], float)
        self.d_tot = np.array([[[s['n_gen'] + s['n_prompt'] for s in rd] for rd in r['rounds']] for r in recs], float)
        self.d_meanp = np.array([[[s['mean_p'] if s['mean_p'] is not None else 0.0 for s in rd] for rd in r['rounds']]
                                 for r in recs], float)
        self.d_plur_corr = np.zeros((n, N_RD), bool); self.d_m = np.zeros((n, N_RD), int)
        self.d_unan = np.zeros((n, N_RD), bool); self.d_plur = [[None] * N_RD for _ in range(n)]
        self.d_agent_corr = np.zeros((n, N_RD, N_AG), bool)
        for i in range(n):
            for t in range(N_RD):
                a, m = plurality(self.d_pred[i][t])
                self.d_plur[i][t] = a; self.d_m[i, t] = m
                self.d_plur_corr[i, t] = is_correct(a, self.gold[i], typ)
                self.d_unan[i, t] = (m == N_AG)
                for j in range(N_AG):
                    self.d_agent_corr[i, t, j] = is_correct(self.d_pred[i][t][j], self.gold[i], typ)
        # --- stage view (stage 0: agent 1; stage 1: 3 agents; stage k>=2: debate round k-1)
        self.st_corr = np.zeros((n, K), bool); self.st_m = np.zeros((n, K), int); self.st_chg = np.zeros((n, K), int)
        self.st_gen = np.zeros((n, K)); self.st_tot = np.zeros((n, K))
        for i in range(n):
            a0 = self.d_pred[i][0][0]
            self.st_corr[i, 0] = self.d_agent_corr[i, 0, 0]; self.st_m[i, 0] = 1 if a0 is not None else 0
            self.st_gen[i, 0] = self.d_gen[i, 0, 0]; self.st_tot[i, 0] = self.d_tot[i, 0, 0]
            prev = a0
            for k in range(1, K):
                t = k - 1
                self.st_corr[i, k] = self.d_plur_corr[i, t]; self.st_m[i, k] = self.d_m[i, t]
                self.st_chg[i, k] = int(self.d_plur[i][t] != prev); prev = self.d_plur[i][t]
                if k == 1:
                    self.st_gen[i, k] = self.d_gen[i, 0].sum(); self.st_tot[i, k] = self.d_tot[i, 0].sum()
                else:
                    self.st_gen[i, k] = self.st_gen[i, k - 1] + self.d_gen[i, t].sum()
                    self.st_tot[i, k] = self.st_tot[i, k - 1] + self.d_tot[i, t].sum()
        self.conf0 = self.d_meanp[:, 0, 0]

    def subset(self, idx):
        """Light view restricted to question indices idx (numpy arrays only + lists)."""
        s = object.__new__(Setting); s.__dict__.update({k: v for k, v in self.__dict__.items() if not k.startswith('_nodes')})
        idx = np.asarray(idx)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and v.shape[:1] == (self.n,):
                setattr(s, k, v[idx])
            elif isinstance(v, list) and len(v) == self.n:
                setattr(s, k, [v[j] for j in idx])
        s.n = len(idx)
        return s


def outcome(corr, calls, gen, tot):
    return dict(corr=np.asarray(corr, bool), calls=np.asarray(calls, float), gen=np.asarray(gen, float),
                tot=np.asarray(tot, float))

# ---------------------------------------------------------------- baselines

def run_sc(S, k):
    return outcome(S.sc_vote_corr[:, k], np.full(S.n, k), S.sc_gen[:, :k].sum(1), S.sc_tot[:, :k].sum(1))


def run_ac(S, thr, kmax=N_SC, kmin=1):
    """Adaptive-Consistency (Aggarwal et al., 2023), Beta stopping criterion:
    stop when P(p1 > p2) = 1 - I_{0.5}(v1 + 1, v2 + 1) > thr, v1/v2 = two largest vote counts."""
    corr, calls = np.zeros(S.n, bool), np.zeros(S.n, int)
    for i in range(S.n):
        k = kmax
        for j in range(kmin, kmax + 1):
            c = Counter(p for p in S.sc_pred[i][:j] if p is not None)
            v = sorted(c.values(), reverse=True) + [0, 0]
            if 1.0 - betainc(v[0] + 1, v[1] + 1, 0.5) > thr:
                k = j; break
        corr[i] = S.sc_vote_corr[i, k]; calls[i] = k
    return outcome(corr, calls, [S.sc_gen[i, :c].sum() for i, c in enumerate(calls)],
                   [S.sc_tot[i, :c].sum() for i, c in enumerate(calls)])


def run_esc(S, w, kmax=N_SC):
    """ESC (Li et al., 2024): sample in windows of size w; stop after the first window whose answers are all
    identical; answer = majority vote over all samples drawn so far."""
    corr, calls = np.zeros(S.n, bool), np.zeros(S.n, int)
    for i in range(S.n):
        k = kmax
        for end in range(w, kmax + 1, w):
            win = S.sc_pred[i][end - w:end]
            if win[0] is not None and all(p == win[0] for p in win):
                k = end; break
        corr[i] = S.sc_vote_corr[i, k]; calls[i] = k
    return outcome(corr, calls, [S.sc_gen[i, :c].sum() for i, c in enumerate(calls)],
                   [S.sc_tot[i, :c].sum() for i, c in enumerate(calls)])


def run_stage_policy(S, stop_fn):
    """Walk stages 0..K-1; stop_fn(k, idx_alive) -> bool array of which alive items stop at stage k."""
    stop_at = np.full(S.n, K - 1)
    alive = np.ones(S.n, bool)
    for k in range(K - 1):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        st = stop_fn(k, idx)
        stop_at[idx[st]] = k; alive[idx[st]] = False
    r = np.arange(S.n)
    return outcome(S.st_corr[r, stop_at], STAGE_COST[stop_at], S.st_gen[r, stop_at], S.st_tot[r, stop_at]), stop_at


def run_fixed_debate(S, R):
    """Du et al. (2023): 3 agents, R debate rounds after round 0, plurality of the final round."""
    k = R + 1
    return run_stage_policy(S, lambda kk, idx: np.full(len(idx), kk == k))[0]


def run_fixed_debate_pool(S, R):
    """Fixed-round debate whose output is the plurality over all answers in the transcript (ablation)."""
    T = node_tables(S, 'pool'); nd = ['a3', 'd1', 'd2'][R]
    return outcome(T[nd]['corr'], np.full(S.n, [3, 6, 9][R]), T[nd]['gen'], T[nd]['tot'])


def run_unanimity(S, Rmax):
    """Debate that stops as soon as all agents agree (or after Rmax debate rounds)."""
    def f(k, idx):
        if k == 0:
            return np.zeros(len(idx), bool)
        return S.st_m[idx, k] == N_AG if k < Rmax + 1 else np.ones(len(idx), bool)
    return run_stage_policy(S, f)[0]


def run_down(S, theta):
    """DOWN (Eo et al., 2025): if agent 1's mean token probability > theta, answer directly (1 call);
    otherwise 3 agents x 2 rounds (round 0 + 1 debate round) with majority vote (6 calls)."""
    def f(k, idx):
        if k == 0:
            return S.conf0[idx] > theta
        return np.full(len(idx), k == 2)
    return run_stage_policy(S, f)[0]

# ---------------------------------------------------------------- value-of-continuation stopping (ours)

N_BINS = 3
# Decision tree of collaboration actions. cost = cumulative agent calls at the node.
NODES = ['a1', 'a3', 'v6', 'v9', 'v12', 'd1', 'd2']
NODE_COST = dict(a1=1, a3=3, v6=6, v9=9, v12=12, d1=6, d2=9)
CHILDREN_FULL = dict(a1=['a3'], a3=['v6', 'd1'], v6=['v9'], v9=['v12'], v12=[], d1=['d2'], d2=[])
ORDER = ['v12', 'v9', 'v6', 'd2', 'd1', 'a3', 'a1']      # children before parents


def agree_level(m, n):
    """0 = split (top <= n/2), 1 = majority, 2 = unanimous."""
    if m >= n:
        return 2
    return 1 if m > n / 2 else 0


def node_tables(S, agg='last'):
    """Per-question correctness, raw state parts and costs at every node (cached on the Setting).
    agg='last': debate nodes output the plurality of the latest round (Du et al.);
    agg='pool': debate nodes output the plurality over all answers in the transcript so far."""
    cache = '_nodes_' + agg
    if hasattr(S, cache):
        return getattr(S, cache)
    from common import is_correct as _ic
    typ = 'num' if S.dataset == 'gsm8k' else 'mc'
    n = S.n; T = {}
    for nd in NODES:
        T[nd] = dict(corr=np.zeros(n, bool), agree=np.zeros(n, int), chg=np.zeros(n, int), gen=np.zeros(n), tot=np.zeros(n))
    for i in range(n):
        a1 = S.d_pred[i][0][0]
        T['a1']['corr'][i] = S.d_agent_corr[i, 0, 0]
        T['a1']['gen'][i] = S.d_gen[i, 0, 0]; T['a1']['tot'][i] = S.d_tot[i, 0, 0]
        prev3 = S.d_plur[i][0]
        T['a3']['corr'][i] = S.d_plur_corr[i, 0]; T['a3']['agree'][i] = agree_level(S.d_m[i, 0], 3)
        T['a3']['chg'][i] = int(prev3 != a1); T['a3']['gen'][i] = S.d_gen[i, 0].sum(); T['a3']['tot'][i] = S.d_tot[i, 0].sum()
        prev = prev3
        for k, nd in zip([6, 9, 12], ['v6', 'v9', 'v12']):
            a, m = plurality(S.sc_pred[i][:k])
            T[nd]['corr'][i] = S.sc_vote_corr[i, k]; T[nd]['agree'][i] = agree_level(m, k)
            T[nd]['chg'][i] = int(a != prev); prev = a
            T[nd]['gen'][i] = S.sc_gen[i, :k].sum(); T[nd]['tot'][i] = S.sc_tot[i, :k].sum()
        prev = prev3; g, t = T['a3']['gen'][i], T['a3']['tot'][i]
        for r, nd in zip([1, 2], ['d1', 'd2']):
            if agg == 'last':
                a, m, nn = S.d_plur[i][r], S.d_m[i, r], 3
                T[nd]['corr'][i] = S.d_plur_corr[i, r]
            else:
                pool = sum([S.d_pred[i][t] for t in range(r + 1)], [])
                a, m = plurality(pool); nn = len(pool)
                T[nd]['corr'][i] = _ic(a, S.gold[i], typ)
            T[nd]['agree'][i] = agree_level(m, nn)
            T[nd]['chg'][i] = int(a != prev); prev = a
            g += S.d_gen[i, r].sum(); t += S.d_tot[i, r].sum()
            T[nd]['gen'][i] = g; T[nd]['tot'][i] = t
    setattr(S, cache, T)
    return T


class ValueStop:
    """Value-of-continuation stopping: backward induction on the empirical consensus-state model.
    State at a1: confidence bin of agent 1 (mean token probability, dev tertiles).
    State at other nodes: agreement level (split/majority/unanimous) x changed flag."""
    def __init__(self, branches=('v', 'd'), use_conf=True, use_chg=True, use_stage0=True, alpha=5.0, agg='last'):
        self.branches, self.use_conf, self.use_chg, self.use_stage0, self.alpha, self.agg = branches, use_conf, use_chg, use_stage0, alpha, agg
        self.children = {nd: [c for c in ch if c[0] in branches or c == 'a3'] for nd, ch in CHILDREN_FULL.items()}
        self.nodes = [nd for nd in NODES if nd in ('a1', 'a3') or nd[0] in branches]
        self.ns = {nd: (N_BINS if nd == 'a1' else 6) for nd in NODES}

    def states(self, S):
        T = node_tables(S, self.agg); st = {}
        st['a1'] = np.digitize(S.conf0, self.edges) if self.use_conf else np.zeros(S.n, int)
        for nd in NODES[1:]:
            st[nd] = T[nd]['agree'] * 2 + (T[nd]['chg'] if self.use_chg else 0)
        return st

    def _counts(self, S):
        """Raw counts on one calibration set: per node (cnt, hits) and per edge transition matrix."""
        edges = np.quantile(S.conf0, [1 / 3, 2 / 3]) if self.use_conf else np.array([])
        self.edges = edges
        T = node_tables(S, self.agg); st = self.states(S)
        C = {}
        for nd in self.nodes:
            ns = self.ns[nd]; y = T[nd]['corr'].astype(float)
            C[nd] = (np.bincount(st[nd], minlength=ns).astype(float), np.bincount(st[nd], weights=y, minlength=ns))
            for c in self.children[nd]:
                M = np.zeros((ns, self.ns[c])); np.add.at(M, (st[nd], st[c]), 1.0); C[(nd, c)] = M
        return C, edges

    def fit(self, S, prior_sets=(), prior_strength=20.0):
        """Count-based estimates smoothed toward node-level averages (pseudo-count alpha). With prior_sets
        (dev sets of OTHER datasets for the same model), each cell is additionally shrunk toward the cell estimate
        pooled over all sets (empirical-Bayes borrowing, pseudo-count prior_strength)."""
        a = self.alpha
        pri = [self._counts(P)[0] for P in prior_sets]
        C, edges = self._counts(S); self.edges = edges
        self.q, self.P = {}, {}
        for nd in self.nodes:
            cnt, hit = C[nd]; base = hit.sum() / max(cnt.sum(), 1)
            if pri:
                pc = cnt + sum(p[nd][0] for p in pri); ph = hit + sum(p[nd][1] for p in pri)
                pbase = ph.sum() / max(pc.sum(), 1)
                target = (ph + a * pbase) / (pc + a)
                self.q[nd] = (hit + prior_strength * target) / (cnt + prior_strength)
            else:
                self.q[nd] = (hit + a * base) / (cnt + a)
            for c in self.children[nd]:
                M = C[(nd, c)]; marg = M.sum(0) / max(M.sum(), 1)
                if pri:
                    PM = M + sum(p[(nd, c)] for p in pri); pmarg = PM.sum(0) / max(PM.sum(), 1)
                    target = (PM + a * pmarg) / (PM.sum(1, keepdims=True) + a)
                    self.P[(nd, c)] = (M + prior_strength * target) / (M.sum(1, keepdims=True) + prior_strength)
                else:
                    self.P[(nd, c)] = (M + a * marg) / (M.sum(1, keepdims=True) + a)
        return self

    def solve(self, lam):
        """action[nd][s] = None (stop) or child name."""
        V, act = {}, {}
        for nd in ORDER:
            if nd not in self.nodes:
                continue
            best = self.q[nd].copy(); choice = np.array([None] * self.ns[nd], dtype=object)
            if nd == 'a1' and not self.use_stage0:
                best = np.full(self.ns[nd], -np.inf)
            for c in self.children[nd]:
                cont = -lam * (NODE_COST[c] - NODE_COST[nd]) + self.P[(nd, c)] @ V[c]
                better = cont > best
                best = np.where(better, cont, best); choice[better] = c
            V[nd], act[nd] = best, choice
        return act, V

    def _walk(self, S, decide):
        T = node_tables(S, self.agg); st = self.states(S)
        out = dict(corr=np.zeros(S.n, bool), calls=np.zeros(S.n), gen=np.zeros(S.n), tot=np.zeros(S.n))
        path = []
        for i in range(S.n):
            nd = 'a1'
            while True:
                c = decide(nd, st[nd][i])
                if c is None:
                    break
                nd = c
            out['corr'][i] = T[nd]['corr'][i]; out['calls'][i] = NODE_COST[nd]
            out['gen'][i] = T[nd]['gen'][i]; out['tot'][i] = T[nd]['tot'][i]; path.append(nd)
        return outcome(**out), path

    def run(self, S, lam):
        act, _ = self.solve(lam)
        return self._walk(S, lambda nd, s: act[nd][s])

    def run_myopic(self, S, tau):
        """Ablation (reliability threshold): stop at the first node with q(s) >= tau; otherwise move to the
        child with the highest one-step expected correctness."""
        def decide(nd, s):
            if not self.children[nd]:
                return None
            if self.q[nd][s] >= tau and not (nd == 'a1' and not self.use_stage0):
                return None
            return max(self.children[nd], key=lambda c: self.P[(nd, c)][s] @ self.q[c])
        return self._walk(S, decide)


LAMBDAS = np.concatenate([[0.0], np.geomspace(1e-4, 0.2, 60)])
TAUS = np.linspace(0.0, 1.0, 101)
AC_THR = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]
ESC_W = [2, 3, 4, 6]


def down_thetas(S):
    return sorted(set(np.round(np.quantile(S.conf0, np.linspace(0, 1, 21)), 6).tolist() + [0.7, 0.8, 0.9, 1.01]))


def method_grid(name, fitS):
    """Knob grid for each method; returns list of (knob, runner(S) -> outcome)."""
    if name == 'single':
        return [(1, lambda S: run_sc(S, 1))]
    if name == 'sc':
        return [(k, (lambda k: lambda S: run_sc(S, k))(k)) for k in range(1, N_SC + 1)]
    if name == 'ac':
        return [(t, (lambda t: lambda S: run_ac(S, t))(t)) for t in AC_THR]
    if name == 'esc':
        return [(w, (lambda w: lambda S: run_esc(S, w))(w)) for w in ESC_W]
    if name == 'debate':
        return [(R, (lambda R: lambda S: run_fixed_debate(S, R))(R)) for R in range(N_RD)]
    if name == 'debate_pool':
        return [(R, (lambda R: lambda S: run_fixed_debate_pool(S, R))(R)) for R in range(N_RD)]
    if name == 'unanimity':
        return [(R, (lambda R: lambda S: run_unanimity(S, R))(R)) for R in range(1, N_RD)]
    if name == 'down':
        return [(th, (lambda th: lambda S: run_down(S, th))(th)) for th in down_thetas(fitS)]
    myopic = name.startswith('myopic')
    if myopic:
        name = name[len('myopic_'):] if name.startswith('myopic_') else 'ours'
    if name.endswith('_bud'):
        name = name[:-4]
    shr = name.endswith('_shr')
    if shr:
        name = name[:-4]
    if name in OURS_VARIANTS:
        vs = ValueStop(**OURS_VARIANTS[name]).fit(fitS, prior_sets=getattr(fitS, 'prior_sets', ()) if shr else ())
        if myopic:
            return [(t, (lambda t: lambda S: vs.run_myopic(S, t)[0])(t)) for t in TAUS]
        return [(l, (lambda l: lambda S: vs.run(S, l)[0])(l)) for l in LAMBDAS]
    raise KeyError(name)


OURS_VARIANTS = dict(ours=dict(), ours_debate=dict(branches=('d',)), ours_vote=dict(branches=('v',)),
                    ours_noconf=dict(use_conf=False), ours_nochg=dict(use_chg=False), ours_nostage0=dict(use_stage0=False),
                    ours_pool=dict(agg='pool'), ours_pool_noconf=dict(agg='pool', use_conf=False), ours_pool_nostage0=dict(agg='pool', use_stage0=False),
                    ours_pool_nochg=dict(agg='pool', use_chg=False), ours_pool_debate=dict(agg='pool', branches=('d',)),
                    ours_pool_vote=dict(agg='pool', branches=('v',)))
BASELINES = ['single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down']


def select_and_apply(name, calS, testS, B):
    """Choose the knob with the highest calibration accuracy among those with calibration cost <= B
    (ties -> lower cost), then apply it to testS. Returns (knob, cal_acc, cal_cost, test_outcome) or None."""
    best = None
    budget_mode = name.endswith('_bud')       # lambda by budget: smallest lambda whose dev cost <= B (Prop. 2)
    for knob, runner in method_grid(name, calS):
        o = runner(calS); acc, cost = o['corr'].mean(), o['calls'].mean()
        if cost <= B + 1e-9:
            key = (acc, -cost)
            if budget_mode:
                best = (key, knob, runner, acc, cost); break
            if best is None or key > best[0]:
                best = (key, knob, runner, acc, cost)
    if best is None:
        return None
    _, knob, runner, acc, cost = best
    return knob, acc, cost, runner(testS)


def sweep(name, calS, testS):
    """Full knob sweep on testS (for frontier figures). Returns list of (knob, acc, calls, gen, tot)."""
    out = []
    for knob, runner in method_grid(name, calS):
        o = runner(testS)
        out.append((knob, o['corr'].mean(), o['calls'].mean(), o['gen'].mean(), o['tot'].mean()))
    return out


def oracle_curve(S, budgets, agg='last'):
    """Per-question oracle on the tree: every question pays at least 1 call (agent 1); a question is solved at the
    cost of its cheapest correct node. Greedy upgrades (cheapest first) maximize accuracy under an average budget."""
    T = node_tables(S, agg)
    cheapest = np.full(S.n, np.inf)
    for nd in NODES:
        c = NODE_COST[nd]
        cheapest = np.where(T[nd]['corr'] & (c < cheapest), c, cheapest)
    base_ok = T['a1']['corr']
    extra = np.sort(cheapest[(~base_ok) & np.isfinite(cheapest)] - 1)
    out = []
    for B in budgets:
        spend = (B - 1) * S.n
        k = int(np.searchsorted(np.cumsum(extra), spend, side='right'))
        out.append(float((base_ok.sum() + k) / S.n))
    reach = float(np.isfinite(cheapest).mean())
    return out, reach


def model_eval(vs, act, start_dist):
    """Expected accuracy and cost of a tree policy under the estimated model (q_hat, P_hat).
    act[nd][s] in {None, child}; start_dist = distribution of the agent-1 state."""
    A = C = 0.0
    frontier = [('a1', np.asarray(start_dist, float))]
    while frontier:
        nd, dist = frontier.pop()
        for s, p in enumerate(dist):
            if p <= 0:
                continue
            c = act[nd][s] if nd in act else None
            if c is None:
                A += p * vs.q[nd][s]; C += p * NODE_COST[nd]
            else:
                frontier.append((c, p * vs.P[(nd, c)][s]))
    # merge identical nodes is unnecessary: the tree is small
    return A, C


def check_props(S, variant='ours_pool', n_random=2000, seed=0):
    """Numerical check of Prop. 1 and 2 on the estimated model of one setting."""
    vs = ValueStop(**OURS_VARIANTS[variant]).fit(S)
    st = vs.states(S)
    start = np.bincount(st['a1'], minlength=vs.ns['a1']) / S.n
    curve = []
    for lam in LAMBDAS:
        act, _ = vs.solve(lam)
        curve.append((lam,) + model_eval(vs, act, start))
    mono_viol = sum(1 for (l1, a1, c1), (l2, a2, c2) in zip(curve, curve[1:]) if c2 > c1 + 1e-9 or a2 > a1 + 1e-9)
    rng = np.random.default_rng(seed); dom_viol = 0
    for _ in range(n_random):
        act = {nd: np.array([rng.choice([None] + vs.children[nd]) if vs.children[nd] else None for _ in range(vs.ns[nd])],
                            dtype=object) for nd in vs.nodes}
        a, c = model_eval(vs, act, start)
        for lam, al, cl in curve:
            if cl >= c - 1e-12 and al < a - 1e-9:
                dom_viol += 1; break
    return dict(n_lambda=len(curve), monotone_violations=mono_viol, n_random=n_random, dominance_violations=dom_viol)
