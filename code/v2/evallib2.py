"""v2 evaluation library: fast-agent signals + new controllers on cached transcripts ("generate once, evaluate many").
Reuses every v1 rule (code/evallib.py) unchanged so that the old design and all registered baselines are evaluated
on exactly the same per-question data."""
import glob, gzip, json, math, os, sys
from collections import Counter
import numpy as np
from scipy.special import betainc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from evallib import *                       # noqa: F401,F403  (Setting, baselines, ValueStop, select_and_apply, ...)
from evallib import find_gen as _find_gen
from common import GEN, is_correct

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCORE = os.path.join(ROOT, 'results', 'v2', 'score')
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']
DATASETS = ['gsm8k', 'arc', 'mmlu']


def concat(Ss):
    """One Setting holding the questions of several Settings (same model and dataset)."""
    s = object.__new__(Setting); s.__dict__.update(Ss[0].__dict__)
    for k, v in Ss[0].__dict__.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (Ss[0].n,):
            setattr(s, k, np.concatenate([S.__dict__[k] for S in Ss]))
        elif isinstance(v, list) and len(v) == Ss[0].n:
            setattr(s, k, sum([S.__dict__[k] for S in Ss], []))
    s.n = sum(S.n for S in Ss); s.split = '+'.join(S.split for S in Ss); s.path = [S.path for S in Ss]
    return s


def attach_fast(S):
    """Adds S.typ, S.letters and the fast-agent signals:
    mc : S.fast_lp[i] = dict letter -> log prob (direct answer, one call);
    num: S.fast_lp[i] = dict candidate -> log-likelihood of ' <candidate>.' (one teacher-forced call per candidate)."""
    paths = S.path if isinstance(S.path, list) else [S.path]
    rec = {}
    for p in paths:
        base = os.path.basename(p).replace('.jsonl.gz', '')
        fs = glob.glob(os.path.join(SCORE, base + '__score-*.jsonl.gz')); assert len(fs) == 1, (base, fs)
        with gzip.open(fs[0], 'rt') as f:
            for l in f:
                r = json.loads(l); rec[r['id']] = r
    S.typ = 'num' if S.dataset == 'gsm8k' else 'mc'
    S.fast_lp, S.fast_ntok = [], np.zeros(S.n)
    for i, qid in enumerate(S.ids):
        r = rec[qid]
        if S.typ == 'mc':
            S.fast_lp.append({a: math.log(max(p, 1e-6)) for a, p in r['direct'].items()})
            S.fast_ntok[i] = r['ntok']
        else:
            S.fast_lp.append({a: v['lp'] for a, v in r['cand'].items()})
            S.fast_ntok[i] = r['ntok'] / max(1, len(r['cand']))       # mean prompt tokens per scoring call
    return S


def load_dev(model, ds):
    """Development data of v2 = old dev + old test (REDESIGN 2026-11-23)."""
    return attach_fast(concat([Setting(model, ds, 'dev'), Setting(model, ds, 'test')]))


def load_split(model, ds, split):
    return attach_fast(Setting(model, ds, split))


def fast_correct(S):
    """Accuracy of the fast agent alone (mc only)."""
    return np.array([is_correct(max(d, key=d.get), g, 'mc') for d, g in zip(S.fast_lp, S.gold)])


# ------------------------------------------------------------------ v2 controllers (candidates, dev only)
def _beta_stop(v1, v2, thr):
    """Adaptive-Consistency Beta criterion on (pseudo-)counts: P(p1 > p2) = 1 - I_0.5(v1 + 1, v2 + 1) > thr."""
    return 1.0 - betainc(v1 + 1.0, v2 + 1.0, 0.5) > thr


TAU_GRID = np.geomspace(0.5, 32.0, 49)


def fit_tau(S):
    """Temperature scaling of the fast agent by maximum likelihood of the gold answer on calibration data S
    (mc: over all options; num: over the distinct candidates among the 12 samples, questions whose gold answer is
    among >= 2 candidates). Returns the grid value with the lowest negative log-likelihood."""
    rows = []
    for i in range(S.n):
        d = S.fast_lp[i]
        ks = list(d)
        if S.typ == 'num':
            ks = [a for a in dict.fromkeys(p for p in S.sc_pred[i] if p is not None)]
            if len(ks) < 2:
                continue
        g = [a for a in ks if is_correct(a, S.gold[i], S.typ)]
        if not g:
            continue
        rows.append((np.array([d.get(a, -50.0) for a in ks]), ks.index(g[0])))
    if not rows:
        return 1.0
    nll = [sum(-(l[gi] / t - np.logaddexp.reduce(l / t)) for l, gi in rows) for t in TAU_GRID]
    return float(TAU_GRID[int(np.argmin(nll))])


def pac_tables(S, c, tau=1.0):
    """Per-question trajectories of prior-informed Adaptive-Consistency for prior strength c, j = 0..kmax CoT samples:
    P[i, j]   = AC Beta statistic P(p1 > p2) on counts + c*prior after j samples (-1 when no evidence yet);
    corr/calls/gen/tot[i, j] = outcome if the controller stops after j samples. Cached on S (sliced by S.subset).
    mc : one fast-agent call first (counted as one call); prior = c * pi over all options.
    num: the fast agent scores each distinct candidate once >= 2 distinct candidates exist (one call per scored
         candidate); prior = c * softmax of the candidate log-likelihoods over the seen candidates.
    c = 0: no fast call; identical to Adaptive-Consistency."""
    key = f'pac_{c:g}_{tau:.4g}'
    if key + '_P' in S.__dict__:
        return [S.__dict__[f'{key}_{f}'] for f in ('P', 'corr', 'calls', 'gen', 'tot')]
    J = N_SC + 1
    P = np.full((S.n, J), -1.0); corr = np.zeros((S.n, J), bool); calls = np.zeros((S.n, J))
    gen = np.zeros((S.n, J)); tot = np.zeros((S.n, J))
    for i in range(S.n):
        preds = S.sc_pred[i]; flp = S.fast_lp[i]; cnt = Counter(); first = {}; scored = set(); nf = 0
        if S.typ == 'mc' and c > 0:
            ks = list(flp); l = np.array([flp[a] for a in ks]) / tau; l = np.exp(l - np.logaddexp.reduce(l))
            pi = dict(zip(ks, l))
        else:
            pi = None
        if pi is not None:
            nf = 1
        for j in range(J):
            if j > 0:
                p = preds[j - 1]
                if p is not None:
                    cnt[p] += 1; first.setdefault(p, j - 1)
            if pi is not None:
                prior = {a: c * x for a, x in pi.items()}
            elif S.typ == 'num' and c > 0 and len(cnt) >= 2:
                scored.update(cnt); nf = len(scored)
                ks = list(cnt); lps = np.array([flp.get(a, -50.0) for a in ks]) / tau; w = np.exp(lps - lps.max()); w /= w.sum()
                prior = {a: c * x for a, x in zip(ks, w)}
            else:
                prior = {}
            keys = set(cnt) | set(prior)
            if keys:
                v = sorted((cnt.get(a, 0) + prior.get(a, 0.0) for a in keys), reverse=True) + [0.0, 0.0]
                P[i, j] = 1.0 - betainc(v[0] + 1.0, v[1] + 1.0, 0.5)
                ans = max(keys, key=lambda a: (cnt.get(a, 0) + prior.get(a, 0.0), -first.get(a, 99)))
                corr[i, j] = is_correct(ans, S.gold[i], S.typ)
            calls[i, j] = j + nf
            gen[i, j] = S.sc_gen[i, :j].sum() + nf
            tot[i, j] = S.sc_tot[i, :j].sum() + nf * (S.fast_ntok[i] + 1)
    for f, v in zip(('P', 'corr', 'calls', 'gen', 'tot'), (P, corr, calls, gen, tot)):
        S.__dict__[f'{key}_{f}'] = v
    return P, corr, calls, gen, tot


def run_pac(S, c, thr, kmax=N_SC, kmin=0, tau=1.0):
    """Prior-informed Adaptive-Consistency: stop after the first j >= kmin (j <= kmax) whose statistic exceeds thr."""
    P, corr, calls, gen, tot = pac_tables(S, c, tau)
    ok = P[:, :kmax + 1] > thr
    ok[:, :kmin] = False
    j = np.where(ok.any(1), ok.argmax(1), kmax)
    r = np.arange(S.n)
    return outcome(corr[r, j], calls[r, j], gen[r, j], tot[r, j])


def run_fixed_k_fast(S, k, beta, w=1.0):
    """Fixed k CoT samples + fast agent, selection argmax w*n_a + beta*log pi(a) (mc: over all options)."""
    corr = np.zeros(S.n, bool)
    for i in range(S.n):
        cnt = Counter(p for p in S.sc_pred[i][:k] if p is not None); flp = S.fast_lp[i]
        if S.typ == 'mc':
            keys = list(flp)
            sc = {a: w * cnt.get(a, 0) + beta * flp[a] for a in keys}
        else:
            keys = list(cnt)
            if not keys:
                continue
            lps = np.array([flp.get(a, -50.0) for a in keys]); lps = lps - np.logaddexp.reduce(lps)
            sc = {a: w * cnt[a] + beta * l for a, l in zip(keys, lps)}
        first = {}
        for j, p in enumerate(S.sc_pred[i][:k]):
            if p is not None:
                first.setdefault(p, j)
        ans = max(keys, key=lambda a: (sc[a], -first.get(a, 99)))
        corr[i] = is_correct(ans, S.gold[i], S.typ)
    return corr
