"""Round-2 revision (post hoc, after the confirmatory run): CTP held-out outcomes for EVERY knob (both modes, averaged
scorer), refitted exactly as in code/v3/run_confirm.py (all development questions), plus the top posterior at the stopping
step and the per-step posteriors needed for calibration / escalation analyses. Frozen code is imported read-only.
Sanity check: the frozen knobs must reproduce results/v3/confirm/per_question.pkl exactly.
Output: results/v3/r2/ctp_all.pkl"""
import os, sys, json, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE); sys.path.insert(0, V3)
ROOT = os.path.abspath(os.path.join(V3, '..', '..'))
from pipeline import FITS, TAUS, TMAX, mixed_seq
from ctp import Task, build_traj, fit_scorer, posteriors, KMAX
from joint import build
OUT = os.path.join(ROOT, 'results', 'v3', 'r2'); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
Jd = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
labels = {r['id']: r['answer'] for r in map(json.loads, open(os.path.join(ROOT, 'data', 'heldout_sealed', 'labels.jsonl')))}
PQ = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'confirm', 'per_question.pkl'), 'rb'))

def run_ctp_p(task, trajs, posts, tau, tmax):
    n = len(trajs); acc = np.zeros(n); cost = np.zeros(n); calls = np.zeros(n); pm = np.zeros(n); tt = np.zeros(n, int)
    for i, ((cands, Xi, av, cst), pz) in enumerate(zip(trajs, posts)):
        t = 0
        for t in range(min(tmax, Xi.shape[0] - 1) + 1):
            if pz[t].max() >= tau: break
        a = cands[int(np.argmax(pz[t]))] if cands and pz[t].max() > 0 else None
        acc[i] = task.correct(i, a); cost[i] = cst[t]; calls[i] = t + (3 if cst[0] > 0 else 0); pm[i] = pz[t].max(); tt[i] = t
    return acc, cost, calls, pm, tt

res = {}
for ds in ['gsm8k', 'arc', 'mmlu']:
    t0 = time.time(); meta = FZ['tasks'][ds]; order = meta['order']; ms = mixed_seq(order)
    td = Task(Jd[ds], [os.path.join(ROOT, 'results', 'v3', 'fast')], ('dev', 'test', 'fresh'))
    Jh = build(ds, ('heldout',), gendir=os.path.join(ROOT, 'results', 'v3', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v3', 'fast_heldout')], ('heldout',), labels=labels)
    di, ti = list(range(td.n)), list(range(th.n)); R = {}; P = {}
    for mode in ('fast', 'slow'):
        v = FITS[('avg', mode)]
        clf = fit_scorer(td, di, build_traj(td, di, ms, v['nofast']), v['clf'], v['feat'], v['leaf'])
        tr = build_traj(th, ti, ms, v['nofast']); posts = posteriors(clf, tr, th.typ == 'num')
        P[mode] = dict(posts=posts, cands=[t[0] for t in tr], cost=[t[3] for t in tr])
        for tau in TAUS:
            for cap in TMAX:
                R[(mode, tau, cap)] = run_ctp_p(th, tr, posts, tau, cap)
    # sanity: frozen knobs reproduce the confirmatory per-question outcomes
    for B, v in FZ['budgets'].items():
        k = tuple(v['knobs'][ds]['CTP']); a, c, n_ = PQ[ds][('CTP', k)]
        assert np.array_equal(a, R[k][0]) and np.allclose(c, R[k][1]), (ds, B, k)
    res[ds] = dict(R=R, P=P, gold=th.gold, n=th.n)
    print(ds, 'done', round(time.time() - t0), 's; frozen knobs reproduced', flush=True)
pickle.dump(res, open(os.path.join(OUT, 'ctp_all.pkl'), 'wb'))
print('wrote results/v3/r2/ctp_all.pkl')
