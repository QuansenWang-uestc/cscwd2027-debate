"""v3 frozen pipeline: development outcomes (cross-fitted CTP, all baselines), budget-matched knob selection, and
application of the frozen choices to a target split. Used for the development summary, the MOCK dry run and the
single confirmatory run (code/v3/run_confirm.py)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ctp import *
from budget import select, BASELINES
TAUS = [round(x, 3) for x in np.arange(0.40, 0.99, 0.02)] + [0.99, 0.995, 1.01]
ACT = [0.5, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99]
# scorer fits: (scorer, mode); CTP = avg scorer with knob (mode, tau, cap); CTP-LR / CTP-GBM = single scorers with
# the same knob; CTP-fast / CTP-noFast = avg scorer with the mode forced; CTP-noStop = avg scorer, knob (mode, t).
FITS = {('avg', 'fast'): dict(clf='avg', feat='ext', leaf=100, nofast=False),
        ('avg', 'slow'): dict(clf='avg', feat='ext', leaf=100, nofast=True),
        ('lr', 'fast'): dict(clf='lr', feat='ext', leaf=100, nofast=False),
        ('lr', 'slow'): dict(clf='lr', feat='ext', leaf=100, nofast=True),
        ('gbm', 'fast'): dict(clf='gbm', feat='ext', leaf=100, nofast=False),
        ('gbm', 'slow'): dict(clf='gbm', feat='ext', leaf=100, nofast=True)}
VARIANTS = ['CTP-fast', 'CTP-noFast', 'CTP-LR', 'CTP-GBM']
SCORER = {'CTP': 'avg', 'CTP-LR': 'lr', 'CTP-GBM': 'gbm', 'CTP-fast': 'avg', 'CTP-noFast': 'avg', 'CTP-noStop': 'avg'}
BUDGETS = (2, 3, 4, 6)
TMAX = (2, 3, 4, 6, 8, 12)   # cap on slow votes, part of CTP's knob (tau, cap)
PRIMARY = (2, 4)
SEED = 20261128

def team_order(J):
    return [int(x) for x in np.argsort(-J['corr'].mean(axis=(0, 2)))]

def baseline_outcomes(task, idx, order, fast_member, knobs=None):
    """knobs=None -> every knob; else {method: knob}."""
    best = order[0]; ms, ss = mixed_seq(order), single_seq(best); R = {}
    def want(m, k): return knobs is None or knobs.get(m) == k
    for k in range(1, KMAX + 1):
        if want('SC-single', k): R[('SC-single', k)] = run_vote(task, idx, ss, 'sc', k)
        if want('SC-team', k): R[('SC-team', k)] = run_vote(task, idx, ms, 'sc', k)
    for thr in ACT:
        if want('AC-single', thr): R[('AC-single', thr)] = run_vote(task, idx, ss, 'ac', thr)
        if want('AC-team', thr): R[('AC-team', thr)] = run_vote(task, idx, ms, 'ac', thr)
        if want('Gate-AC', thr): R[('Gate-AC', thr)] = run_gate(task, idx, ms, thr)
    for w in (2, 3, 4):
        if want('ESC-single', w): R[('ESC-single', w)] = run_vote(task, idx, ss, 'esc', w)
        if want('ESC-team', w): R[('ESC-team', w)] = run_vote(task, idx, ms, 'esc', w)
    if want('Fast-best', 0): R[('Fast-best', 0)] = run_fast(task, idx, [fast_member])
    if want('Fast-team', 0): R[('Fast-team', 0)] = run_fast(task, idx, [0, 1, 2])
    return R

def fixed_t(task, idx, trajs, posts, t):
    acc = np.zeros(len(idx)); cost = np.zeros(len(idx)); calls = np.zeros(len(idx))
    for ii, (i, (cands, Xi, av, cst), pz) in enumerate(zip(idx, trajs, posts)):
        a = cands[int(np.argmax(pz[t]))] if cands and pz[t].max() > 0 else None
        acc[ii] = task.correct(i, a); cost[ii] = cst[t]; calls[ii] = t + (3 if cst[0] > 0 else 0)
    return acc, cost, calls

def ctp_dev_outcomes(task, idx, order, folds):
    """Cross-fitted outcomes of every CTP variant. Knob of CTP / CTP-LR / CTP-GBM: (mode, tau, cap); mode 'fast'
    asks every agent for a fast vote first, mode 'slow' skips fast votes. CTP-fast / CTP-noFast force the mode."""
    R = {}; ms = mixed_seq(order)
    for (sc, mode), v in FITS.items():
        trajs = build_traj(task, idx, ms, v['nofast']); posts = [None] * len(idx)
        for f in sorted(set(folds)):
            tr = [j for j in range(len(idx)) if folds[j] != f]; te = [j for j in range(len(idx)) if folds[j] == f]
            clf = fit_scorer(task, [idx[j] for j in tr], [trajs[j] for j in tr], v['clf'], v['feat'], v['leaf'])
            for j, p in zip(te, posteriors(clf, [trajs[j] for j in te], task.typ == 'num')): posts[j] = p
        names = [n for n in ('CTP', 'CTP-LR', 'CTP-GBM') if SCORER[n] == sc]
        for tau in TAUS:
            for cap in TMAX:
                out = run_ctp(task, idx, trajs, posts, tau, cap)
                for n in names: R[(n, (mode, tau, cap))] = out
                if sc == 'avg': R[('CTP-fast' if mode == 'fast' else 'CTP-noFast', (mode, tau, cap))] = out
        if sc == 'avg':
            for t in range(KMAX + 1): R[('CTP-noStop', (mode, t))] = fixed_t(task, idx, trajs, posts, t)
    return R

def ctp_target_outcomes(task_dev, task_tg, order, knobs):
    """fit every scorer on all development questions, apply with the frozen knobs to the target."""
    R = {}; ms = mixed_seq(order); di = list(range(task_dev.n)); ti = list(range(task_tg.n))
    for (sc, mode), v in FITS.items():
        tr_d = build_traj(task_dev, di, ms, v['nofast'])
        clf = fit_scorer(task_dev, di, tr_d, v['clf'], v['feat'], v['leaf'])
        tr_t = build_traj(task_tg, ti, ms, v['nofast']); posts = posteriors(clf, tr_t, task_tg.typ == 'num')
        for (m, k) in knobs:
            if m not in SCORER or SCORER[m] != sc or k[0] != mode: continue
            if m == 'CTP-noStop': R[(m, k)] = fixed_t(task_tg, ti, tr_t, posts, k[1])
            else: R[(m, k)] = run_ctp(task_tg, ti, tr_t, posts, k[1], k[2])
        if sc == 'avg':
            R['_curve_' + mode] = {(tau, cap): run_ctp(task_tg, ti, tr_t, posts, tau, cap) for tau in TAUS for cap in TMAX}
    return R

def best_fast_member(task, idx):
    return int(np.argmax([run_fast(task, idx, [m])[0].mean() for m in range(3)]))

def dev_all(J, fast_dirs, splits=('dev', 'test', 'fresh')):
    task = Task(J, fast_dirs, splits); order = team_order(J); idx = list(range(task.n))
    folds = list(np.random.default_rng(SEED).permutation(task.n) % 5)
    fm = best_fast_member(task, idx)
    R = baseline_outcomes(task, idx, order, fm); R.update(ctp_dev_outcomes(task, idx, order, folds))
    cot1 = float(np.mean([task.T[i, m, 0] for i in idx for m in range(3)]))
    return task, dict(R=R, order=order, fast_member=fm, cot1=cot1, n=task.n)

def freeze(devres):
    """budget-matched choices per task and budget; strongest baseline by pooled development accuracy."""
    out = {}
    for B in BUDGETS:
        sel = {ds: select(d['R'], d['cot1'], B) for ds, d in devres.items()}
        names = [n for n in BASELINES + ['CTP'] + VARIANTS + ['CTP-noStop'] if all(n in sel[ds] for ds in devres)]
        pooled = {n: float(np.mean([sel[ds][n][1] for ds in devres])) for n in names}
        base = [n for n in names if n in BASELINES]
        sb = max(base, key=lambda n: pooled[n])
        per_task = {ds: max([n for n in BASELINES if n in sel[ds]], key=lambda n: (sel[ds][n][1], -sel[ds][n][2])) for ds in devres}
        out[B] = dict(best_per_task=per_task,
                      best_per_task_dev=float(np.mean([sel[ds][per_task[ds]][1] for ds in devres])),
                      knobs={ds: {n: sel[ds][n][0] for n in sel[ds]} for ds in devres}, names=names,
                      dev_acc={ds: {n: sel[ds][n][1] for n in sel[ds]} for ds in devres},
                      dev_cost={ds: {n: sel[ds][n][2] for n in sel[ds]} for ds in devres},
                      pooled_dev=pooled, strongest=sb)
    return out
