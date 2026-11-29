"""v2 design selection on DEVELOPMENT data only: 5-fold cross-fitting inside each (model, dataset) development set
(old dev + old test). For every method, the knob is chosen on 4 folds (highest accuracy with mean calls <= B; ties ->
lower cost) and applied to the held-out fold; the strongest baseline is chosen per fold the same way (highest
calibration accuracy among the registered v1 baselines). Usage: crossfit.py [--methods a,b] [--budgets 4,6]"""
import argparse, os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib2 import *
import evallib2 as E

C_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
PAC_THR = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999]


def grid(name, fitS):
    if name == 'pac':
        return [((c, t), (lambda c, t: lambda S: run_pac(S, c, t))(c, t)) for c in C_GRID for t in PAC_THR]
    if name == 'pac_k1':     # no fast-only stop: at least one CoT sample
        return [((c, t), (lambda c, t: lambda S: run_pac(S, c, t, kmin=1))(c, t)) for c in C_GRID for t in PAC_THR]
    if name == 'pact':       # temperature of the fast agent fitted by maximum likelihood on the calibration data
        tau = fit_tau(fitS)
        return [((c, t, tau), (lambda c, t: lambda S: run_pac(S, c, t, tau=tau))(c, t)) for c in C_GRID for t in PAC_THR]
    if name == 'pact_k1':
        tau = fit_tau(fitS)
        return [((c, t, tau), (lambda c, t: lambda S: run_pac(S, c, t, kmin=1, tau=tau))(c, t)) for c in C_GRID for t in PAC_THR]
    if name == 'fast':       # fast agent alone (direct answer, 1 call); multiple choice only
        if fitS.typ != 'mc':
            return []
        return [(1, lambda S: outcome(fast_correct(S), np.ones(S.n), np.ones(S.n), S.fast_ntok + 1))]
    if name == 'old':        # frozen v1 controller (code/frozen.json: ours = ours_pool_bud)
        return method_grid('ours_pool_bud', fitS)
    return method_grid(name, fitS)


def select(name, calS, B):
    best = None
    budget_mode = name == 'old'
    for knob, runner in grid(name, calS):
        o = runner(calS); acc, cost = o['corr'].mean(), o['calls'].mean()
        if cost <= B + 1e-9:
            key = (acc, -cost)
            if budget_mode:
                return knob, runner, acc, cost
            if best is None or key > best[0]:
                best = (key, knob, runner, acc, cost)
    return None if best is None else best[1:]


def crossfit(S, methods, B, seed=0):
    folds = np.array_split(np.random.default_rng(seed).permutation(S.n), 5)
    out = {m: np.zeros(S.n, bool) for m in methods + ['best_base']}
    calls = {m: np.zeros(S.n) for m in methods + ['best_base']}
    knobs = {m: [] for m in methods + ['best_base']}
    for f in range(5):
        te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
        calS, teS = S.subset(tr), S.subset(te)
        cal_acc = {}
        for m in methods:
            r = select(m, calS, B)
            if r is None:
                out[m][te] = False; calls[m][te] = np.nan; continue
            knob, runner, acc, cost = r
            o = runner(teS); out[m][te] = o['corr']; calls[m][te] = o['calls']; knobs[m].append(knob); cal_acc[m] = (acc, -cost)
        base = [m for m in methods if m in BASELINES and m in cal_acc]
        bb = max(base, key=lambda m: cal_acc[m])
        out['best_base'][te] = out[bb][te]; calls['best_base'][te] = calls[bb][te]; knobs['best_base'].append(bb)
    return out, calls, knobs


def boot_ci(diffs_per_setting, n_boot=10000, seed=0):
    """Pooled mean of per-setting accuracy differences; paired bootstrap over questions within each setting."""
    rng = np.random.default_rng(seed)
    pt = np.mean([d.mean() for d in diffs_per_setting])
    bs = np.zeros(n_boot)
    for d in diffs_per_setting:
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        bs += d[idx].mean(1)
    bs /= len(diffs_per_setting)
    return 100 * pt, 100 * np.quantile(bs, 0.025), 100 * np.quantile(bs, 0.975)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='single,sc,ac,esc,debate,unanimity,down,old,pac,pac_k1')
    ap.add_argument('--budgets', default='4,6'); ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--datasets', default=','.join(DATASETS)); ap.add_argument('--out', default=''); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    methods = a.methods.split(','); budgets = [float(b) for b in a.budgets.split(',')]
    res = {}
    for m in a.models.split(','):
        for ds in a.datasets.split(','):
            t0 = time.time(); S = load_dev(m, ds)
            for B in budgets:
                o, c, k = crossfit(S, methods, B, seed=a.seed)
                res[(m, ds, B)] = (o, c, k)
                print(f'{m} {ds} n={S.n} B={B:g} ' + ' '.join(f'{x}={100*o[x].mean():.1f}/{np.nanmean(c[x]):.2f}' for x in o),
                      '| base:', k['best_base'], f'({time.time()-t0:.0f}s)', flush=True)
    for B in budgets:
        for x in methods:
            if x in BASELINES and x != 'ac':
                continue
            d = [(res[key][0][x].astype(float) - res[key][0]['best_base'].astype(float)) for key in res if key[2] == B]
            pt, lo, hi = boot_ci(d)
            print(f'B={B:g} {x} - best_base: {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]  per-setting',
                  np.round([100 * v.mean() for v in d], 1), flush=True)
    if a.out:
        import pickle
        pickle.dump(res, open(a.out, 'wb'))
