"""v2 confirmatory evaluation (experiments/preregistration_v2.md). Run ONCE on the fresh split after the
preregistration. For every (model, dataset) and budget B in {4, 6}: every method's knob is selected on the
DEVELOPMENT data (old dev + old test; highest dev accuracy with dev mean calls <= B, ties -> lower cost; the frozen
v1 controller keeps its frozen budget rule), then applied once to the fresh split. Saves per-question outcomes and
paired statistics. Usage: run_eval_v2.py [--target fresh] [--out results/v2/eval_fresh]
(--target dev_selfcheck applies the dev-selected knobs to the dev data itself: a code check only, not a result)."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib2 import *
from crossfit import grid, select

FROZEN2 = json.load(open(os.path.join(os.path.dirname(__file__), 'frozen_v2.json')))
METHOD = FROZEN2['method']                      # 'pac'
BASE = FROZEN2['baselines']                     # registered v1 baselines
OLD = FROZEN2['old_design']                     # 'old' = frozen v1 controller (ours_pool_bud)
ABL = FROZEN2['ablations']
BUDGETS = FROZEN2['budgets']
NB = 10000


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def perm_p(d, rng):
    if np.all(d == 0):
        return 1.0
    s = rng.choice([-1.0, 1.0], (NB, len(d)))
    return float((np.sum(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (NB + 1))


def boot(d, rng):
    b = d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--target', default='fresh')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'v2', 'eval_fresh'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    methods = [METHOD] + BASE + [OLD] + ABL
    summary = dict(target=a.target, created=time.strftime('%Y-%m-%d %H:%M:%S'), frozen=FROZEN2, settings={})
    per = {}
    for m in MODELS:
        for ds in DATASETS:
            dev = load_dev(m, ds)
            tgt = dev if a.target == 'dev_selfcheck' else load_split(m, ds, a.target)
            S_info = dict(n_dev=dev.n, n_target=tgt.n, target_path=tgt.path, budgets={})
            for B in BUDGETS:
                info, Z = {}, {}
                for meth in methods:
                    r = select(meth, dev, B)
                    if r is None:
                        continue
                    knob, runner, dacc, dcost = r
                    o = runner(tgt)
                    info[meth] = dict(knob=knob if not isinstance(knob, tuple) else list(knob), dev_acc=float(dacc),
                                      dev_calls=float(dcost), acc=float(o['corr'].mean()), calls=float(o['calls'].mean()),
                                      gen=float(o['gen'].mean()), tot=float(o['tot'].mean()))
                    for k in ['corr', 'calls', 'gen', 'tot']:
                        Z[f'{meth}__{k}'] = np.asarray(o[k])
                cand = [x for x in BASE if x in info]
                best = max(cand, key=lambda x: (info[x]['dev_acc'], -info[x]['dev_calls']))
                info['best_base'] = dict(which=best)
                np.savez_compressed(os.path.join(a.out, f'{m}__{ds}__B{B}.npz'), **Z)
                S_info['budgets'][str(B)] = info
                per[(m, ds, B)] = (Z, best)
                print(f'{m} {ds} B={B} n={tgt.n} best_base={best} ' +
                      ' '.join(f"{x}={100*info[x]['acc']:.1f}/{info[x]['calls']:.2f}" for x in methods if x in info), flush=True)
            summary['settings'][f'{m}__{ds}'] = S_info
    # ---- statistics (paired over questions; pooled = mean of the 9 per-setting differences)
    rng = np.random.default_rng(20261123)
    stats = {}
    for B in BUDGETS:
        comps = ['best_base'] + BASE + [OLD] + ABL
        pooled = {c: [] for c in comps}
        for (m, ds, BB), (Z, best) in per.items():
            if BB != B:
                continue
            ours = Z[f'{METHOD}__corr'].astype(float); ent = {}; ps = []; base_avail = []
            for c in comps:
                src = best if c == 'best_base' else c
                if f'{src}__corr' not in Z:
                    continue
                d = ours - Z[f'{src}__corr'].astype(float)
                lo, hi = boot(d, rng); p = perm_p(d, rng)
                ent[c] = dict(delta=float(d.mean()), lo=lo, hi=hi, p=p,
                              dcalls=float((Z[f'{METHOD}__calls'] - Z[f'{src}__calls']).mean()))
                if c in BASE:
                    ps.append(p); base_avail.append(c)
                pooled[c].append(d)
            for c, adj in zip(base_avail, holm(np.array(ps))):
                ent[c]['p_holm'] = float(adj)
            ent['best_base']['which'] = best
            stats[f'{m}__{ds}__B{B}'] = ent
        for c, ds_list in pooled.items():
            if len(ds_list) != len(MODELS) * len(DATASETS):
                continue
            pt = float(np.mean([d.mean() for d in ds_list])); bs = np.zeros(NB)
            for d in ds_list:
                bs += d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
            bs /= len(ds_list)
            stats[f'pooled__B{B}__{c}'] = dict(delta=pt, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                              n_settings=len(ds_list))
            print(f'POOLED B={B} {METHOD} - {c}: {100*pt:+.2f} [{100*np.percentile(bs, 2.5):+.2f}, {100*np.percentile(bs, 97.5):+.2f}]', flush=True)
    summary['stats'] = stats
    # ---- pre-registered decision
    ok = {B: stats[f'pooled__B{B}__best_base']['lo'] > 0 for B in BUDGETS}
    summary['decision'] = dict(criterion=FROZEN2['success_criterion'],
                               lower_bounds={str(B): stats[f'pooled__B{B}__best_base']['lo'] for B in BUDGETS},
                               passed=bool(all(ok.values())))
    print('DECISION', json.dumps(summary['decision']), flush=True)
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
