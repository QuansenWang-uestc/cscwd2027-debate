"""Paired statistics on saved per-question test outcomes: bootstrap CIs (10,000 resamples), sign-flip permutation
p-values (10,000), Holm correction within each (setting, budget) over the baselines. Writes results/stats.json."""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib import BASELINES
OUT = os.environ.get('C1_RESULTS', os.path.join(os.path.dirname(__file__), '..', 'results'))
FROZEN = json.load(open(os.path.join(os.path.dirname(__file__), 'frozen.json')))
ABL = [k for k in FROZEN['variants'] if k != 'ours']
NB = 10000


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def boot_ci(d, rng):
    n = len(d); idx = rng.integers(0, n, (NB, n))
    b = d[idx].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def perm_p(d, rng):
    if np.all(d == 0):
        return 1.0
    s = rng.choice([-1.0, 1.0], (NB, len(d)))
    null = np.abs((s * d).mean(1))
    return float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (NB + 1))


def main(models, datasets=('gsm8k', 'arc', 'mmlu'), budgets=(4, 6)):
    rng = np.random.default_rng(12345)
    res = {}
    for B in budgets:
        pooled = {}
        for model in models:
            for ds in datasets:
                summ = json.load(open(os.path.join(OUT, 'eval', f'{model}__{ds}.json')))
                Z = np.load(os.path.join(OUT, 'eval', f'{model}__{ds}__B{B}.npz'))
                info = summ['budgets'][str(B)]
                best = info['best_base']['which']
                ours = Z['ours__corr'].astype(float)
                entry = {}
                comps = [m for m in BASELINES if f'{m}__corr' in Z.files]
                ps = []
                abl = [m for m in ABL if f'{m}__corr' in Z.files]
                for m in comps + abl:
                    d = ours - Z[f'{m}__corr'].astype(float)
                    dc = Z['ours__calls'] - Z[f'{m}__calls']
                    lo, hi = boot_ci(d, rng); p = perm_p(d, rng)
                    entry[m] = dict(delta=float(d.mean()), lo=lo, hi=hi, p=p, dcalls=float(dc.mean()))
                    if m in comps:
                        ps.append(p)
                adj = holm(np.array(ps))
                for m, a in zip(comps, adj):
                    entry[m]['p_holm'] = float(a)
                entry['best_base'] = dict(entry[best], which=best)
                res[f'{model}__{ds}__B{B}'] = entry
                for m in comps + abl + ['best_base']:
                    src = Z[f'{best if m == "best_base" else m}__corr'].astype(float)
                    pooled.setdefault(m, []).append(ours - src)
        for m, ds_list in pooled.items():
            if len(ds_list) != len(models) * len(datasets):
                continue      # pooled numbers only for comparisons available in every setting
            pt = float(np.mean([d.mean() for d in ds_list]))
            boots = np.zeros(NB)
            for d in ds_list:
                boots += d[rng.integers(0, len(d), (NB, len(d)))].mean(1)
            boots /= len(ds_list)
            res[f'pooled__B{B}__{m}'] = dict(delta=pt, lo=float(np.percentile(boots, 2.5)),
                                            hi=float(np.percentile(boots, 97.5)), n_settings=len(ds_list))
    with open(os.path.join(OUT, 'stats.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for B in budgets:
        print(B, {m: round(res[f'pooled__B{B}__{m}']['delta'] * 100, 2) for m in ['best_base'] + BASELINES + ABL if f'pooled__B{B}__{m}' in res})


if __name__ == '__main__':
    main(sys.argv[1:])
