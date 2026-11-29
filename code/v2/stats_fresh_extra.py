"""Secondary (descriptive) paired statistics on the fresh split, after the single confirmatory run: the analysed v1
controller ('old') against the baselines, with the same bootstrap as run_eval_v2.py (10,000 resamples per setting,
pooled = mean of the 9 per-setting differences). Writes results/v2/eval_fresh/stats_extra.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib2 import MODELS, DATASETS, ROOT
OUT = os.path.join(ROOT, 'results', 'v2', 'eval_fresh')
S = json.load(open(os.path.join(OUT, 'summary.json')))
NB = 10000; rng = np.random.default_rng(20261124)
res = {}
for B in [4, 6]:
    for meth, comps in [('old', ['best_base', 'single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down'])]:
        for c in comps:
            ds_list = []
            for m in MODELS:
                for d in DATASETS:
                    Z = np.load(os.path.join(OUT, f'{m}__{d}__B{B}.npz'))
                    src = S['settings'][f'{m}__{d}']['budgets'][str(B)]['best_base']['which'] if c == 'best_base' else c
                    if f'{src}__corr' not in Z.files:
                        continue
                    ds_list.append(Z[f'{meth}__corr'].astype(float) - Z[f'{src}__corr'].astype(float))
            if len(ds_list) != 9:
                continue
            pt = np.mean([x.mean() for x in ds_list]); bs = np.zeros(NB)
            for x in ds_list:
                bs += x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
            bs /= 9
            res[f'pooled__B{B}__{meth}-{c}'] = dict(delta=float(pt), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            print(f'B={B} {meth} - {c}: {100*pt:+.2f} [{100*np.percentile(bs,2.5):+.2f}, {100*np.percentile(bs,97.5):+.2f}]')
json.dump(res, open(os.path.join(OUT, 'stats_extra.json'), 'w'), indent=1)
