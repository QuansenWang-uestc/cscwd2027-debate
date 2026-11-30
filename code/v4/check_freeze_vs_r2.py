"""Consistency check of the frozen v4 development outcomes (results/v4/frozen_v4_dev.pkl) against the independently
generated round-2 baseline outcomes (results/v3/r2/baselines.pkl, v3 dev + v3 held-out concatenated): every baseline knob
that does not depend on the WV weights must give identical correctness and cost. WV differs by design (weights now from
the pooled development data). Prints mismatches; exit 1 if any."""
import os, pickle, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
D = pickle.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_dev.pkl'), 'rb'))
BL = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'r2', 'baselines.pkl'), 'rb'))
bad = 0; n = 0; wv = 0
for ds in ('gsm8k', 'arc', 'mmlu'):
    R = D[ds]['R']; B = BL[ds]['res']
    for k in B['ho']:
        if k[0] in ('CTP', 'CTP4') or k not in R: continue
        a = np.concatenate([B['dev'][k][0], B['ho'][k][0]]); c = np.concatenate([B['dev'][k][1], B['ho'][k][1]])
        same = np.array_equal(np.asarray(a, float), np.asarray(R[k][0], float)) and np.allclose(c, R[k][1])
        if k[0] == 'WV': wv += (not same); continue
        n += 1
        if not same: bad += 1; print('MISMATCH', ds, k, np.mean(a), np.mean(R[k][0]))
    print(ds, 'checked', n, 'mismatches', bad, '| WV knobs that differ (expected):', wv, flush=True)
sys.exit(1 if bad else 0)
