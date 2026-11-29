"""Descriptive (secondary) analyses on the fresh split, run AFTER the single confirmatory evaluation
(run_eval_v2.py). Nothing here selects a method or a knob on fresh data: frontiers list every knob of a grid.
Writes results/v2/eval_fresh/describe.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evallib2 import *
from crossfit import C_GRID, PAC_THR

OUT = os.path.join(ROOT, 'results', 'v2', 'eval_fresh')
summ = json.load(open(os.path.join(OUT, 'summary.json')))
res = {}
for m in MODELS:
    for ds in DATASETS:
        T = load_split(m, ds, 'fresh')
        Tl, Tp = node_tables(T, 'last'), node_tables(T, 'pool')
        d = dict(n=T.n)
        d['node_acc'] = {nd: float(Tl[nd]['corr'].mean()) for nd in NODES}
        d['node_acc_pool'] = {nd: float(Tp[nd]['corr'].mean()) for nd in ['d1', 'd2']}
        by = {}
        for lev, nm in enumerate(['split', 'majority', 'unanimous']):
            idx = Tl['a3']['agree'] == lev
            by[nm] = dict(n=int(idx.sum()), a3=float(Tl['a3']['corr'][idx].mean()) if idx.any() else None,
                          v6=float(Tl['v6']['corr'][idx].mean()) if idx.any() else None,
                          d1=float(Tl['d1']['corr'][idx].mean()) if idx.any() else None)
        d['by_agree'] = by
        d['oracle'] = dict(zip(['B1', 'B2', 'B3', 'B4', 'B6', 'B9', 'B12'], oracle_curve(T, [1, 2, 3, 4, 6, 9, 12], 'pool')[0]))
        d['sc_acc'] = T.sc_vote_corr[:, 1:].mean(0).tolist()
        d['cot1'] = float(T.sc_corr_each[:, 0].mean())
        if T.typ == 'mc':
            fc = fast_correct(T); d['fast'] = float(fc.mean())
            # where fast and the 3-vote plurality disagree, who is right
            a3 = Tl['a3']['corr']
            d['fast_vs_a3'] = dict(both=float((fc & a3).mean()), fast_only=float((fc & ~a3).mean()),
                                   a3_only=float((~fc & a3).mean()), neither=float((~fc & ~a3).mean()))
        # frontiers on fresh (every knob; for figures only)
        d['front_pac'] = {f'{c:g}': [[float(t), float(o['corr'].mean()), float(o['calls'].mean()), float(o['gen'].mean())]
                                     for t in PAC_THR for o in [run_pac(T, c, t)]] for c in C_GRID}
        d['front_sc'] = [[k, float(T.sc_vote_corr[:, k].mean()), float(k), float(T.sc_gen[:, :k].sum(1).mean())] for k in range(1, N_SC + 1)]
        # realized FPC behaviour at the frozen knobs
        for B in ['4', '6']:
            Z = np.load(os.path.join(OUT, f'{m}__{ds}__B{B}.npz'))
            calls = Z['pac__calls']
            d[f'pac_calls_hist_B{B}'] = {str(int(k)): int((calls == k).sum()) for k in np.unique(calls)}
            d[f'pac_fast_only_B{B}'] = float((calls == 1).mean()) if T.typ == 'mc' else 0.0
        res[f'{m}__{ds}'] = d
        print(m, ds, 'fast', d.get('fast'), 'cot1', d['cot1'], 'v6', d['node_acc']['v6'], 'd1', d['node_acc']['d1'], flush=True)
allp = []
json.dump(res, open(os.path.join(OUT, 'describe.json'), 'w'), indent=1)
print('written', os.path.join(OUT, 'describe.json'))
