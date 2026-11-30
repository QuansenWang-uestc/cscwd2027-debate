"""Freeze CTP4 and every baseline on the v4 development data (old development questions + v3 held-out questions).
  * CTP4: 5-fold cross-fitted (OOF) outcomes of every sequence variant and knob (seed 20261129 + task index), exactly
    as in code/v4/cv_dev.py; knob per task and budget = best OOF development accuracy with mean cost <= B*cot1.
  * baselines (old + round-2 label-using ones, code/v4/baselines4.py): every knob on the development data, same rule.
  * Best-base+ (per task, the baseline with the best development accuracy under the rule) and Strongest+ (the baseline
    with the best pooled development accuracy).
Writes results/v4/frozen_v4.json (knobs) and results/v4/frozen_v4_dev.pkl (development outcomes)."""
import os, sys, json, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp4 import *
import baselines4 as BL4
sys.path.insert(0, V3)
from budget import select
OUT = os.path.join(ROOT, 'results', 'v4'); os.makedirs(OUT, exist_ok=True)
FZ3 = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
Jd = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
labels = {r['id']: r['answer'] for r in map(json.loads, open(os.path.join(ROOT, 'data', 'heldout_sealed', 'labels.jsonl')))}
OLD = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC']
NEW = ['WV', 'FCC', 'CISC', 'Gate+']; BASE = OLD + NEW
TASKS = ['gsm8k', 'arc', 'mmlu']; BUD = [2, 3, 4, 6]; PRIMARY = [2, 4]; K = 5; SEED = 20261129

def dev_task(ds):
    td = Task(Jd[ds], [os.path.join(ROOT, 'results', 'v3', 'fast')], ('dev', 'test', 'fresh'))
    Jh = build(ds, ('heldout',), gendir=os.path.join(ROOT, 'results', 'v3', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v3', 'fast_heldout')], ('heldout',), labels=labels)
    td.LP = Jd[ds]['lp']; th.LP = Jh['lp']
    # build() has no labels, so Jh['corr'] is all zero; score the held-out slow votes with the labels instead
    # (bug fixed 2026-11-29 17:50 before the fresh labels were opened: WV slow weights came out negative)
    Jh = dict(Jh); Jh['corr'] = np.array([[[th.correct(i, th.P[i, m, k]) for k in range(th.P.shape[2])] for m in range(3)]
                                          for i in range(th.n)], dtype=np.asarray(Jd[ds]['corr']).dtype)
    J = {k: np.concatenate([Jd[ds][k], Jh[k]]) for k in ('ng', 'lp', 'corr')}
    return td, merge_tasks(td, th), J

if __name__ == '__main__':
    t0 = time.time(); dev = {}; frozen = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                                             tasks={}, budgets={}, primary=PRIMARY, k_folds=K, seed=SEED)
    for ds in TASKS:
        meta = FZ3['tasks'][ds]; order = meta['order']; fm = meta['fast_member']
        td, task, J = dev_task(ds); forder = [int(x) for x in fast_order(fm, fast_accs(td))]
        folds = np.random.default_rng(SEED + TASKS.index(ds)).permutation(task.n) % K
        R = {}
        for var in VARIANTS[task.typ]:
            trajs, nf, smin, cols = variant_trajs(task, var, order, forder); posts = [None] * task.n
            for f in range(K):
                tr = [i for i in range(task.n) if folds[i] != f]
                mdl = fit(task, tr, [trajs[i] for i in tr], cols)
                for i in np.flatnonzero(folds == f): posts[i] = post(mdl, trajs[i], task.typ == 'num')
            PM, CO, CS, NFS = summarize(task, range(task.n), trajs, posts)
            for k in all_knobs(var, nf):
                a, c, t = knob_eval(PM, CO, CS, nf, smin, *k[1:], return_t=True); R[('CTP4', k)] = (a, c, t)
            print(ds, var, round(time.time() - t0), 's', flush=True)
        q = BL4.Q(task, J, order, fm); wts = BL4.weights(J, q)
        for k, v in BL4.all_baselines(q, wts).items(): R[k] = v
        dev[ds] = dict(R=R, n=task.n, folds=folds)
        frozen['tasks'][ds] = dict(order=order, fast_member=fm, fast_order=forder, cot1=meta['cot1'], n_dev=task.n,
                                   wv_weights=dict(slow=wts[0], fast=wts[1]), cot1_out=float(J['ng'].mean()))
    for B in BUD:
        kn = {ds: {} for ds in TASKS}; dacc = {ds: {} for ds in TASKS}; dcost = {ds: {} for ds in TASKS}
        for ds in TASKS:
            s = select({k: v for k, v in dev[ds]['R'].items()}, frozen['tasks'][ds]['cot1'], B)
            for m, (k, a, c) in s.items(): kn[ds][m] = k; dacc[ds][m] = float(a); dcost[ds][m] = float(c / frozen['tasks'][ds]['cot1'])
        bpt = {ds: max([m for m in BASE if m in kn[ds]], key=lambda m: (dacc[ds][m], -dcost[ds][m])) for ds in TASKS}
        pooled = [m for m in BASE if all(m in kn[ds] for ds in TASKS)]
        strongest = max(pooled, key=lambda m: np.mean([dacc[ds][m] for ds in TASKS]))
        frozen['budgets'][B] = dict(knobs=kn, dev_acc=dacc, dev_cost=dcost, best_per_task=bpt, strongest=strongest,
                                    pooled_baselines=pooled,
                                    dev_pooled={m: float(np.mean([dacc[ds][m] for ds in TASKS])) for m in pooled + ['CTP4']})
        print(f"B={B}: CTP4 dev {frozen['budgets'][B]['dev_pooled']['CTP4']*100:.2f} knobs {[kn[ds]['CTP4'] for ds in TASKS]} | "
              f"best per task {bpt} {np.mean([dacc[ds][bpt[ds]] for ds in TASKS])*100:.2f} | strongest {strongest} "
              f"{frozen['budgets'][B]['dev_pooled'][strongest]*100:.2f}", flush=True)
    json.dump(frozen, open(os.path.join(OUT, 'frozen_v4.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    pickle.dump(dev, open(os.path.join(OUT, 'frozen_v4_dev.pkl'), 'wb'))
    print('wrote results/v4/frozen_v4.json', round(time.time() - t0), 's')
