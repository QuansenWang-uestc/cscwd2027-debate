"""v4 development harness. Development data = old development questions + the v3 held-out questions (5,272).
Question-level 5-fold cross-validation (per task, seed 20261129):
  * CTP variants: scorer fitted on the other 4 folds -> out-of-fold (OOF) posteriors for every question.
  * every method (CTP variants and all baselines, old and new): for test fold f, the knob is chosen with the frozen
    budget rule (mean cost <= B*cot1, best mean accuracy) on the OOF outcomes of the other folds, then evaluated on f.
  * Best-base+: per fold and task, the baseline with the best training accuracy under the rule.
Usage: cv_dev.py TAG [variants...]   -> results/v4/dev/cv_TAG.json"""
import os, sys, json, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp4 import *
from ctp import FEATS
sys.path.insert(0, V3)
from pipeline import TAUS, TMAX
from budget import boot_diff
TAG = sys.argv[1]; VARS = sys.argv[2:] or ['F1', 'S', 'V3F', 'V3S', 'SGL']
OUT = os.path.join(ROOT, 'results', 'v4', 'dev'); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
Jd = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
labels = {r['id']: r['answer'] for r in map(json.loads, open(os.path.join(ROOT, 'data', 'heldout_sealed', 'labels.jsonl')))}
BL = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'r2', 'baselines.pkl'), 'rb'))
OLD = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC']
NEW = ['WV', 'FCC', 'CISC', 'Gate+']; BASE = OLD + NEW
K = 5; BUD = [2, 3, 4, 6]; TASKS = os.environ.get('CV_TASKS', 'gsm8k,arc,mmlu').split(',')

def fold_sums(a, folds):
    return np.bincount(folds, a, K)

def load(ds):
    td = Task(Jd[ds], [os.path.join(ROOT, 'results', 'v3', 'fast')], ('dev', 'test', 'fresh'))
    Jh = build(ds, ('heldout',), gendir=os.path.join(ROOT, 'results', 'v3', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v3', 'fast_heldout')], ('heldout',), labels=labels)
    td.LP = Jd[ds]['lp']; th.LP = Jh['lp']
    return td, th, merge_tasks(td, th)

def ctp_outcomes(task, ds, var, folds, order, forder):
    """OOF posteriors for one CTP variant -> {knob: (acc, cost)} plus step arrays"""
    idx = list(range(task.n)); open_set = task.typ == 'num'
    cache = os.path.join(OUT, 'oof', f'{ds}_{var}.npz')
    if os.environ.get('CV_CACHE') and os.path.exists(cache):          # reuse OOF posteriors (same scorer and features)
        z = np.load(cache); PM, CO, CS = z['PM'], z['CO'], z['CS']; nf, smin = int(z['nf']), int(z['smin'])
    else:
        trajs, nf, smin, cols = variant_trajs(task, var, order, forder)
        posts = [None] * task.n
        for f in range(K):
            tr = [i for i in idx if folds[i] != f]; te = [i for i in idx if folds[i] == f]
            mdl = fit(task, tr, [trajs[i] for i in tr], cols)
            for i in te: posts[i] = post(mdl, trajs[i], open_set)
        PM, CO, CS, NFS = summarize(task, idx, trajs, posts)
        os.makedirs(os.path.dirname(cache), exist_ok=True); np.savez(cache, PM=PM, CO=CO, CS=CS, nf=nf, smin=smin)
    R = {}
    for k in all_knobs(var, nf): R[k] = knob_eval(PM, CO, CS, nf, smin, *k[1:])
    return R, dict(PM=PM, CO=CO, CS=CS)

def select_cv(R, folds, unit, B):
    """per fold: best knob on the other folds -> per-question outcome vector and chosen knobs"""
    n = len(folds); nk = np.bincount(folds, minlength=K)
    keys = list(R); A = np.array([fold_sums(R[k][0], folds) for k in keys]); C = np.array([fold_sums(R[k][1], folds) for k in keys])
    acc = np.zeros(n); cost = np.zeros(n); chosen = []; trainacc = []
    for f in range(K):
        ntr = n - nk[f]; ta = (A.sum(1) - A[:, f]) / ntr; tc = (C.sum(1) - C[:, f]) / ntr
        ok = tc <= B * unit
        if not ok.any(): return None
        sc = np.where(ok, ta, -np.inf); best = np.flatnonzero(sc >= sc.max() - 1e-12)
        j = best[np.argmin(tc[best])]; m = folds == f
        acc[m] = R[keys[j]][0][m]; cost[m] = R[keys[j]][1][m]; chosen.append(keys[j]); trainacc.append(ta[j])
    return acc, cost, chosen, float(np.mean(trainacc))

t0 = time.time(); per = {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; order = meta['order']; fm = meta['fast_member']
    td, th, task = load(ds)
    facc = fast_accs(td)
    forder = fast_order(fm, facc)
    folds = np.random.default_rng(20261129 + TASKS.index(ds)).permutation(task.n) % K
    # baselines: concatenation of the r2 dev and held-out per-question outcomes (same question order as merge_tasks)
    RB = {k: (np.concatenate([BL[ds]['res']['dev'][k][0], BL[ds]['res']['ho'][k][0]]),
              np.concatenate([BL[ds]['res']['dev'][k][1], BL[ds]['res']['ho'][k][1]]))
          for k in BL[ds]['res']['ho'] if k[0] in BASE}
    RC = {}
    for var in VARS:
        if var not in VARIANTS[task.typ]: continue
        R, _ = ctp_outcomes(task, ds, var, folds, order, forder); RC.update(R)
        print(ds, var, 'done', round(time.time() - t0), 's', flush=True)
    per[ds] = dict(RB=RB, RC=RC, folds=folds, unit=meta['cot1'], n=task.n)

res = {}
groups = np.concatenate([[ds] * per[ds]['n'] for ds in TASKS])
for B in BUD:
    vec = {}; info = {}
    def pooled(name, getter):
        out = [getter(ds) for ds in TASKS]
        if any(o is None for o in out): return
        vec[name] = np.concatenate([o[0] for o in out])
        info[name] = dict(acc=float(np.mean([o[0].mean() for o in out])),
                          cost=float(np.mean([o[1].mean() / per[ds]['unit'] for o, ds in zip(out, TASKS)])),
                          per_task={ds: dict(acc=float(o[0].mean()), cost=float(o[1].mean() / per[ds]['unit']),
                                             knobs=[str(c) for c in o[2]]) for o, ds in zip(out, TASKS)})
    sel = {ds: {} for ds in TASKS}
    for ds in TASKS:
        P = per[ds]
        for m in BASE:
            sel[ds][m] = select_cv({k: v for k, v in P['RB'].items() if k[0] == m}, P['folds'], P['unit'], B)
        sel[ds]['CTP4'] = select_cv(P['RC'], P['folds'], P['unit'], B)
        sel[ds]['CTP3'] = select_cv({k: v for k, v in P['RC'].items() if k[0] in ('V3F', 'V3S')}, P['folds'], P['unit'], B)
        for v in VARS:
            if any(k[0] == v for k in P['RC']): sel[ds]['CTP4-' + v] = select_cv({k: x for k, x in P['RC'].items() if k[0] == v}, P['folds'], P['unit'], B)
        # Best-base+: per fold, baseline with the best training accuracy
        folds = P['folds']; acc = np.zeros(P['n']); cost = np.zeros(P['n']); ch = []
        for f in range(K):
            cands = []
            for m in BASE:
                s = sel[ds][m]
                if s is None: continue
                # training accuracy of method m's fold-f choice
                k = s[2][f]; R = P['RB'][k]; mtr = folds != f
                cands.append((R[0][mtr].mean(), -R[1][mtr].mean(), m, k))
            a_, c_, m, k = max(cands); msk = folds == f
            acc[msk] = P['RB'][k][0][msk]; cost[msk] = P['RB'][k][1][msk]; ch.append((m, k))
        sel[ds]['Best-base+'] = (acc, cost, ch, None)
    names = set.intersection(*[set(k for k, v in sel[ds].items() if v is not None) for ds in TASKS])
    for m in sorted(names): pooled(m, lambda ds: sel[ds][m])
    for m in list(vec):
        if m != 'CTP4':
            p, lo, hi = boot_diff(vec['CTP4'], vec[m], groups, nb=2000); info[m]['d_ctp4'] = [float(p), float(lo), float(hi)]
    res[B] = info
    top = sorted([m for m in info if m in BASE or m == 'Best-base+'], key=lambda m: -info[m]['acc'])[:4]
    print(f"B={B}: CTP4 {info['CTP4']['acc']*100:.2f} ({info['CTP4']['cost']:.2f}) | CTP3 {info['CTP3']['acc']*100:.2f} d={[round(x*100,2) for x in info['CTP3']['d_ctp4']]} | "
          + ' | '.join(f"{m} {info[m]['acc']*100:.2f} d={[round(x*100,2) for x in info[m]['d_ctp4']]}" for m in top), flush=True)
    print('     variants:', ' '.join(f"{m}:{info[m]['acc']*100:.2f}" for m in info if m.startswith('CTP4-')),
          '| per task CTP4', {ds: round(info['CTP4']['per_task'][ds]['acc'] * 100, 1) for ds in TASKS},
          'BB+', {ds: round(info['Best-base+']['per_task'][ds]['acc'] * 100, 1) for ds in TASKS}, flush=True)
json.dump(res, open(os.path.join(OUT, f'cv_{TAG}.json'), 'w'), indent=1)
pickle.dump({ds: dict(RC=per[ds]['RC'], folds=per[ds]['folds']) for ds in TASKS}, open(os.path.join(OUT, f'cv_{TAG}_ctp.pkl'), 'wb'))
print('done', round(time.time() - t0), 's')
