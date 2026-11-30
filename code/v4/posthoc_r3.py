"""Post hoc analyses after the v4 confirmatory run (fresh labels already unsealed; nothing here changes the frozen
knobs or the confirmatory result).
  (A) Composite baseline FCC->WV: return the fast answer (best agent or team product of experts) when its confidence
      reaches gamma, otherwise run the weighted vote WV (slow votes only, or fast + slow votes) with margin theta and cap.
      Knob grid = FCC confidence grid x WV grid (plus WV alone). Knob per task and budget chosen on the development data
      by the same rule as every method (best development accuracy with mean cost <= B slow-vote units), then evaluated
      once on the fresh questions and compared, paired, with the frozen CTP4 knob.
  (B) Spend-matched CTP: per task, CTP4's knob is re-selected on its cross-fitted development outcomes with the cap set
      to the realised development spend of baseline X at budget B (X = best baseline per task, FCC, WV), then evaluated
      on the fresh questions and compared with X at its frozen knob.
Output: results/v4/posthoc_r3/posthoc_r3.json"""
import os, sys, json, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp4 import *
import baselines4 as BL4
from freeze_v4 import dev_task, TASKS
sys.path.insert(0, V3)
from budget import select, boot_diff
OUT = os.path.join(ROOT, 'results', 'v4', 'posthoc_r3'); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
labels = {r['id']: r['answer'] for f in ('v4_sealed', 'v4x_sealed', 'v4y_sealed') for r in map(json.loads, open(os.path.join(ROOT, 'data', f, 'labels.jsonl')))}
SPLITS = ('v4', 'v4x', 'v4y'); K_ = lambda k: tuple(k) if isinstance(k, list) else k
GEND, FASTD = os.path.join(ROOT, 'results', 'v4', 'gen'), os.path.join(ROOT, 'results', 'v4', 'fast_heldout')
t0 = time.time()

def fccwv(q, wts):
    """all FCC->WV knobs: {('FCC-WV', (src, gamma, mode, theta, cap)): (acc, total tokens, out tokens)}"""
    VTt = BL4.vote_traj(q, 'team')
    unan = np.array([q.fans[i, 0] is not None and q.fans[i, 0] == q.fans[i, 1] == q.fans[i, 2] for i in range(q.n)])
    NB = BL4.new_baselines(q, VTt, unan, wts)
    WV = {k[1]: v for k, v in NB.items() if k[0] == 'WV'}
    R = {}
    for (mode, th, cap), (a2, t2, o2, c2, l2) in WV.items():
        R[('FCC-WV', ('off', 0, mode, th, cap))] = (a2, t2, o2)
        for src in ('team', 'best'):
            if src == 'team': conf, fa, ft, fo = q.fteam_conf, q.fteam_corr, q.ftok.sum(1), q.fout.sum(1)
            else: conf, fa, ft, fo = q.fconf[:, q.fm], q.fcorr[:, q.fm], q.ftok[:, q.fm], q.fout[:, q.fm]
            # WV in 'fast' mode already counts all three fast votes in its cost; do not pay twice for those already cast
            dt = ft if mode == 'fast' else 0.0; do = fo if mode == 'fast' else 0.0
            for g in BL4.GAMMAS:
                s = conf >= g
                R[('FCC-WV', (src, g, mode, th, cap))] = (np.where(s, fa, a2), np.where(s, ft, ft + t2 - dt), np.where(s, fo, fo + o2 - do))
    return R

res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %Z'), fccwv={}, spend={})
PQ = pickle.load(open(os.path.join(ROOT, 'results', 'v4', 'confirm', 'per_question.pkl'), 'rb'))
DEV = pickle.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_dev.pkl'), 'rb'))
dev_R, ho_R, n_dev = {}, {}, {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; order = meta['order']; fm = meta['fast_member']
    wts = (meta['wv_weights']['slow'], meta['wv_weights']['fast'])
    td, task, J = dev_task(ds); q = BL4.Q(task, J, order, fm)
    dev_R[ds] = fccwv(q, wts); n_dev[ds] = task.n
    Jh = build(ds, SPLITS, gendir=GEND); th = Task(Jh, [FASTD], SPLITS, labels=labels); th.LP = Jh['lp']
    qh = BL4.Q(th, Jh, order, fm); ho_R[ds] = fccwv(qh, wts)
    print(ds, 'FCC-WV knobs', len(dev_R[ds]), round(time.time() - t0), 's', flush=True)
g = np.concatenate([[ds] * len(PQ[ds][('CTP4', K_(FZ['budgets']['2']['knobs'][ds]['CTP4']))][0]) for ds in TASKS])
def ho(B, m, ds):
    v = FZ['budgets'][B]; mm = v['best_per_task'][ds] if m == 'Best-base+' else m
    return PQ[ds][(mm, K_(v['knobs'][ds][mm]))]
for B in ('2', '3', '4', '6'):
    kn, dacc, dcost = {}, {}, {}
    for ds in TASKS:
        s = select(dev_R[ds], FZ['tasks'][ds]['cot1'], int(B))
        if 'FCC-WV' not in s: break
        kn[ds], dacc[ds], dcost[ds] = s['FCC-WV'][0], float(s['FCC-WV'][1]), float(s['FCC-WV'][2] / FZ['tasks'][ds]['cot1'])
    if len(kn) < 3: res['fccwv'][B] = None; continue
    a_c = np.concatenate([np.asarray(ho(B, 'CTP4', ds)[0], float) for ds in TASKS])
    a_f = np.concatenate([np.asarray(ho_R[ds][('FCC-WV', kn[ds])][0], float) for ds in TASKS])
    pt, lo, hi = boot_diff(a_c, a_f, g, nb=10000)
    res['fccwv'][B] = dict(knobs={ds: str(kn[ds]) for ds in TASKS}, dev_acc=dacc, dev_cost=dcost,
                           dev_pooled=float(np.mean(list(dacc.values()))), dev_pooled_ctp=FZ['budgets'][B]['dev_pooled']['CTP4'],
                           acc=float(np.mean([ho_R[ds][('FCC-WV', kn[ds])][0].mean() for ds in TASKS])),
                           per_task={ds: float(ho_R[ds][('FCC-WV', kn[ds])][0].mean()) for ds in TASKS},
                           cost=float(np.mean([ho_R[ds][('FCC-WV', kn[ds])][1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS])),
                           ctp_acc=float(np.mean([ho(B, 'CTP4', ds)[0].mean() for ds in TASKS])), d=[pt, lo, hi])
    r = res['fccwv'][B]
    print(f"B={B} FCC-WV dev {r['dev_pooled']*100:.2f} (CTP dev {r['dev_pooled_ctp']*100:.2f}) | fresh {r['acc']*100:.2f} cost {r['cost']:.2f} | "
          f"CTP {r['ctp_acc']*100:.2f} d {pt*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] {r['per_task']}", flush=True)
# (B) spend-matched CTP
for B in ('2', '3', '4', '6'):
    v = FZ['budgets'][B]; res['spend'][B] = {}
    for X in ('Best-base+', 'FCC', 'WV'):
        kn = {}
        for ds in TASKS:
            mm = v['best_per_task'][ds] if X == 'Best-base+' else X
            if mm not in v['knobs'][ds]: break
            cap = v['dev_cost'][ds][mm]                                     # realised development spend of X (slow-vote units)
            Rc = {k: val for k, val in DEV[ds]['R'].items() if k[0] == 'CTP4'}
            s = select(Rc, FZ['tasks'][ds]['cot1'], cap)
            if 'CTP4' not in s: break
            kn[ds] = s['CTP4'][0]
        if len(kn) < 3: res['spend'][B][X] = None; continue
        a_c = np.concatenate([np.asarray(PQ[ds][('CTP4', K_(kn[ds]))][0], float) for ds in TASKS])
        a_x = np.concatenate([np.asarray(ho(B, X, ds)[0], float) for ds in TASKS])
        pt, lo, hi = boot_diff(a_c, a_x, g, nb=10000)
        cc = float(np.mean([PQ[ds][('CTP4', K_(kn[ds]))][1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS]))
        cx = float(np.mean([ho(B, X, ds)[1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS]))
        res['spend'][B][X] = dict(knobs={ds: str(kn[ds]) for ds in TASKS}, ctp_acc=float(np.mean([PQ[ds][('CTP4', K_(kn[ds]))][0].mean() for ds in TASKS])),
                                  x_acc=float(np.mean([ho(B, X, ds)[0].mean() for ds in TASKS])), ctp_cost=cc, x_cost=cx,
                                  x_dev_cost=float(np.mean([v['dev_cost'][ds][v['best_per_task'][ds] if X == 'Best-base+' else X] for ds in TASKS])),
                                  per_task={ds: [float(PQ[ds][('CTP4', K_(kn[ds]))][0].mean()), float(ho(B, X, ds)[0].mean())] for ds in TASKS},
                                  d=[pt, lo, hi])
        r = res['spend'][B][X]
        print(f"B={B} spend-matched to {X}: CTP {r['ctp_acc']*100:.2f} (cost {cc:.2f}) vs {r['x_acc']*100:.2f} (cost {cx:.2f}) d {pt*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]", flush=True)
json.dump(res, open(os.path.join(OUT, 'posthoc_r3.json'), 'w'), indent=1, default=str)
print('wrote', OUT, round(time.time() - t0), 's')
