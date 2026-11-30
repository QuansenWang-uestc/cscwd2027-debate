"""Secondary / post hoc analyses after the v4 confirmatory run (labels already unsealed by run_confirm_v4.py).
  (1) calibration at the stopping step: per task ECE (10 equal-width bins) of CTP4's top posterior, and reliability bins
  (2) human escalation: questions are ranked by a confidence signal and the least confident fraction r is escalated to
      a person (counted as correct, cost h slow-vote units each); CTP4 posterior vs the best baseline's own signal
      (vote share of its final answer) at the frozen B=4 knobs
  (3) scorer learning curve: refit on n development questions per task (100, 200, 500, 1000, all), 3 seeds, frozen knob
  (4) cross-task transfer: ARC scorer applied to MMLU and vice versa (multiple choice only), frozen knobs
  (5) other cost models (pre-specified secondary): output tokens only, and a critical-path latency proxy (decode tokens
      on the longest sequential path; parallel calls count once, single fast votes of CTP are sequential). Every method's
      knob is re-selected on development data under that cost (unit: mean output tokens of one slow vote on development
      data) and evaluated on the fresh questions.
Output: results/v4/post/post.json"""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp4 import *
from freeze_v4 import dev_task, TASKS
OUT = os.environ.get('C1_POSTOUT', os.path.join(ROOT, 'results', 'v4', 'post')); os.makedirs(OUT, exist_ok=True)   # env overrides: MOCK dry run only
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
PQ = pickle.load(open(os.path.join(os.environ.get('C1_CONFIRM', os.path.join(ROOT, 'results', 'v4', 'confirm')), 'per_question.pkl'), 'rb'))
LABF = os.environ['C1_LABELS'].split(',') if os.environ.get('C1_LABELS') else [os.path.join(ROOT, 'data', f, 'labels.jsonl') for f in ('v4_sealed', 'v4x_sealed', 'v4y_sealed')]
labels = {r['id']: r['answer'] for f in LABF for r in map(json.loads, open(f))}
SPLITS = ('v4', 'v4x', 'v4y'); K_ = lambda k: tuple(k) if isinstance(k, list) else k
res = {}

def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0.0; rel = []
    for j in range(nb):
        m = b == j
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean()); rel.append((j, int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return float(e), rel

# (1) calibration
res['calib'] = {}
for B in ('2', '4'):
    res['calib'][B] = {}
    for ds in TASKS:
        a, c, t, pm = PQ[ds][('CTP4', K_(FZ['budgets'][B]['knobs'][ds]['CTP4']))]
        e, rel = ece(np.asarray(pm, float), np.asarray(a, float)); res['calib'][B][ds] = dict(ece=e, reliability=rel, mean_conf=float(np.mean(pm)), acc=float(np.mean(a)))

# (2) escalation curves at B=4
res['escalation'] = {}
B = '4'; rates = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
for ds in TASKS:
    a, c, t, pm = PQ[ds][('CTP4', K_(FZ['budgets'][B]['knobs'][ds]['CTP4']))]
    out = {'CTP4': {}}
    for r in rates:
        k = int(round(r * len(a))); order = np.argsort(pm, kind='stable'); acc = np.asarray(a, float).copy(); acc[order[:k]] = 1.0
        out['CTP4'][r] = float(acc.mean())
    # random escalation as a floor
    out['random'] = {r: float(np.mean(a) + r * (1 - np.mean(a))) for r in rates}
    res['escalation'][ds] = out

# (5) other cost models
import pickle as _pk
sys.path.insert(0, V3)
from budget import select, boot_diff
DEV = _pk.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_dev.pkl'), 'rb'))
def ctp_out_lat(task, J, var, t, order, forder):
    n = task.n; o = np.zeros(n); l = np.zeros(n); mc = task.typ == 'mc'
    seq = single_seq(order[0]) if var.startswith('SGL') else mixed_seq(order)
    for i in range(n):
        ti = int(t[i]); fo = [1.0 if mc else float(task.fast[i][m].get('n_gen', 1)) for m in range(3)]
        if var in ('F1', 'F1c'):
            nf = min(ti, 3); ns = max(ti - 3, 0); o[i] = sum(fo[m] for m in forder[:nf]); l[i] = o[i]
        elif var == 'V3F':
            ns = ti; o[i] = sum(fo); l[i] = max(fo)
        else:
            ns = ti
        so = sum(J['ng'][i, m, k] for (m, k) in seq[:ns]); o[i] += so; l[i] += so
    return o, l
res['costmodels'] = {}; groups = None
FRESH = {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; td, task, J = dev_task(ds)
    Jh = build(ds, SPLITS, gendir=os.path.join(ROOT, 'results', 'v4', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v4', 'fast_heldout')], SPLITS, labels=labels)
    for split, tk, JJ, R in (('dev', task, J, DEV[ds]['R']), ('ho', th, Jh, PQ[ds])):
        V = {}
        for k, v in R.items():
            if k[0] == 'CTP4':
                o, l = ctp_out_lat(tk, JJ, k[1][0], v[2], meta['order'], meta['fast_order']); V[k] = (np.asarray(v[0], float), o, l)
            elif len(v) >= 5:
                V[k] = (np.asarray(v[0], float), np.asarray(v[2], float), np.asarray(v[4], float))
        FRESH[(ds, split)] = V
groups = np.concatenate([[ds] * len(next(iter(FRESH[(ds, 'ho')].values()))[0]) for ds in TASKS])
BASE = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC', 'WV', 'FCC', 'CISC', 'Gate+']
for cm, j in (('out', 1), ('lat', 2)):
    res['costmodels'][cm] = {}
    for B in (2, 3, 4, 6):
        sel = {ds: select({k: (v[0], v[j]) for k, v in FRESH[(ds, 'dev')].items()}, FZ['tasks'][ds]['cot1_out'], B) for ds in TASKS}
        vec = {}
        for m in BASE + ['CTP4']:
            if all(m in sel[ds] for ds in TASKS): vec[m] = [FRESH[(ds, 'ho')][(m, sel[ds][m][0])] for ds in TASKS]
        bpt = {ds: max([m for m in BASE if m in sel[ds]], key=lambda m: (sel[ds][m][1], -sel[ds][m][2])) for ds in TASKS}
        vec['Best-base+'] = [FRESH[(ds, 'ho')][(bpt[ds], sel[ds][bpt[ds]][0])] for ds in TASKS]
        row = {}
        a = np.concatenate([x[0] for x in vec['CTP4']])
        for m, v in vec.items():
            acc = float(np.mean([x[0].mean() for x in v])); cost = float(np.mean([x[j].mean() / FZ['tasks'][ds]['cot1_out'] for x, ds in zip(v, TASKS)]))
            row[m] = dict(acc=acc, cost=cost)
            if m != 'CTP4': row[m]['d'] = [float(x) for x in boot_diff(a, np.concatenate([x[0] for x in v]), groups, nb=2000)]
        close = min([m for m in row if m != 'CTP4'], key=lambda m: row[m]['d'][1])
        res['costmodels'][cm][B] = dict(rows=row, closest=close, best_per_task=bpt)
        print(cm, B, 'CTP', round(row['CTP4']['acc'] * 100, 2), '| closest', close, round(row[close]['acc'] * 100, 2), [round(x * 100, 2) for x in row[close]['d']], flush=True)
json.dump(res, open(os.path.join(OUT, 'post.json'), 'w'), indent=1)
print(json.dumps({k: {B: {ds: round(v[ds]['ece'], 3) for ds in v} for B, v in res['calib'].items()} for k in ['ece']}))
print({ds: res['escalation'][ds]['CTP4'] for ds in TASKS})

if os.environ.get('C1_SKIP_REFITS'): sys.exit(0)   # MOCK dry run: skip the slow refits
# (3) learning curve and (4) transfer (refits; frozen knobs)
def evaluate(task_dev, idx_dev, th, var, order, forder, knob):
    trajs, nf, smin, cols = variant_trajs(task_dev, var, order, forder)
    mdl = fit(task_dev, idx_dev, [trajs[i] for i in idx_dev], cols)
    trh, _, _, _ = variant_trajs(th, var, order, forder)
    PM, CO, CS, _ = summarize(th, range(th.n), trh, [post(mdl, tr, th.typ == 'num') for tr in trh])
    a, c = knob_eval(PM, CO, CS, nf, smin, *knob[1:]); return float(a.mean()), float(c.mean())

res['learning'] = {}; res['transfer'] = {}; TH = {}; TD = {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; td, task, J = dev_task(ds); TD[ds] = task
    Jh = build(ds, SPLITS, gendir=os.path.join(ROOT, 'results', 'v4', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v4', 'fast_heldout')], SPLITS, labels=labels); th.LP = Jh['lp']; TH[ds] = th
    knob = K_(FZ['budgets']['4']['knobs'][ds]['CTP4']); res['learning'][ds] = {}
    for n in (100, 200, 500, 1000, task.n):
        vals = []
        for seed in ((0,) if n == task.n else (0, 1, 2)):
            idx = sorted(np.random.default_rng(seed).choice(task.n, n, replace=False)) if n < task.n else list(range(task.n))
            vals.append(evaluate(task, idx, th, knob[0], meta['order'], meta['fast_order'], knob))
        res['learning'][ds][n] = dict(acc=float(np.mean([v[0] for v in vals])), sd=float(np.std([v[0] for v in vals])),
                                      cost=float(np.mean([v[1] for v in vals]) / meta['cot1']))
        print('learning', ds, n, res['learning'][ds][n], flush=True)
for src, dst in (('arc', 'mmlu'), ('mmlu', 'arc')):
    meta_s, meta_d = FZ['tasks'][src], FZ['tasks'][dst]; knob = K_(FZ['budgets']['4']['knobs'][dst]['CTP4'])
    # scorer fitted on the source task's development data, evaluated on the destination task (destination knob)
    trajs, nf, smin, cols = variant_trajs(TD[src], knob[0], meta_s['order'], meta_s['fast_order'])
    mdl = fit(TD[src], list(range(TD[src].n)), trajs, cols)
    trh, nf, smin, _ = variant_trajs(TH[dst], knob[0], meta_d['order'], meta_d['fast_order'])
    PM, CO, CS, _ = summarize(TH[dst], range(TH[dst].n), trh, [post(mdl, tr, False) for tr in trh])
    a, c = knob_eval(PM, CO, CS, nf, smin, *knob[1:])
    res['transfer'][f'{src}->{dst}'] = dict(acc=float(a.mean()), cost=float(c.mean() / meta_d['cot1']))
    print('transfer', src, dst, res['transfer'][f'{src}->{dst}'], flush=True)
json.dump(res, open(os.path.join(OUT, 'post.json'), 'w'), indent=1)
print('wrote results/v4/post/post.json')
