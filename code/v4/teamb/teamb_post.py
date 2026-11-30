"""POST HOC robustness (written 2026-11-29 after the v4 pre-specification; run after the confirmatory run):
a second team, B = Qwen2.5-3B, Gemma-2-2B, Phi-3.5-mini (Phi replaces Qwen3-1.7B), on the multiple-choice tasks (ARC, MMLU).
The whole v4 protocol is re-applied to team B without any change to the method: agent order by development CoT accuracy,
fast order by development fast accuracy, 5-fold cross-fitted CTP outcomes of every multiple-choice variant, every baseline,
knob per task and budget by the same rule on the same development questions, scorer refitted on all development
questions, one evaluation on the fresh questions (ARC-Easy and MMLU, 2,000 each). Outputs results/v4/teamb_post/teamb.json.
Labelled post hoc in the paper: the fresh labels were already open when this was run."""
import os, sys, json, glob, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'v3')); sys.path.insert(0, os.path.join(ROOT, 'code', 'v4'))
import joint
TEAM = ['qwen25-3b', 'gemma2-2b', os.environ.get('TB_MODEL', 'phi35-mini')]
joint.MODELS[:] = TEAM                          # ctp.MODELS is the same list object
from ctp4 import *
import baselines4 as BL4
from budget import select, boot_diff
GALL = os.path.join(ROOT, 'results', 'v4', 'teamb', 'gen_all'); os.makedirs(GALL, exist_ok=True)
for src in ('results/gen', 'results/v3/gen', 'results/v4/gen', 'results/v4/teamb/gen'):
    for f in glob.glob(os.path.join(ROOT, src, '*__*.jsonl.gz')) + glob.glob(os.path.join(ROOT, src, '*__*.meta.json')):
        b = os.path.basename(f); m, ds, sp = b.split('__')[:3]
        if m in TEAM and ds in ('arc', 'mmlu') and sp in ('dev', 'test', 'fresh', 'heldout', 'v4', 'v4x', 'v4y'):
            d = os.path.join(GALL, b)
            if not os.path.lexists(d): os.symlink(f, d)
FAST = [os.path.join(ROOT, p) for p in ('results/v3/fast', 'results/v3/fast_heldout', 'results/v4/fast_heldout', 'results/v4/teamb/fast')]
lab = {}
for f in ('data/heldout_sealed/labels.jsonl', 'data/v4_sealed/labels.jsonl', 'data/v4x_sealed/labels.jsonl', 'data/v4y_sealed/labels.jsonl'):
    for r in map(json.loads, open(os.path.join(ROOT, f))): lab[r['id']] = r['answer']
DEVS = ('dev', 'test', 'fresh', 'heldout'); HOS = ('v4', 'v4x', 'v4y'); K = 5; SEED = 20261129
BASE = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC', 'WV', 'FCC', 'CISC', 'Gate+']
def mk(ds, splits):
    J = build(ds, splits, gendir=GALL); L = {q: (lab[q] if g is None else g) for q, g in zip(J['ids'], J['gold'])}
    t = Task(J, FAST, splits, labels=L); t.LP = J['lp']
    J = dict(J); J['corr'] = np.array([[[t.correct(i, t.P[i, m, k]) for k in range(t.P.shape[2])] for m in range(3)] for i in range(t.n)])
    return t, J
t0 = time.time(); out = dict(team=TEAM, tasks={}, budgets={}); PQ = {}; FZ = {}
for ti, ds in enumerate(('arc', 'mmlu')):
    task, J = mk(ds, DEVS)
    order = [int(x) for x in np.argsort(-J['corr'].mean(axis=(0, 2)), kind='stable')]
    facc = fast_accs(task); fm = int(np.argmax(facc)); forder = [int(x) for x in fast_order(fm, facc)]
    cot1 = float(np.mean(task.T[:, :, 0])); folds = np.random.default_rng(SEED + 1 + ti).permutation(task.n) % K
    th, Jh = mk(ds, HOS)
    Rd, Rh = {}, {}
    for var in VARIANTS['mc']:
        trajs, nf, smin, cols = variant_trajs(task, var, order, forder); posts = [None] * task.n
        for f in range(K):
            tr = [i for i in range(task.n) if folds[i] != f]
            mdl = fit(task, tr, [trajs[i] for i in tr], cols)
            for i in np.flatnonzero(folds == f): posts[i] = post(mdl, trajs[i], False)
        PM, CO, CS, _ = summarize(task, range(task.n), trajs, posts)
        mdl = fit(task, list(range(task.n)), trajs, cols)
        trh, _, _, _ = variant_trajs(th, var, order, forder)
        PMh, COh, CSh, _ = summarize(th, range(th.n), trh, [post(mdl, tr, False) for tr in trh])
        for k in all_knobs(var, nf):
            Rd[('CTP4', k)] = knob_eval(PM, CO, CS, nf, smin, *k[1:]); Rh[('CTP4', k)] = knob_eval(PMh, COh, CSh, nf, smin, *k[1:])
        print(ds, var, round(time.time() - t0), 's', flush=True)
    q = BL4.Q(task, J, order, fm); wts = BL4.weights(J, q)
    for k, v in BL4.all_baselines(q, wts).items(): Rd[k] = v
    qh = BL4.Q(th, Jh, order, fm)
    for k, v in BL4.all_baselines(qh, wts).items(): Rh[k] = v
    PQ[ds] = Rh; FZ[ds] = dict(Rd=Rd, cot1=cot1)
    out['tasks'][ds] = dict(order=order, fast_member=fm, fast_acc_dev=[float(x) for x in facc], cot_acc_dev=J['corr'].mean(axis=(0, 2)).tolist(),
                            n_dev=task.n, n_ho=th.n, cot1=cot1, agent_acc_ho=Jh['corr'].mean(axis=(0, 2)).tolist())
T2 = ('arc', 'mmlu')
g = np.concatenate([[ds] * len(PQ[ds][next(iter(PQ[ds]))][0]) for ds in T2])
for B in (2, 3, 4, 6):
    sel = {ds: select(FZ[ds]['Rd'], FZ[ds]['cot1'], B) for ds in T2}
    bpt = {ds: max([m for m in BASE if m in sel[ds]], key=lambda m: (sel[ds][m][1], -sel[ds][m][2])) for ds in T2}
    vec = {m: [PQ[ds][(m, sel[ds][m][0])] for ds in T2] for m in BASE + ['CTP4'] if all(m in sel[ds] for ds in T2)}
    vec['Best-base+'] = [PQ[ds][(bpt[ds], sel[ds][bpt[ds]][0])] for ds in T2]
    a = np.concatenate([np.asarray(x[0], float) for x in vec['CTP4']]); rows = {}
    for m, v in vec.items():
        rows[m] = dict(acc=float(np.mean([np.mean(x[0]) for x in v])), cost=float(np.mean([np.mean(x[1]) / FZ[ds]['cot1'] for x, ds in zip(v, T2)])),
                       per_task={ds: float(np.mean(x[0])) for x, ds in zip(v, T2)})
        if m != 'CTP4': rows[m]['d'] = [float(x) for x in boot_diff(a, np.concatenate([np.asarray(x[0], float) for x in v]), g, nb=10000)]
    close = min([m for m in rows if m != 'CTP4'], key=lambda m: rows[m]['d'][1])
    out['budgets'][B] = dict(rows=rows, best_per_task=bpt, closest=close, knobs={ds: str(sel[ds]['CTP4'][0]) for ds in T2})
    print(f"B={B} CTP4 {rows['CTP4']['acc']*100:.2f} | Best-base+ {rows['Best-base+']['acc']*100:.2f} {[round(x*100,2) for x in rows['Best-base+']['d']]} | closest {close} {rows[close]['acc']*100:.2f} {[round(x*100,2) for x in rows[close]['d']]}", flush=True)
OD = os.path.join(ROOT, 'results', 'v4', 'teamb_post'); os.makedirs(OD, exist_ok=True)
json.dump(out, open(os.path.join(OD, 'teamb.json'), 'w'), indent=1, default=str); print('wrote', OD, round(time.time() - t0), 's')
