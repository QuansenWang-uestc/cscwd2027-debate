"""v4 confirmatory evaluation on the sealed fresh held-out split (experiments/prespec_v4.md). Runs ONCE.
Checks the pre-specification hash and every frozen-file hash listed in it, refuses a second run (DONE marker), unseals
the labels, fits each CTP4 variant's scorer on ALL development questions, applies the frozen knobs
(results/v4/frozen_v4.json) to CTP4 and to every baseline, and writes per-question outcomes and paired statistics.
Success at a primary budget (B = 2 and B = 4): the 95% bootstrap CI of CTP4 minus X lies above 0 for X = Best-base+ AND
for every baseline that is feasible on all three tasks.
Dry run: --labels <MOCK file outside the project> --out <MOCK dir outside the project> --dry (skips hash/DONE checks)."""
import os, sys, json, pickle, hashlib, argparse, time, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp4 import *
import baselines4 as BL4
from freeze_v4 import dev_task, BASE, TASKS
sys.path.insert(0, V3)
from budget import boot_diff
ap = argparse.ArgumentParser()
ap.add_argument('--labels', default=os.path.join(ROOT, 'data', 'v4_sealed', 'labels.jsonl') + ',' + os.path.join(ROOT, 'data', 'v4x_sealed', 'labels.jsonl') + ',' + os.path.join(ROOT, 'data', 'v4y_sealed', 'labels.jsonl'))
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'v4', 'confirm'))
ap.add_argument('--dry', action='store_true')
ap.add_argument('--nb', type=int, default=10000)
ap.add_argument('--test_split', default=None, help='dry-run code test only: e.g. heldout:results/v3/gen:results/v3/fast_heldout')
args = ap.parse_args()
PRE = os.path.join(ROOT, 'experiments', 'prespec_v4.md'); HL = os.path.join(ROOT, 'logs', 'v4', 'prespec_hash.txt')
DONE = os.path.join(args.out, 'CONFIRM.done'); SEED = 20261129
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
if not args.dry:
    assert not os.path.exists(DONE), 'confirmatory run already done'
    rec = open(HL).read(); n_hashed = int(re.search(r'first (\d+) bytes', rec).group(1))
    assert hashlib.sha256(open(PRE, 'rb').read()[:n_hashed]).hexdigest() in rec, 'pre-specification changed after its hash was recorded'
    txt = open(PRE).read()[:n_hashed]
    for h, p in re.findall(r'`([0-9a-f]{64})`\s+`([^`]+)`', txt):
        assert sha(os.path.join(ROOT, p)) == h, ('frozen file changed', p)
    print('hash checks passed', flush=True)
else:
    assert 'MOCK_' in args.labels and 'MOCK_' in args.out and not os.path.abspath(args.out).startswith(ROOT)
os.makedirs(args.out, exist_ok=True)
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
labels = {r['id']: r['answer'] for f in args.labels.split(',') for r in map(json.loads, open(f))}
SPLITS = ('v4', 'v4x', 'v4y'); GEND, FASTD = os.path.join(ROOT, 'results', 'v4', 'gen'), os.path.join(ROOT, 'results', 'v4', 'fast_heldout')
if args.test_split:
    assert args.dry; sp_, g_, f_ = args.test_split.split(':'); SPLITS = (sp_,); GEND, FASTD = os.path.join(ROOT, g_), os.path.join(ROOT, f_)
K_ = lambda k: tuple(k) if isinstance(k, list) else k
per_q = {}; n = {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; order = meta['order']; fm = meta['fast_member']; forder = meta['fast_order']
    td, task, J = dev_task(ds)
    Jh = build(ds, SPLITS, gendir=GEND)
    th = Task(Jh, [FASTD], SPLITS, labels=labels); th.LP = Jh['lp']
    R = {}
    for var in VARIANTS[th.typ]:                                       # every variant: frozen knobs, ablations, curves
        trajs, nf, smin, cols = variant_trajs(task, var, order, forder)
        mdl = fit(task, list(range(task.n)), trajs, cols)
        trh, _, _, _ = variant_trajs(th, var, order, forder)
        posts = [post(mdl, tr, th.typ == 'num') for tr in trh]
        PM, CO, CS, NFS = summarize(th, range(th.n), trh, posts)
        for k in all_knobs(var, nf):                                  # every knob (frozen ones + curves)
            a, c, t = knob_eval(PM, CO, CS, nf, smin, *k[1:], return_t=True); R[('CTP4', k)] = (a, c, t, PM[np.arange(th.n), t].astype(np.float32))
    qd = BL4.Q(task, J, order, fm); wts = (meta['wv_weights']['slow'], meta['wv_weights']['fast'])
    qh = BL4.Q(th, Jh, order, fm)
    for k, v in BL4.all_baselines(qh, wts).items(): R[k] = v
    per_q[ds] = R; n[ds] = th.n
    print(ds, 'n', th.n, flush=True)

g = np.concatenate([[ds] * n[ds] for ds in TASKS]); idx = [np.where(g == ds)[0] for ds in TASKS]
stat = lambda dd: np.mean([dd[ix].mean() for ix in idx])
summary = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %Z'), dry=args.dry, n=n, budgets={})
for B, v in FZ['budgets'].items():
    kn = v['knobs']; bpt = v['best_per_task']
    def res(m, ds):
        if m == 'Best-base+': return per_q[ds][(bpt[ds], K_(kn[ds][bpt[ds]]))]
        if m == 'Strongest+': return per_q[ds][(v['strongest'], K_(kn[ds][v['strongest']]))]
        return per_q[ds][(m, K_(kn[ds][m]))]
    names = ['CTP4'] + v['pooled_baselines'] + ['Best-base+', 'Strongest+']
    S = {m: dict(acc=float(np.mean([res(m, ds)[0].mean() for ds in TASKS])),
                 cost_rel=float(np.mean([res(m, ds)[1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS])),
                 per_task={ds: dict(acc=float(res(m, ds)[0].mean()), cost_rel=float(res(m, ds)[1].mean() / FZ['tasks'][ds]['cot1']),
                                    knob=str(kn[ds][bpt[ds]] if m == 'Best-base+' else kn[ds][v['strongest']] if m == 'Strongest+' else kn[ds][m]),
                                    method=(bpt[ds] if m == 'Best-base+' else v['strongest'] if m == 'Strongest+' else m)) for ds in TASKS})
         for m in names}
    a = np.concatenate([res('CTP4', ds)[0] for ds in TASKS]); comps = {}
    for m in names[1:]:
        b = np.concatenate([res(m, ds)[0] for ds in TASKS]); pt, lo, hi = boot_diff(a, b, g, nb=args.nb)
        rng = np.random.default_rng(SEED + 1); d = a - b; obs = stat(d)
        perm = np.array([stat(d * rng.choice([-1, 1], len(d))) for _ in range(5000)])
        p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (len(perm) + 1))
        comps[m] = dict(diff=pt, lo=lo, hi=hi, p=p, per_task={ds: boot_diff(a[g == ds], b[g == ds], g[g == ds], nb=2000) for ds in TASKS})
    base = v['pooled_baselines'] + ['Best-base+']
    ps = sorted((comps[m]['p'], m) for m in base); run = 0.0
    for r, (p, m) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - r) * p)); comps[m]['p_holm'] = run
    success = bool(all(comps[m]['lo'] > 0 for m in base))
    summary['budgets'][B] = dict(methods=S, comparisons=comps, best_per_task=bpt, strongest=v['strongest'],
                                 primary=int(B) in FZ['primary'], success=success)
    worst = min(base, key=lambda m: comps[m]['lo'])
    print(f"B={B} CTP4 {S['CTP4']['acc']*100:.2f} ({S['CTP4']['cost_rel']:.2f}) | Best-base+ {S['Best-base+']['acc']*100:.2f}: "
          f"{comps['Best-base+']['diff']*100:+.2f} [{comps['Best-base+']['lo']*100:+.2f}, {comps['Best-base+']['hi']*100:+.2f}] | "
          f"closest {worst} {S[worst]['acc']*100:.2f}: {comps[worst]['diff']*100:+.2f} [{comps[worst]['lo']*100:+.2f}, {comps[worst]['hi']*100:+.2f}] | "
          f"success {success}", flush=True)
# pre-specified secondary: ablations (knobs in results/v4/frozen_v4_abl.json)
ABL = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_abl.json'))); summary['ablations'] = {}
for name, v in ABL.items():
    summary['ablations'][name] = {}
    for B, kn in v.items():
        a = np.concatenate([per_q[ds][('CTP4', K_(kn[ds]))][0] for ds in TASKS])
        full = np.concatenate([per_q[ds][('CTP4', K_(FZ['budgets'][B]['knobs'][ds]['CTP4']))][0] for ds in TASKS])
        pt, lo, hi = boot_diff(full, a, g, nb=args.nb)
        summary['ablations'][name][B] = dict(acc=float(np.mean([per_q[ds][('CTP4', K_(kn[ds]))][0].mean() for ds in TASKS])),
                                             cost_rel=float(np.mean([per_q[ds][('CTP4', K_(kn[ds]))][1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS])),
                                             d_full=[float(pt), float(lo), float(hi)], knobs={ds: str(kn[ds]) for ds in TASKS})
summary['criterion_met'] = bool(all(summary['budgets'][B]['success'] for B in summary['budgets'] if summary['budgets'][B]['primary']))
json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1, default=str)
pickle.dump(per_q, open(os.path.join(args.out, 'per_question.pkl'), 'wb'))
print('CRITERION MET' if summary['criterion_met'] else 'CRITERION NOT MET', flush=True)
if not args.dry:
    open(DONE, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S %Z') + '\n')
