"""v3 confirmatory evaluation on the sealed held-out split (experiments/preregistration_v3.md). Runs ONCE.
Checks the pre-specification hash and the code/frozen-file hashes listed in it, refuses a second run (DONE marker),
unseals the labels, applies the frozen pipeline (fit on all development data, knobs frozen in results/v3/frozen_v3.json)
and writes per-question outcomes and paired statistics.
Dry run: --labels <MOCK file outside the project> --out <MOCK dir outside the project> --dry (skips hash/DONE checks)."""
import os, sys, json, pickle, hashlib, argparse, time, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
from pipeline import *
from joint import build
from budget import boot_diff, BASELINES
ap = argparse.ArgumentParser()
ap.add_argument('--labels', default=os.path.join(ROOT, 'data', 'heldout_sealed', 'labels.jsonl'))
ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'v3', 'confirm'))
ap.add_argument('--dry', action='store_true')
ap.add_argument('--nb', type=int, default=10000)
args = ap.parse_args()
PRE = os.path.join(ROOT, 'experiments', 'preregistration_v3.md'); HL = os.path.join(ROOT, 'logs', 'v3', 'prereg_hash.txt')
DONE = os.path.join(args.out, 'CONFIRM.done')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
if not args.dry:
    assert not os.path.exists(DONE), 'confirmatory run already done'
    rec = open(HL).read()
    assert sha(PRE) in rec, 'pre-specification changed after its hash was recorded'
    txt = open(PRE).read()
    for h, p in re.findall(r'`([0-9a-f]{64})`\s+`([^`]+)`', txt):
        assert sha(os.path.join(ROOT, p)) == h, ('frozen file changed', p)
    print('hash checks passed', flush=True)
else:
    assert 'MOCK_' in args.labels and 'MOCK_' in args.out and not os.path.abspath(args.out).startswith(ROOT)
os.makedirs(args.out, exist_ok=True)
FZ = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
Jd = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
labels = {r['id']: r['answer'] for r in map(json.loads, open(args.labels))}
TASKS = ['gsm8k', 'arc', 'mmlu']
out = {}; per_q = {}
for ds in TASKS:
    meta = FZ['tasks'][ds]; order = meta['order']
    td = Task(Jd[ds], [os.path.join(ROOT, 'results', 'v3', 'fast')], ('dev', 'test', 'fresh'))
    Jh = build(ds, ('heldout',), gendir=os.path.join(ROOT, 'results', 'v3', 'gen'))
    th = Task(Jh, [os.path.join(ROOT, 'results', 'v3', 'fast_heldout')], ('heldout',), labels=labels)
    pairs = set()
    for B, v in FZ['budgets'].items():
        for n, k in v['knobs'][ds].items():
            if n.startswith('CTP'): pairs.add((n, k if not isinstance(k, list) else tuple(k)))
    R = baseline_outcomes(th, list(range(th.n)), order, meta['fast_member'])   # every knob (frozen ones + curves)
    R.update(ctp_target_outcomes(td, th, order, pairs))
    per_q[ds] = R; out[ds] = dict(n=th.n)
    print(ds, 'n', th.n, flush=True)
def K(k): return tuple(k) if isinstance(k, list) else k
summary = dict(created=time.strftime('%Y-%m-%d %H:%M:%S %Z'), dry=args.dry, n={ds: out[ds]['n'] for ds in TASKS}, budgets={})
for B, v in FZ['budgets'].items():
    S = {}; kn = v['knobs']
    names = list(v['names'])
    g = np.concatenate([[ds] * out[ds]['n'] for ds in TASKS])
    bp = v['best_per_task']
    def res(n, ds):
        if n == 'Best-base': return per_q[ds][(bp[ds], K(kn[ds][bp[ds]]))]
        return per_q[ds][(n, K(kn[ds][n]))]
    def vec(n, j): return np.concatenate([res(n, ds)[j] for ds in TASKS])
    for n in names + ['Best-base']:
        S[n] = dict(acc=float(np.mean([res(n, ds)[0].mean() for ds in TASKS])),
                    cost_rel=float(np.mean([res(n, ds)[1].mean() / FZ['tasks'][ds]['cot1'] for ds in TASKS])),
                    calls=float(np.mean([res(n, ds)[2].mean() for ds in TASKS])),
                    per_task={ds: dict(acc=float(res(n, ds)[0].mean()),
                                       cost_rel=float(res(n, ds)[1].mean() / FZ['tasks'][ds]['cot1']),
                                       knob=(bp[ds], kn[ds][bp[ds]]) if n == 'Best-base' else kn[ds][n]) for ds in TASKS})
    comps = {}
    a = vec('CTP', 0)
    idx = [np.where(g == ds)[0] for ds in TASKS]
    stat = lambda dd: np.mean([dd[ix].mean() for ix in idx])
    for n in names + ['Best-base']:
        if n == 'CTP': continue
        b = vec(n, 0)
        pt, lo, hi = boot_diff(a, b, g, nb=args.nb)
        rng = np.random.default_rng(SEED + 1); d = a - b
        obs = stat(d); perm = np.array([stat(d * rng.choice([-1, 1], len(d))) for _ in range(5000)])
        p = float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (len(perm) + 1))
        comps[n] = dict(diff=pt, lo=lo, hi=hi, p=p,
                        per_task={ds: boot_diff(a[g == ds], b[g == ds], g[g == ds], nb=2000) for ds in TASKS})
    base = [n for n in comps if n in BASELINES]
    ps = sorted((comps[n]['p'], n) for n in base); m = len(ps); run = 0.0
    for r, (p, n) in enumerate(ps):
        run = max(run, min(1.0, (m - r) * p)); comps[n]['p_holm'] = run
    sb = v['strongest']
    summary['budgets'][B] = dict(methods=S, comparisons=comps, strongest=sb, best_per_task=bp,
                                 primary=int(B) in FZ['primary'],
                                 success=bool(comps['Best-base']['lo'] > 0 and comps[sb]['lo'] > 0))
    print(f"B={B} CTP {S['CTP']['acc']*100:.2f} | best-per-task {bp} {S['Best-base']['acc']*100:.2f}: "
          f"{comps['Best-base']['diff']*100:+.2f} [{comps['Best-base']['lo']*100:+.2f}, {comps['Best-base']['hi']*100:+.2f}] | "
          f"{sb} {S[sb]['acc']*100:.2f}: {comps[sb]['diff']*100:+.2f} [{comps[sb]['lo']*100:+.2f}, {comps[sb]['hi']*100:+.2f}] | "
          f"cost CTP {S['CTP']['cost_rel']:.2f} best {S['Best-base']['cost_rel']:.2f}", flush=True)
prim = [summary['budgets'][B]['success'] for B in summary['budgets'] if summary['budgets'][B]['primary']]
summary['criterion_met'] = bool(all(prim))
json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1, default=str)
pickle.dump(per_q, open(os.path.join(args.out, 'per_question.pkl'), 'wb'))
print('CRITERION MET' if summary['criterion_met'] else 'CRITERION NOT MET', flush=True)
if not args.dry:
    open(DONE, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S %Z') + '\n')
