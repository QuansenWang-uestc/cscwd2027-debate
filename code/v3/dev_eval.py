"""v3 development evaluation: cross-fitted CTP vs all baselines on the development questions, token budgets.
Writes results/v3/dev_eval.pkl with per-question outcomes for every (method, knob)."""
import os, sys, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
from ctp import *
TAUS = [round(x, 3) for x in np.arange(0.40, 0.99, 0.02)] + [0.99, 0.995, 1.01]
ACT = [0.5, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99]

def methods_for(task, idx, order, folds=None, fit_idx=None, clf_full=None):
    """Per-question outcomes for every method and knob on questions idx."""
    best = order[0]; R = {}
    ms, ss = mixed_seq(order), single_seq(best)
    for k in range(1, KMAX + 1):
        R[('SC-single', k)] = run_vote(task, idx, ss, 'sc', k); R[('SC-team', k)] = run_vote(task, idx, ms, 'sc', k)
    for thr in ACT:
        R[('AC-single', thr)] = run_vote(task, idx, ss, 'ac', thr); R[('AC-team', thr)] = run_vote(task, idx, ms, 'ac', thr)
        R[('Gate-AC', thr)] = run_gate(task, idx, ms, thr)
    for w in (2, 3, 4):
        R[('ESC-single', w)] = run_vote(task, idx, ss, 'esc', w); R[('ESC-team', w)] = run_vote(task, idx, ms, 'esc', w)
    R[('Fast-best', 0)] = run_fast(task, idx, [best_fast(task, idx if fit_idx is None else fit_idx)])
    R[('Fast-team', 0)] = run_fast(task, idx, [0, 1, 2])
    trajs = build_traj(task, idx, ms)
    if folds is not None:      # cross-fitting on development data
        posts = [None] * len(idx)
        for f in sorted(set(folds)):
            tr = [j for j in range(len(idx)) if folds[j] != f]; te = [j for j in range(len(idx)) if folds[j] == f]
            clf = fit_scorer(task, [idx[j] for j in tr], [trajs[j] for j in tr])
            for j, p in zip(te, posteriors(clf, [trajs[j] for j in te])): posts[j] = p
    else:
        posts = posteriors(clf_full, trajs)
    for tau in TAUS:
        R[('CTP', tau)] = run_ctp(task, idx, trajs, posts, tau)
    return R

def best_fast(task, idx):
    accs = [run_fast(task, idx, [m])[0].mean() for m in range(3)]
    return int(np.argmax(accs))

if __name__ == '__main__':
    J = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
    out = {}
    tasks = sys.argv[1:] or ['gsm8k', 'arc', 'mmlu']
    for ds in tasks:
        t0 = time.time()
        task = Task(J[ds], [os.environ.get('FASTDIR', os.path.join(ROOT, 'results', 'v3', 'fast'))], ('dev', 'test', 'fresh'))
        order = [int(x) for x in np.argsort(-J[ds]['corr'].mean(axis=(0, 2)))]
        idx = list(range(task.n)); folds = list(np.random.default_rng(20261128).permutation(task.n) % 5)
        R = methods_for(task, idx, order, folds=folds)
        cot1 = np.mean([task.T[i, m, 0] for i in idx for m in range(3)])
        out[ds] = dict(R=R, order=order, cot1=cot1, n=task.n)
        print(f'== {ds} n={task.n} order={order} cot1={cot1:.0f} ({time.time()-t0:.0f}s)', flush=True)
        for name in sorted(set(k[0] for k in R)):
            pts = sorted([(v[1].mean(), v[0].mean(), k[1]) for k, v in R.items() if k[0] == name])
            print(f'  {name:11s}', ' '.join(f'{c/cot1:.1f}:{a*100:.1f}' for c, a, kn in pts), flush=True)
    pickle.dump(out, open(os.path.join(ROOT, 'results', 'v3', 'dev_eval_' + os.environ.get('TAG', 'x') + '_' + '_'.join(tasks) + '.pkl'), 'wb'))
