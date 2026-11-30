import pickle, numpy as np, sys, itertools
sys.path.insert(0, 'code/v3')
from lib3 import *
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
for ds, D in J.items():
    n = len(D['ids']); idx = np.arange(n)
    a = D['corr'].mean(axis=(0, 2)); best = int(np.argmax(a)); order = list(np.argsort(-a))
    K = 4 if D['typ'] == 'mc' else 20
    w = np.log(a * (K - 1) / (1 - a)); w = w / w.max()
    print('==', ds)
    res = []
    for thr in np.linspace(0.5, 0.99, 15):
        r = run(D, idx, seq_single(best), rule_ac(thr)); res.append(('AC-single', thr, r[0].mean(), r[1].mean(), r[2].mean()))
        r = run(D, idx, seq_rr(order), rule_ac(thr), kmax=12); res.append(('AC-mixed', thr, r[0].mean(), r[1].mean(), r[2].mean()))
    for rho in (0.0, 0.25, 0.5):
        for tau in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            r = run(D, idx, seq_rr(order), rule_xm(tau, w, rho), answer_x(w, rho), kmax=12); res.append((f'XM-rho{rho}', tau, r[0].mean(), r[1].mean(), r[2].mean()))
    for k in range(1, 13):
        r = run(D, idx, seq_rr(order), rule_fixed(k), kmax=12); res.append(('SC-mixed', k, r[0].mean(), r[1].mean(), r[2].mean()))
    for name in sorted(set(x[0] for x in res)):
        pts = sorted([x for x in res if x[0] == name], key=lambda x: x[3])
        print(name.ljust(12), ' '.join(f'{x[3]:.2f}:{x[2]*100:.1f}' for x in pts))
