import pickle, numpy as np, os
from collections import defaultdict
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
def vote(preds, w=None):
    c = defaultdict(float)
    for t, p in enumerate(preds):
        if p is not None: c[p] += 1.0 if w is None else w[t]
    if not c: return None
    return max(c.items(), key=lambda x: x[1])[0]
for ds, D in J.items():
    n = len(D['ids']); gold = D['gold']; P = D['pred']; C = D['corr']
    def acc(fn):
        return np.mean([fn(i) for i in range(n)])
    def iscor(i, a):
        if a is None: return False
        # correct iff equals a correct sample's pred
        for j in range(3):
            for k in range(12):
                if C[i, j, k] and P[i, j, k] == a: return True
        if D['typ'] == 'num':
            try: return abs(float(a) - float(gold[i])) < 1e-6
            except: return False
        return a == gold[i]
    print('==', ds)
    for k in (1, 3, 6, 9, 12):
        row = [acc(lambda i: iscor(i, vote(P[i, j, :k]))) for j in range(3)]
        # mixed round robin: k calls -> order m0,m1,m2,m0,...
        seq = lambda i, k: [P[i, t % 3, t // 3] for t in range(k)]
        mix = acc(lambda i: iscor(i, vote(seq(i, k))))
        pk = acc(lambda i: C[i, :, :max(1, k // 3)].any() if k >= 3 else C[i, 0, :k].any())
        print(f'k={k:2d} single', np.round(row, 3), 'mixed-rr %.3f' % mix)
    # per-model weights from accuracy (log-odds), in-sample for a first look
    a = C.mean(axis=(0, 2)); K = 4 if D['typ'] == 'mc' else 20
    w = np.log(a * (K - 1) / (1 - a)); print('acc', a.round(3), 'w', w.round(2))
    for k in (3, 6, 9):
        seq = lambda i, k: [P[i, t % 3, t // 3] for t in range(k)]
        ws = [w[t % 3] for t in range(k)]
        print(f'k={k} weighted-mixed %.3f' % acc(lambda i: iscor(i, vote(seq(i, k), ws))))
    # 36-sample mixed vote
    print('all36 mixed %.3f' % acc(lambda i: iscor(i, vote(list(P[i].ravel())))), 'pass@36 %.3f' % C.any(axis=(1, 2)).mean())
