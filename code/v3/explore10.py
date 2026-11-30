"""MC: calibrated team posterior (logistic over cross-agent candidate features) used for BOTH stopping and answer.
Sequence: 3 direct answers (fast), then mixed round-robin reasoning. Cross-fitted 5 folds. Cost = total tokens."""
import pickle, numpy as np, sys, glob, gzip, json
from sklearn.linear_model import LogisticRegression
from scipy.special import betainc
sys.path.insert(0, 'code/v3')
from joint import MODELS
J = pickle.load(open('results/v3/joint_dev.pkl', 'rb'))
def load_scores(ds):
    S = {}
    for m in MODELS:
        d = {}
        for f in glob.glob(f'results/v2/score/{m}__{ds}__*__score-3551efa1.jsonl.gz'):
            for l in gzip.open(f, 'rt'):
                r = json.loads(l); d[r['id']] = r
        S[m] = d
    return S
rng = np.random.default_rng(2)
KM = 12
for ds in ('arc', 'mmlu'):
    D = J[ds]; S = load_scores(ds); n = len(D['ids'])
    opts = sorted(set(k for q in D['ids'] for m in MODELS for k in S[m][q]['direct'])); O = len(opts)
    dirp = np.array([[[S[m][q]['direct'].get(o, 1e-12) for o in opts] for m in MODELS] for q in D['ids']])
    dtok = np.array([[S[m][q]['ntok'] + 1 for m in MODELS] for q in D['ids']], float)
    gold = np.array([opts.index(g) for g in D['gold']])
    P, T = D['pred'], D['ng'] + D['npr']
    a = D['corr'].mean(axis=(0, 2)); order = [int(x) for x in np.argsort(-a)]
    # features for each question, step t (= number of reasoning calls so far), option
    F = np.zeros((n, KM + 1, O, 11)); cost = np.zeros((n, KM + 1))
    for i in range(n):
        cnt = np.zeros((O, 3)); c0 = dtok[i].sum()
        for t in range(KM + 1):
            if t > 0:
                m = order[(t - 1) % 3]; s = (t - 1) // 3; p = P[i, m, s]; c0 += T[i, m, s]
                if p in opts: cnt[opts.index(p), m] += 1
            cost[i, t] = c0
            tot = max(cnt.sum(), 1)
            F[i, t, :, 0:3] = np.log(np.clip(dirp[i].T, 1e-6, 1))
            F[i, t, :, 3:6] = cnt
            F[i, t, :, 6] = cnt.sum(1) / tot
            F[i, t, :, 7] = (cnt > 0).sum(1)
            F[i, t, :, 8] = (dirp[i].argmax(1)[None, :] == np.arange(O)[:, None]).sum(1)
            F[i, t, :, 9] = t
            F[i, t, :, 10] = (cnt.sum(1) == cnt.sum(1).max()) * (t > 0)
    Y = np.zeros((n, O)); Y[np.arange(n), gold] = 1
    folds = rng.permutation(n) % 5
    PR = np.zeros((n, KM + 1, O))
    for f in range(5):
        tr = folds != f; te = folds == f
        Xtr = F[tr].reshape(-1, 11); ytr = np.repeat(Y[tr][:, None, :], KM + 1, 1).reshape(-1)
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, ytr)
        z = clf.decision_function(F[te].reshape(-1, 11)).reshape(-1, KM + 1, O)
        e = np.exp(z - z.max(2, keepdims=True)); PR[te] = e / e.sum(2, keepdims=True)
    print('==', ds)
    for tau in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97):
        acc = []; cc = []
        for i in range(n):
            for t in range(KM + 1):
                if PR[i, t].max() >= tau or t == KM: break
            acc.append(PR[i, t].argmax() == gold[i]); cc.append(cost[i, t])
        print(f'  TEAM-POST tau={tau}: acc {np.mean(acc)*100:.1f} tok {np.mean(cc):.0f}')
    for tt in (0, 3, 6, 9, 12):
        print(f'  learned fixed t={tt}: acc {(PR[:, tt].argmax(1) == gold).mean()*100:.1f} tok {cost[:, tt].mean():.0f}')
