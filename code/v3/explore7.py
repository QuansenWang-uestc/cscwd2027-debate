"""MC: learned candidate scorer using cross-model direct distributions + mixed reasoning votes (cross-fitted)."""
import pickle, numpy as np, sys, glob, gzip, json
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, 'code/v3')
from lib3 import seq_rr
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
rng = np.random.default_rng(1)
for ds in ('arc', 'mmlu'):
    D = J[ds]; S = load_scores(ds); n = len(D['ids'])
    opts = sorted(set(k for q in D['ids'] for m in MODELS for k in S[m][q]['direct'])); O = len(opts)
    dirp = np.array([[[S[m][q]['direct'].get(o, 1e-12) for o in opts] for m in MODELS] for q in D['ids']])
    gold = np.array([opts.index(g) for g in D['gold']])
    a = D['corr'].mean(axis=(0, 2)); order = list(np.argsort(-a))
    folds = rng.permutation(n) % 5
    for k in (0, 3, 6, 9):
        seq = seq_rr(order)[:k]
        X = np.zeros((n, O, 3 + 3 + 3)); Y = np.zeros((n, O))
        for i in range(n):
            for (m, kk) in seq:
                p = D['pred'][i, m, kk]
                if p in opts: X[i, opts.index(p), 3 + m] += 1
            X[i, :, :3] = np.log(np.clip(dirp[i].T, 1e-6, 1))
            X[i, :, 6:9] = (dirp[i].argmax(1)[None, :] == np.arange(O)[:, None])
            Y[i, gold[i]] = 1
        pl = []; lr = []
        for i in range(n):
            v = X[i, :, 3:6].sum(1) + 1e-3 * dirp[i].sum(0)
            pl.append(v.argmax() == gold[i])
        for f in range(5):
            tr = folds != f; te = folds == f
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr].reshape(-1, 9), Y[tr].ravel())
            s = clf.decision_function(X[te].reshape(-1, 9)).reshape(-1, O)
            lr += list(s.argmax(1) == gold[te])
        print(f'{ds} k={k}: plurality(+direct tiebreak) {np.mean(pl)*100:.1f}  learned {np.mean(lr)*100:.1f}')
