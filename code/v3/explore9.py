"""MC: cheap cross-mode agreement as a stopping signal before escalating to mixed reasoning (AC)."""
import pickle, numpy as np, sys, glob, gzip, json
from collections import defaultdict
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
for ds in ('arc', 'mmlu'):
    D = J[ds]; S = load_scores(ds); n = len(D['ids'])
    opts = sorted(set(k for q in D['ids'] for m in MODELS for k in S[m][q]['direct']))
    dirp = np.array([[[S[m][q]['direct'].get(o, 1e-12) for o in opts] for m in MODELS] for q in D['ids']])
    dtok = np.array([[S[m][q]['ntok'] + 1 for m in MODELS] for q in D['ids']], float)
    da = dirp.argmax(2); gold = np.array([opts.index(g) for g in D['gold']])
    P, T = D['pred'], D['ng'] + D['npr']
    a = D['corr'].mean(axis=(0, 2)); order = [int(x) for x in np.argsort(-a)]
    def ac_mixed(i, thr, prior=None, start=0):
        v = np.zeros(len(opts)); t = 0.0; k = 0
        for k in range(1, 13):
            m = order[(k - 1) % 3]; s = (k - 1) // 3
            p = P[i, m, s]; t += T[i, m, s]
            if p in opts: v[opts.index(p)] += 1
            w = sorted(v)[::-1]
            if 1 - betainc(w[0] + 1, w[1] + 1, 0.5) > thr: break
        pr = v + (1e-3 * dirp[i].sum(0) if prior is None else prior)
        return pr.argmax() == gold[i], k, t
    print('==', ds, 'direct agree frac', ((da[:, 0] == da[:, 1]) & (da[:, 1] == da[:, 2])).mean())
    for thr in (0.8, 0.9, 0.95):
        r = [ac_mixed(i, thr) for i in range(n)]
        print(f' AC-mixed thr={thr}: acc {np.mean([x[0] for x in r])*100:.1f} calls {np.mean([x[1] for x in r]):.2f} tok {np.mean([x[2] for x in r]):.0f}')
        for gate in ('all3', '2of3'):
            acc = []; cc = []; tt = []
            for i in range(n):
                cnt = np.bincount(da[i], minlength=len(opts))
                ok = cnt.max() == 3 if gate == 'all3' else cnt.max() >= 2
                t0 = dtok[i].sum()
                if ok and gate == 'all3':
                    acc.append(cnt.argmax() == gold[i]); cc.append(3); tt.append(t0)
                else:
                    x = ac_mixed(i, thr, prior=0.5 * dirp[i].sum(0)); acc.append(x[0]); cc.append(3 + x[1]); tt.append(t0 + x[2])
            print(f'   gate={gate}: acc {np.mean(acc)*100:.1f} calls {np.mean(cc):.2f} tok {np.mean(tt):.0f}')
