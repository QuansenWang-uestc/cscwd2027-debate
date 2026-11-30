"""MC: fast-consensus escalation vs baselines, cost in total tokens (prompt+generated) and calls."""
import pickle, numpy as np, sys, glob, gzip, json
from collections import defaultdict
from scipy.special import betainc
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
for ds in ('arc', 'mmlu'):
    D = J[ds]; S = load_scores(ds); n = len(D['ids'])
    opts = sorted(set(k for q in D['ids'] for m in MODELS for k in S[m][q]['direct']))
    dirp = np.array([[[S[m][q]['direct'].get(o, 1e-12) for o in opts] for m in MODELS] for q in D['ids']])
    dtok = np.array([[S[m][q]['ntok'] + 1 for m in MODELS] for q in D['ids']], float)
    gold = np.array([opts.index(g) for g in D['gold']])
    P = D['pred']; T = D['ng'] + D['npr']
    a = D['corr'].mean(axis=(0, 2)); order = list(np.argsort(-a)); best = order[0]
    dacc = (dirp.argmax(2) == gold[:, None]).mean(0); dbest = int(np.argmax(dacc))
    def votes(i, seq):
        v = np.zeros(len(opts)); t = 0.0
        for (m, k) in seq:
            p = P[i, m, k]; t += T[i, m, k]
            if p is not None and p in opts: v[opts.index(p)] += 1
        return v, t
    pts = defaultdict(list)
    # baselines
    pts['direct-best'].append(((dirp[:, dbest].argmax(1) == gold).mean(), 1, dtok[:, dbest].mean()))
    pts['direct-ens3'].append(((np.log(dirp).sum(1).argmax(1) == gold).mean(), 3, dtok.sum(1).mean()))
    for k in range(1, 13):
        for name, seq in (('SC-single', [(best, j) for j in range(12)]), ('SC-mixed', seq_rr(order))):
            acc = []; tt = []
            for i in range(n):
                v, t = votes(i, seq[:k]); acc.append(v.argmax() == gold[i] if v.max() > 0 else False); tt.append(t)
            pts[name].append((np.mean(acc), k, np.mean(tt)))
    for thr in (0.8, 0.9, 0.95, 0.99):
        for name, seq in (('AC-single', [(best, j) for j in range(12)]), ('AC-mixed', seq_rr(order))):
            acc = []; tt = []; cc = []
            for i in range(n):
                for k in range(1, 13):
                    v, t = votes(i, seq[:k]); s = sorted(v)[::-1]
                    if 1 - betainc(s[0] + 1, s[1] + 1, 0.5) > thr: break
                acc.append(v.argmax() == gold[i] if v.max() > 0 else False); tt.append(t); cc.append(k)
            pts[name].append((np.mean(acc), np.mean(cc), np.mean(tt)))
    # escalation: direct from all 3 (cost 3 short calls); stop if ensemble posterior >= tau; else k mixed reasoning + c*direct
    lens = np.log(np.clip(dirp, 1e-9, 1)).sum(1); post = np.exp(lens - lens.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)
    for tau in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01):
        for k in (3, 6, 9):
            for c in (0.5, 1.0):
                acc = []; tt = []; cc = []
                for i in range(n):
                    t = dtok[i].sum(); calls = 3
                    if post[i].max() >= tau:
                        acc.append(post[i].argmax() == gold[i])
                    else:
                        v, t2 = votes(i, seq_rr(order)[:k]); t += t2; calls += k
                        acc.append((v + c * dirp[i].sum(0)).argmax() == gold[i])
                    tt.append(t); cc.append(calls)
                pts[f'ESC-fast k{k} c{c}'].append((np.mean(acc), np.mean(cc), np.mean(tt)))
    print('==', ds)
    for name in pts:
        print(name.ljust(18), ' '.join(f'{t:.0f}t/{c:.1f}c:{a*100:.1f}' for a, c, t in sorted(pts[name], key=lambda x: x[2])))
