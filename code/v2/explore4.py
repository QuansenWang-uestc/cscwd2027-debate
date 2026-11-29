"""Exploration (development data only): reviewer-agent signals on disagreement questions (gen_review.py output).
For k in {3, 6}: among questions with >= 2 distinct valid answers, accuracy of plurality vs reviewer picks."""
import sys, os, glob, gzip, json
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from devdata import *

RV = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'v2', 'review')

def load_review(model, ds):
    out = {}
    for f in sorted(glob.glob(os.path.join(RV, f'{model}__{ds}__*__review-*.jsonl.gz'))):
        with gzip.open(f, 'rt') as fh:
            for l in fh:
                r = json.loads(l); out[r['id']] = r['ctx']
    return out

def main(models):
    tot = defaultdict(list)
    for m in models:
        for ds in DATASETS:
            D = load(m, ds); RVd = load_review(m, ds)
            if not RVd: continue
            for k in ['3', '6']:
                acc = defaultdict(list)
                for i in range(D.n):
                    c = RVd[D.ids[i]].get(k)
                    if c is None: continue
                    g = D.gold[i]; cor = [is_correct(a, g, D.typ) for a in c['cands']]
                    cnt = np.array(c['counts'], float)
                    j1 = (np.array(c['j1_fwd']) + np.array(c['j1_rev'])) / 2
                    ver = np.array(c['ver'])
                    plur = int(np.argmax(cnt + 1e-6 * -np.arange(len(cnt))))   # ties: first appearance
                    acc['plur'].append(cor[plur]); acc['any'].append(any(cor))
                    acc['j1f'].append(cor[int(np.argmax(c['j1_fwd']))]); acc['j1r'].append(cor[int(np.argmax(c['j1_rev']))])
                    acc['j1'].append(cor[int(np.argmax(j1))]); acc['ver'].append(cor[int(np.argmax(ver))])
                    acc['j2'].append(cor[c['j2']] if c.get('j2') is not None else cor[plur])
                    acc['j2_parsed'].append(c.get('j2') is not None)
                    acc['j2_trunc'].append(c.get('j2_ngen', 0) >= 640)
                    acc['tie'].append((cnt == cnt.max()).sum() > 1)
                    for b in [0.5, 1, 2]:
                        acc[f'cnt+j1_{b}'].append(cor[int(np.argmax(np.log(cnt) + b * np.log(j1 + 1e-6)))])
                        acc[f'cnt+ver_{b}'].append(cor[int(np.argmax(np.log(cnt) + b * np.log(ver + 1e-6)))])
                    acc['tie->j1'].append(cor[int(np.argmax(cnt + 0.5 * j1))])
                    acc['tie->ver'].append(cor[int(np.argmax(cnt + 0.5 * ver))])
                n = len(acc['plur'])
                line = ' '.join(f'{a}={100*np.mean(v):.1f}' for a, v in acc.items())
                print(f'{m} {ds} k={k} n_dis={n}/{D.n}: {line}', flush=True)
                for a, v in acc.items(): tot[(k, a)] += [np.mean(v) * n, n]
    for k in ['3', '6']:
        print('POOLED k', k, ' '.join(f"{a}={100*sum(tot[(kk,a)][0::2])/sum(tot[(kk,a)][1::2]):.1f}" for (kk, a) in tot if kk == k))

if __name__ == '__main__':
    main(sys.argv[1:] or MODELS)
