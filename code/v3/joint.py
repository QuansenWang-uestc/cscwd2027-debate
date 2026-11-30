"""v3: joint (cross-model) view of all cached generations. Every question used so far
(old dev, old test, 2026-11-23 fresh) is DEVELOPMENT data for v3 (REDESIGN round 3)."""
import os, sys, glob, json, gzip, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from common import is_correct
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']
DATASETS = ['gsm8k', 'arc', 'mmlu']
GEN = os.path.join(ROOT, 'results', 'gen')

def _read(p):
    with gzip.open(p, 'rt') as f:
        return [json.loads(l) for l in f]

def gen_file(model, ds, split, gendir=GEN):
    fs = sorted(glob.glob(os.path.join(gendir, f'{model}__{ds}__{split}__*.jsonl.gz')))
    good = []
    for f in fs:
        cfg = json.load(open(f.replace('.jsonl.gz', '.meta.json')))['config']
        if cfg.get('rounds') in (1, 3) and cfg.get('n_sc') == 12:
            good.append(f)
    assert len(good) == 1, (model, ds, split, fs)
    return good[0]

def build(ds, splits, gendir=GEN):
    """Return dict of arrays over questions answered by all three models."""
    per = {}
    for m in MODELS:
        d = {}
        for sp in splits:
            for r in _read(gen_file(m, ds, sp, gendir)):
                d[r['id']] = (sp, r)
        per[m] = d
    ids = [i for i in per[MODELS[0]] if all(i in per[m] for m in MODELS)]
    typ = 'num' if ds == 'gsm8k' else 'mc'
    n, M, K = len(ids), len(MODELS), 12
    pred = np.empty((n, M, K), object); corr = np.zeros((n, M, K), bool)
    lp = np.zeros((n, M, K)); ng = np.zeros((n, M, K)); npr = np.zeros((n, M, K)); trunc = np.zeros((n, M, K), bool)
    dpred = np.empty((n, M, 3, 3), object); dcorr = np.zeros((n, M, 3, 3), bool); dng = np.zeros((n, M, 3, 3)); dnp = np.zeros((n, M, 3, 3))
    gold, split = [], []
    for i, q in enumerate(ids):
        sp, r0 = per[MODELS[0]][q]; gold.append(r0['gold']); split.append(sp)
        for j, m in enumerate(MODELS):
            r = per[m][q][1]
            assert r['gold'] == r0['gold']
            for k, s in enumerate(r['sc']):
                pred[i, j, k] = s['pred']; corr[i, j, k] = r['gold'] is not None and is_correct(s['pred'], r['gold'], typ)
                lp[i, j, k] = s['mean_lp'] if s['mean_lp'] is not None else -5.0
                ng[i, j, k] = s['n_gen']; npr[i, j, k] = s['n_prompt']; trunc[i, j, k] = s['finish'] == 'length'
            for t in range(len(r['rounds'])):
                for a in range(3):
                    s = r['rounds'][t][a]
                    dpred[i, j, t, a] = s['pred']; dcorr[i, j, t, a] = r['gold'] is not None and is_correct(s['pred'], r['gold'], typ)
                    dng[i, j, t, a] = s['n_gen']; dnp[i, j, t, a] = s['n_prompt']
    # canonicalise numeric answers so that equal values vote together
    if typ == 'num':
        def canon(p):
            if p is None: return None
            try: return repr(round(float(p), 6))
            except ValueError: return p
        pred = np.vectorize(canon, otypes=[object])(pred); dpred = np.vectorize(canon, otypes=[object])(dpred)
    return dict(ds=ds, typ=typ, ids=ids, gold=gold, split=np.array(split), pred=pred, corr=corr, lp=lp, ng=ng,
                npr=npr, trunc=trunc, dpred=dpred, dcorr=dcorr, dng=dng, dnp=dnp)

if __name__ == '__main__':
    out = {}
    for ds in DATASETS:
        out[ds] = build(ds, ('dev', 'test', 'fresh'))
        J = out[ds]
        print(ds, len(J['ids']), {s: int((J['split'] == s).sum()) for s in ('dev', 'test', 'fresh')},
              'acc per model', J['corr'].mean(axis=(0, 2)).round(3), 'tokens/call', J['ng'].mean(axis=(0, 2)).round(0))
    pickle.dump(out, open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'wb'))
