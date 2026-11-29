"""Post hoc, exploratory analyses of the cached transcripts (2026-11-24 revision pass; no generation, CPU only).
Nothing here changes a method, knob or pre-registered result. Splits: test (used once for the main comparison) and
fresh (used once for the confirmatory check). Both have already been evaluated, so everything here is exploratory.
Outputs results/posthoc/analysis.json (per setting and pooled) for code/posthoc/write_numbers_posthoc.py.

A. Conformity in debate round 1 on questions whose three initial answers split 2-1 (all three parsable).
B. Wall-clock time per agent call, by round, from the generation meta files (vLLM, one shared GPU).
C. Mixed-model voting teams (same test questions for the three models): vote over one answer of each model.
D. Value of the debate round in independent votes: SC@k curve versus the fixed debate nodes."""
import glob, json, os, sys
from collections import Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import GEN, read_gen, is_correct
from evallib import plurality, find_gen

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT = os.path.join(ROOT, 'results', 'posthoc', 'analysis.json')
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']; DSETS = ['gsm8k', 'arc', 'mmlu']


def gen_file(model, ds, split):
    if split in ('dev', 'test'):
        return find_gen(model, ds, split)
    fs = glob.glob(os.path.join(GEN, f'{model}__{ds}__{split}__*.jsonl.gz'))
    assert len(fs) == 1, fs
    return fs[0]


def conformity(recs):
    """Counts on 2-1 questions: minority/majority agents switching in round 1, and the outcome of the round."""
    c = Counter(); c['q'] = []
    for r in recs:
        typ, g = r['type'], r['gold']
        p0 = [s['pred'] for s in r['rounds'][0]]; p1 = [s['pred'] for s in r['rounds'][1]]
        if any(p is None for p in p0):
            continue
        cnt = Counter(p0)
        if sorted(cnt.values()) != [1, 2]:
            continue
        maj = [a for a, v in cnt.items() if v == 2][0]; mino = [a for a, v in cnt.items() if v == 1][0]
        jm = p0.index(mino); jM = [j for j in range(3) if p0[j] == maj]
        min_ok, maj_ok = is_correct(mino, g, typ), is_correct(maj, g, typ)
        case = 'minc' if min_ok else ('majc' if maj_ok else 'none')
        c['n_21'] += 1; c[f'n_{case}'] += 1
        # minority agent adopts the majority answer; majority agents adopt the minority answer
        c['min_to_maj'] += int(p1[jm] == maj); c['min_keep'] += int(p1[jm] == mino)
        c['maj_to_min'] += sum(int(p1[j] == mino) for j in jM); c['maj_agents'] += 2
        c[f'{case}_min_to_maj'] += int(p1[jm] == maj); c[f'{case}_maj_to_min'] += sum(int(p1[j] == mino) for j in jM)
        # outcome of the debate round (last-round plurality) and of 3 more independent votes (SC@6)
        a1, _ = plurality(p1)
        c[f'{case}_d1_ok'] += int(is_correct(a1, g, typ))
        v6, _ = plurality([s['pred'] for s in r['sc'][:6]])
        c[f'{case}_v6_ok'] += int(is_correct(v6, g, typ))
        # transcript vote after round 1 (6 answers: initial + round 1)
        tp, _ = plurality(p0 + p1)
        c[f'{case}_d1pool_ok'] += int(is_correct(tp, g, typ))
        c[f'{case}_d1_unan'] += int(len(set(p1)) == 1 and p1[0] is not None)
        c[f'{case}_d1_unan_maj'] += int(all(p == maj for p in p1))
        c[f'{case}_d1_unan_min'] += int(all(p == mino for p in p1))
        c['q'].append(dict(case=case, min_to_maj=int(p1[jm] == maj),
                                          d1_ok=int(is_correct(a1, g, typ)), v6_ok=int(is_correct(v6, g, typ)),
                                          d1pool_ok=int(is_correct(tp, g, typ))))
    return dict(c)


def agreement_rates(recs):
    """Pairwise agreement among the three agents' answers: initial round, debate round 1, and independent samples 3-5."""
    def pair_agree(ps):
        if any(p is None for p in ps):
            return None
        return np.mean([ps[0] == ps[1], ps[0] == ps[2], ps[1] == ps[2]])
    a0 = [pair_agree([s['pred'] for s in r['rounds'][0]]) for r in recs]
    a1 = [pair_agree([s['pred'] for s in r['rounds'][1]]) for r in recs]
    a2 = [pair_agree([s['pred'] for s in r['rounds'][2]]) for r in recs]
    ai = [pair_agree([s['pred'] for s in r['sc'][3:6]]) for r in recs]
    m = lambda xs: float(np.mean([x for x in xs if x is not None]))
    return dict(agree_r0=m(a0), agree_r1=m(a1), agree_r2=m(a2), agree_ind=m(ai))


def sc_curve(recs):
    out = []
    for k in range(1, 13):
        out.append(float(np.mean([is_correct(plurality([s['pred'] for s in r['sc'][:k]])[0], r['gold'], r['type'])
                                  for r in recs])))
    return out


def nodes(recs):
    d = {}
    d['d1'] = float(np.mean([is_correct(plurality([s['pred'] for s in r['rounds'][1]])[0], r['gold'], r['type']) for r in recs]))
    d['d2'] = float(np.mean([is_correct(plurality([s['pred'] for s in r['rounds'][2]])[0], r['gold'], r['type']) for r in recs]))
    d['d1_pool'] = float(np.mean([is_correct(plurality([s['pred'] for s in r['rounds'][0] + r['rounds'][1]])[0], r['gold'], r['type']) for r in recs]))
    d['d2_pool'] = float(np.mean([is_correct(plurality([s['pred'] for rd in r['rounds'] for s in rd])[0], r['gold'], r['type']) for r in recs]))
    return d


def runtime(meta, n_calls_r0=12, n_agents=3):
    t = meta['timing']; n = meta['n']
    return dict(n=n, s_per_call_r0=t['round0_s'] / (n * n_calls_r0), s_per_call_r1=t['round1_s'] / (n * n_agents),
                s_per_call_r2=t['round2_s'] / (n * n_agents), shared=t.get('shared_process'), round0_s=t['round0_s'],
                round1_s=t['round1_s'], round2_s=t['round2_s'], finished=meta.get('finished'))


def mixed_team(recs_by_model, nper):
    """Vote over the first nper independent answers of each of the three models (3*nper calls), ties to the earliest
    answer in the order (model 1 answer 1, model 2 answer 1, model 3 answer 1, model 1 answer 2, ...)."""
    ids = [r['id'] for r in recs_by_model[MODELS[0]]]
    for m in MODELS:
        assert [r['id'] for r in recs_by_model[m]] == ids
    ok = []
    for i in range(len(ids)):
        preds = []
        for a in range(nper):
            for m in MODELS:
                preds.append(recs_by_model[m][i]['sc'][a]['pred'])
        r = recs_by_model[MODELS[0]][i]
        ok.append(is_correct(plurality(preds)[0], r['gold'], r['type']))
    return np.array(ok, bool)


res = {'note': __doc__, 'conformity': {}, 'agree': {}, 'sc_curve': {}, 'nodes': {}, 'runtime': {}, 'mixed': {}}
for split in ['test', 'fresh', 'dev']:
    for ds in DSETS:
        rbm = {}
        for m in MODELS:
            f = gen_file(m, ds, split)
            recs = read_gen(f)
            rbm[m] = recs
            key = f'{split}__{m}__{ds}'
            meta = json.load(open(f.replace('.jsonl.gz', '.meta.json')))
            res['runtime'][key] = runtime(meta)
            if split == 'dev':
                continue
            res['conformity'][key] = conformity(recs)
            res['agree'][key] = agreement_rates(recs)
            res['sc_curve'][key] = sc_curve(recs)
            res['nodes'][key] = nodes(recs)
        if split == 'dev':
            continue
        same = all([r['id'] for r in rbm[m]] == [r['id'] for r in rbm[MODELS[0]]] for m in MODELS)
        if not same:
            res['mixed'][f'{split}__{ds}'] = None
            continue
        mx = {}
        for nper in [1, 2, 3, 4]:
            ok = mixed_team(rbm, nper)
            mx[f'mixed_{3 * nper}'] = ok.tolist()
            for m in MODELS:
                mx[f'{m}_sc{3 * nper}'] = [bool(is_correct(plurality([s['pred'] for s in r['sc'][:3 * nper]])[0], r['gold'], r['type']))
                                           for r in rbm[m]]
        mx['ids'] = [r['id'] for r in rbm[MODELS[0]]]
        # pairwise agreement between the first independent answers of two different models (all parsable)
        ag = []
        for i in range(len(mx['ids'])):
            ps = [rbm[m][i]['sc'][0]['pred'] for m in MODELS]
            if all(p is not None for p in ps):
                ag.append(np.mean([ps[0] == ps[1], ps[0] == ps[2], ps[1] == ps[2]]))
        mx['agree_cross'] = float(np.mean(ag))
        res['mixed'][f'{split}__{ds}'] = mx
os.makedirs(os.path.dirname(OUT), exist_ok=True)
tmp = OUT + '.tmp'
json.dump(res, open(tmp, 'w'))
os.replace(tmp, OUT)
print('wrote', OUT)
