"""Pooled numbers and paired bootstrap CIs for the post hoc analyses (input: results/posthoc/analysis.json from
analyze.py; output: results/posthoc/summary.json). Exploratory: no method or knob is changed.
Bootstrap: 10,000 resamples of questions, stratified by setting (conformity) or benchmark (mixed teams), seed 20261124."""
import json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
A = json.load(open(os.path.join(ROOT, 'results', 'posthoc', 'analysis.json')))
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']; DSETS = ['gsm8k', 'arc', 'mmlu']
NB, SEED = 10000, 20261124
out = {'bootstrap': dict(resamples=NB, seed=SEED)}


def strat_boot(groups, stat):
    """groups: list of per-stratum arrays (rows = questions); stat(list of arrays) -> float."""
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(NB):
        bs.append(stat([g[rng.integers(0, len(g), len(g))] for g in groups]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=float(stat(groups)), lo=float(lo), hi=float(hi))


for split in ['test', 'fresh']:
    o = out[split] = {}
    keys = [f'{split}__{m}__{d}' for m in MODELS for d in DSETS]
    C = {}
    for k in keys:
        for a, b in A['conformity'][k].items():
            if a != 'q':
                C[a] = C.get(a, 0) + b
    o['n_21'] = C['n_21']; o['n_minc'] = C['n_minc']; o['n_majc'] = C['n_majc']; o['n_none'] = C['n_none']
    o['min_to_maj'] = C['min_to_maj'] / C['n_21']
    o['maj_to_min'] = C['maj_to_min'] / C['maj_agents']
    for case in ['minc', 'majc']:
        n = C[f'n_{case}']
        for f in ['min_to_maj', 'd1_ok', 'v6_ok', 'd1pool_ok']:
            o[f'{case}_{f}'] = C[f'{case}_{f}'] / n
        o[f'{case}_maj_to_min'] = C[f'{case}_maj_to_min'] / (2 * n)
    o['ratio_majc_minc'] = C['n_majc'] / C['n_minc']
    # paired CIs, stratified by setting
    for case in ['minc', 'majc']:
        groups = [np.array([[q['d1_ok'], q['v6_ok']] for q in A['conformity'][k]['q'] if q['case'] == case], float)
                  for k in keys]
        groups = [g for g in groups if len(g)]
        pooled = lambda gs: float(np.mean(np.concatenate(gs)[:, 0] - np.concatenate(gs)[:, 1]))
        o[f'{case}_d1_minus_v6'] = strat_boot(groups, pooled)
    # conformity: correct minority vs wrong minority (majority correct) give-up rates, difference CI
    gm = [np.array([[q['min_to_maj'], q['case'] == 'minc', q['case'] == 'majc'] for q in A['conformity'][k]['q']], float)
          for k in keys]
    def gap(gs):
        x = np.concatenate(gs)
        return float(x[x[:, 1] == 1, 0].mean() - x[x[:, 2] == 1, 0].mean())
    o['giveup_minc_minus_majc'] = strat_boot(gm, gap)
    # pairwise agreement and SC curve, mean over the nine settings
    for f in ['agree_r0', 'agree_r1', 'agree_r2', 'agree_ind']:
        o[f] = float(np.mean([A['agree'][k][f] for k in keys]))
    o['sc_curve'] = np.mean([A['sc_curve'][k] for k in keys], axis=0).tolist()
    for f in ['d1', 'd2', 'd1_pool', 'd2_pool']:
        o[f'node_{f}'] = float(np.mean([A['nodes'][k][f] for k in keys]))
    # mixed-model voting teams
    o['agree_cross'] = float(np.mean([A['mixed'][f'{split}__{d}']['agree_cross'] for d in DSETS]))
    for c in [3, 6, 9, 12]:
        per = {}
        g_avg, g_best = [], []
        for d in DSETS:
            mx = A['mixed'][f'{split}__{d}']
            mix = np.array(mx[f'mixed_{c}'], float)
            sing = np.array([mx[f'{m}_sc{c}'] for m in MODELS], float)       # 3 x n
            best = int(np.argmax(sing.mean(1)))                                # chosen in hindsight on this split
            per[d] = dict(mix=float(mix.mean()), single={m: float(sing[i].mean()) for i, m in enumerate(MODELS)},
                          best_model=MODELS[best])
            g_avg.append(np.stack([mix, sing.mean(0)], 1)); g_best.append(np.stack([mix, sing[best]], 1))
        bench_mean = lambda gs: float(np.mean([np.mean(g[:, 0] - g[:, 1]) for g in gs]))
        o[f'mixed_{c}'] = dict(per_bench=per,
                               mix=float(np.mean([per[d]['mix'] for d in DSETS])),
                               avg_single=float(np.mean([np.mean(list(per[d]['single'].values())) for d in DSETS])),
                               best_single=float(np.mean([per[d]['single'][per[d]['best_model']] for d in DSETS])),
                               mix_minus_avg=strat_boot(g_avg, bench_mean), mix_minus_best=strat_boot(g_best, bench_mean))
# runtime per call (GPU wall-clock inside llm.generate, divided by the calls of the round)
R = A['runtime']
for split in ['dev', 'test', 'fresh']:
    rs = [v for k, v in R.items() if k.startswith(split + '__')]
    assert len(rs) == 9
    out[split + '_runtime'] = dict(
        ms_r0=1000 * float(np.mean([r['s_per_call_r0'] for r in rs])),
        ms_r1=1000 * float(np.mean([r['s_per_call_r1'] for r in rs])),
        ms_r2=1000 * float(np.mean([r['s_per_call_r2'] for r in rs])),
        min_ratio_r1=float(min(r['s_per_call_r1'] / r['s_per_call_r0'] for r in rs)),
        min_ratio_r2=float(min(r['s_per_call_r2'] / r['s_per_call_r0'] for r in rs)),
        sum_r0_min=float(sum(r['round0_s'] for r in rs) / 60), sum_r1_min=float(sum(r['round1_s'] for r in rs) / 60),
        sum_r2_min=float(sum(r['round2_s'] for r in rs) / 60), runs=len(rs))
allr = list(R.values())
out['all_runtime'] = dict(runs=len(allr), min_ratio_r1=float(min(r['s_per_call_r1'] / r['s_per_call_r0'] for r in allr)),
                          min_ratio_r2=float(min(r['s_per_call_r2'] / r['s_per_call_r0'] for r in allr)),
                          max_ratio_r1=float(max(r['s_per_call_r1'] / r['s_per_call_r0'] for r in allr)))
p = os.path.join(ROOT, 'results', 'posthoc', 'summary.json')
json.dump(out, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)
print('wrote', p)
