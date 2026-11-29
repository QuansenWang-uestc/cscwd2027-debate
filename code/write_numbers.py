"""Write manuscript/numbers.tex from result files only (results/eval/*.json, results/stats.json, results/gen/*.meta.json).
Every line: \\defres{key}{value} % [where] provenance. Regenerated from scratch on every run (no stale keys)."""
import json, os, glob, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
R = os.environ.get('C1_RESULTS', os.path.join(ROOT, 'results'))
OUT = os.environ.get('C1_NUMBERS', os.path.join(ROOT, 'manuscript', 'numbers.tex'))
MODELS = os.environ.get('C1_MODELS', 'qwen25-3b,gemma2-2b,qwen3-1.7b').split(',')
DSETS = ['gsm8k', 'arc', 'mmlu']
TABLE_METHODS = ['single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down', 'ours']
FROZEN = json.load(open(os.path.join(ROOT, 'code', 'frozen.json')))
lines = []


def put(key, val, where, prov):
    lines.append('\\defres{%s}{%s}  %% [%s] %s' % (key, val, where, prov))


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


def sgn(x, d=1):
    v = 100 * x
    s = f'{v:+.{d}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


summ = {(m, d): json.load(open(os.path.join(R, 'eval', f'{m}__{d}.json'))) for m in MODELS for d in DSETS}
stats = json.load(open(os.path.join(R, 'stats.json')))
PROV = 'results/eval/<model>__<dataset>.json; one generation run; knobs selected on dev, test evaluated once'

# ---------------- setup numbers
put('ndev_qwen', summ[('qwen25-3b', 'gsm8k')]['n_dev'], 'Sec. IV-A', 'dev size Qwen2.5-3B (results/eval json n_dev)')
if 'gemma2-2b' in MODELS:
    put('ndev_small', summ[('gemma2-2b', 'gsm8k')]['n_dev'], 'Sec. IV-A', 'dev size gemma-2-2b / Qwen3-1.7B (results/eval json n_dev)')
    assert summ[('qwen3-1.7b', 'gsm8k')]['n_dev'] == summ[('gemma2-2b', 'gsm8k')]['n_dev']
nt = {summ[k]['n_test'] for k in summ}; assert len(nt) == 1
put('ntest', nt.pop(), 'Sec. IV-A', 'test size per (model, dataset), identical for all 9 settings')
put('ntest_total', sum(summ[k]['n_test'] for k in summ), 'Sec. IV-A', 'sum over 9 settings')
metas = [json.load(open(f)) for f in glob.glob(os.path.join(R, 'gen', '*.meta.json'))]
metas = [m for m in metas if m['config'].get('data_version') == 'v2-dev-from-test-pool' and m['config'].get('rounds') == 3
         and m['config'].get('split') in ('dev', 'test')]     # v1 runs only (the fresh split of v2 is counted in code/v2/write_numbers_v2.py)
put('gpu_minutes', f"{sum(m['total_s'] for m in metas) / 60:.0f}", 'Sec. IV-A', f'sum of total_s over {len(metas)} generation runs (results/gen/*.meta.json)')
put('n_calls_total', f"{sum(m['n'] * (12 + 3 * 2) for m in metas):,}".replace(',', '{,}'), 'Sec. IV-A', 'questions x (12 samples + 2 debate rounds x 3 agents)')

# ---------------- main tables (B = 6 and B = 4)
for B in [6, 4]:
    accs = {}
    feasible = {meth: all(meth in summ[(m, d)]['budgets'][str(B)] for m in MODELS for d in DSETS) for meth in TABLE_METHODS}
    TM = [x for x in TABLE_METHODS if feasible[x]]
    for meth in TABLE_METHODS:
        if not feasible[meth]:
            for m in MODELS:
                for d in DSETS:
                    put(f't{B}_{meth}_{m}_{d}', '--', f'Table I B={B}', 'no knob setting with dev cost <= B')
            for suf in ['avg', 'calls', 'gentok', 'tottok']:
                put(f't{B}_{meth}_{suf}', '--', f'Table I B={B}', 'no knob setting with dev cost <= B')
            continue
        for m in MODELS:
            for d in DSETS:
                accs[(meth, m, d)] = summ[(m, d)]['budgets'][str(B)][meth]['test_acc']
    for m in MODELS:
        for d in DSETS:
            best = max(accs[(x, m, d)] for x in TM)
            for meth in TM:
                v = pct(accs[(meth, m, d)])
                if abs(accs[(meth, m, d)] - best) < 1e-12:
                    v = '\\textbf{' + v + '}'
                put(f't{B}_{meth}_{m}_{d}', v, f'Table I B={B}', PROV)
    avg = {meth: np.mean([accs[(meth, m, d)] for m in MODELS for d in DSETS]) for meth in TM}
    calls = {meth: np.mean([summ[(m, d)]['budgets'][str(B)][meth]['test_calls'] for m in MODELS for d in DSETS]) for meth in TM}
    gen = {meth: np.mean([summ[(m, d)]['budgets'][str(B)][meth]['test_gen'] for m in MODELS for d in DSETS]) for meth in TM}
    tot = {meth: np.mean([summ[(m, d)]['budgets'][str(B)][meth]['test_tot'] for m in MODELS for d in DSETS]) for meth in TM}
    bavg = max(avg.values())
    for meth in TM:
        v = pct(avg[meth]); v = '\\textbf{' + v + '}' if abs(avg[meth] - bavg) < 1e-12 else v
        put(f't{B}_{meth}_avg', v, f'Table I B={B}', 'mean of the 9 test accuracies')
        put(f't{B}_{meth}_calls', f'{calls[meth]:.2f}', f'Table I B={B}', 'mean test calls over 9 settings')
        put(f't{B}_{meth}_gentok', f'{gen[meth]:.0f}', f'Table I B={B}', 'mean generated tokens per question over 9 settings')
        put(f't{B}_{meth}_tottok', f'{tot[meth] / 1000:.1f}', f'Table I B={B}', 'mean processed tokens (prompt+generated) per question /1000')
    # pooled differences vs best baseline and each baseline
    for name in ['best_base', 'single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down'] + [k for k in FROZEN['variants'] if k != 'ours']:
        if f'pooled__B{B}__{name}' not in stats:
            put(f'd{B}_{name}', '--', f'text B={B}', 'not available at this budget in every setting'); put(f'd{B}_{name}_ci', '--', f'text B={B}', 'n/a')
            continue
        st = stats[f'pooled__B{B}__{name}']
        put(f'd{B}_{name}', sgn(st['delta']), f'text B={B}', 'results/stats.json pooled mean over 9 settings of (ours - X), paired')
        put(f'd{B}_{name}_ci', f"[{sgn(st['lo'])}, {sgn(st['hi'])}]", f'text B={B}', 'bootstrap 95% CI, 10,000 resamples within settings')
    nwin = sum(1 for m in MODELS for d in DSETS if stats[f'{m}__{d}__B{B}']['best_base']['lo'] > 0)
    nloss = sum(1 for m in MODELS for d in DSETS if stats[f'{m}__{d}__B{B}']['best_base']['hi'] < 0)
    put(f'nwin{B}', nwin, f'text B={B}', 'settings where CI of (ours - best baseline) > 0')
    put(f'nloss{B}', nloss, f'text B={B}', 'settings where CI of (ours - best baseline) < 0')
    whichs = [summ[(m, d)]['budgets'][str(B)]['best_base']['which'] for m in MODELS for d in DSETS]
    for meth in sorted(set(whichs)):
        put(f'nbest{B}_{meth}', whichs.count(meth), f'text B={B}', 'how often each baseline was the dev-selected strongest baseline')
    # significant differences vs individual baselines (Holm within setting)
    for meth in ['single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down']:
        if not feasible[meth]:
            continue
        w = sum(1 for m in MODELS for d in DSETS if stats[f'{m}__{d}__B{B}'][meth]['p_holm'] < 0.05 and stats[f'{m}__{d}__B{B}'][meth]['delta'] > 0)
        l = sum(1 for m in MODELS for d in DSETS if stats[f'{m}__{d}__B{B}'][meth]['p_holm'] < 0.05 and stats[f'{m}__{d}__B{B}'][meth]['delta'] < 0)
        put(f'sigwin{B}_{meth}', w, f'text B={B}', 'Holm-adjusted sign-flip p<0.05, ours better')
        put(f'sigloss{B}_{meth}', l, f'text B={B}', 'Holm-adjusted sign-flip p<0.05, ours worse')

# ---------------- dynamics (test, averaged over 9 settings)
dyn = {k: summ[k]['dyn'] for k in summ}
mean = lambda f: float(np.mean([f(dyn[k]) for k in dyn]))
put('unan3', pct(mean(lambda x: x['unan'][0])), 'Sec. IV', 'share of test questions where the 3 initial answers agree, mean over 9 settings')
put('flip_c2w', pct(mean(lambda x: x['flip_c2w'][0])), 'Sec. IV', 'share of questions whose plurality flips correct->wrong in debate round 1')
put('flip_w2c', pct(mean(lambda x: x['flip_w2c'][0])), 'Sec. IV', 'share of questions whose plurality flips wrong->correct in debate round 1')
put('promptx_r2', f"{mean(lambda x: x['tot_per_call_round'][2] / x['tot_per_call_round'][0]):.1f}", 'Sec. IV', 'processed tokens per call in debate round 2 relative to round 0')

# ---------------- equal-call comparisons (test, pooled over 9 settings): debate vs voting
def node_mean(key, nd):
    return float(np.mean([summ[k][key][nd] for k in summ]))
for nd in ['a1', 'a3', 'v6', 'v9', 'v12', 'd1', 'd2']:
    put(f'node_{nd}', pct(node_mean('node_acc', nd)), 'Sec. V', 'test accuracy of the fixed path ending at this node, mean over 9 settings')
for nd in ['d1', 'd2']:
    put(f'node_{nd}_pool', pct(node_mean('node_acc_pool', nd)), 'Sec. V', 'test accuracy with transcript vote at this debate node, mean over 9 settings')
for a, b in [('d1', 'v6'), ('d2', 'v9')]:
    diffs = [summ[k]['node_acc'][a] - summ[k]['node_acc'][b] for k in summ]
    put(f'gap_{a}_{b}', sgn(np.mean(diffs)), 'Sec. V', 'mean over 9 settings of debate-last-round minus voting accuracy at equal calls')
    put(f'gap_{a}_{b}_abs', pct(abs(np.mean(diffs))), 'Sec. V', 'absolute value of the gap above (for prose)')
    put(f'nset_{a}_lt_{b}', sum(d < 0 for d in diffs), 'Sec. V', 'number of settings (of 9) where debate < voting at equal calls')
    dp = [summ[k]['node_acc_pool'][a] - summ[k]['node_acc'][b] for k in summ]
    put(f'gap_{a}pool_{b}', sgn(np.mean(dp)), 'Sec. V', 'mean over 9 settings of transcript-vote debate minus voting at equal calls')
    dl = [summ[k]['node_acc_pool'][a] - summ[k]['node_acc'][a] for k in summ]
    put(f'gain_pool_{a}', sgn(np.mean(dl)), 'Sec. V', 'mean over 9 settings of transcript vote minus last-round vote')
    put(f'nset_pool_{a}_pos', sum(d > 0 for d in dl), 'Sec. V', 'settings (of 9) where transcript vote > last-round vote')
# ---------------- agreement levels (pooled over settings, weighted by question counts)
tot_n = sum(summ[k]['by_agree'][lev]['n'] for k in summ for lev in ['split', 'majority', 'unanimous'])
for lev in ['split', 'majority', 'unanimous']:
    nl = sum(summ[k]['by_agree'][lev]['n'] for k in summ)
    put(f'fig_agree_{lev}_share', f'{100 * nl / tot_n:.0f}', 'Fig. 3', 'share of test questions with this agreement level after 3 initial answers (pooled)')
    for nd in ['a3', 'v6', 'v9', 'v12', 'd1', 'd2', 'd1_pool', 'd2_pool']:
        num = sum(summ[k]['by_agree'][lev][nd] * summ[k]['by_agree'][lev]['n'] for k in summ if summ[k]['by_agree'][lev]['n'] > 0)
        put(f'fig_agree_{lev}_{nd}', f'{100 * num / nl:.1f}', 'Fig. 3', f'pooled test accuracy, n={nl} questions')
# ---------------- oracle headroom (test)
for b in ['B2', 'B4', 'B6', 'B12']:
    put(f'oracle_{b}', pct(np.mean([summ[k]['oracle'][b] for k in summ])), 'Sec. V', 'per-question oracle on the tree under average budget, mean over 9 settings')
put('oracle_reach', pct(np.mean([summ[k]['oracle_reach'] for k in summ])), 'Sec. V', 'share of questions solved by at least one node, mean over 9 settings')
# ---------------- where the controller stops (B = 6), pooled
for B in [4, 6]:
    paths = {nd: sum(summ[k][f'ours_paths_B{B}'][nd] for k in summ) for nd in ['a1', 'a3', 'v6', 'v9', 'v12', 'd1', 'd2']}
    T = sum(paths.values())
    for nd, c in paths.items():
        put(f'path{B}_{nd}', f'{100 * c / T:.0f}', 'Sec. V', f'share of test questions where the frozen controller stops at {nd} (B={B}), pooled')
    put(f'path{B}_vote', f"{100 * (paths['v6'] + paths['v9'] + paths['v12']) / T:.0f}", 'Sec. V', 'share ending in the vote branch')
    put(f'path{B}_debate', f"{100 * (paths['d1'] + paths['d2']) / T:.0f}", 'Sec. V', 'share ending in the debate branch')
# ---------------- ablations table (B = 4 and 6): mean test accuracy and calls over 9 settings
for B in [4, 6]:
    for v in FROZEN['variants']:
        if all(v in summ[k]['budgets'][str(B)] for k in summ):
            put(f'abl{B}_{v}_acc', pct(np.mean([summ[k]['budgets'][str(B)][v]['test_acc'] for k in summ])), f'Table II B={B}', 'mean test accuracy over 9 settings')
            put(f'abl{B}_{v}_calls', f"{np.mean([summ[k]['budgets'][str(B)][v]['test_calls'] for k in summ]):.2f}", f'Table II B={B}', 'mean test calls over 9 settings')
# ---------------- calibration robustness (5 random 80% dev subsamples)
for B in [4, 6]:
    for v in ['ours', summ[('qwen25-3b', 'gsm8k')]['budgets'][str(B)]['best_base']['which']]:
        pass
    sd = np.mean([np.std([x[0] for x in summ[k]['robust'][str(B)]['ours']]) for k in summ])
    put(f'robsd{B}_ours', f'{100 * sd:.1f}', 'Sec. V', 'mean over settings of the std of test accuracy across 5 dev subsamples (80%)')
    mu = np.mean([np.mean([x[0] for x in summ[k]['robust'][str(B)]['ours']]) for k in summ])
    put(f'robmean{B}_ours', pct(mu), 'Sec. V', 'mean test accuracy across 5 dev subsamples and 9 settings')
for d in DSETS:
    put(f'invalid_{d}', pct(np.mean([summ[(m, d)]['invalid_rate'] for m in MODELS])), 'Supp.', 'share of unparsable answers on test, mean over 3 models')
# ---------------- numerical check of Propositions 1-2 (supplement)
put('pc_nlambda', summ[('qwen25-3b', 'gsm8k')]['prop_check']['n_lambda'], 'Supp.', 'lambda grid size')
put('pc_nrandom', summ[('qwen25-3b', 'gsm8k')]['prop_check']['n_random'], 'Supp.', 'random tree policies per setting')
put('pc_mono', sum(summ[k]['prop_check']['monotone_violations'] for k in summ), 'Supp.', 'monotonicity violations summed over 9 settings')
put('pc_dom', sum(summ[k]['prop_check']['dominance_violations'] for k in summ), 'Supp.', 'dominance violations summed over 9 settings')
# ---------------- supplement: per-setting details
NICE = {'single': 'Single', 'sc': 'SC@$k$', 'ac': 'AC', 'esc': 'ESC', 'debate': 'Debate', 'unanimity': 'Unanimity', 'down': 'DOWN'}
for B in [4, 6]:
    for m in MODELS:
        for d in DSETS:
            st = stats[f'{m}__{d}__B{B}']['best_base']
            put(f'sd{B}_{m}_{d}', sgn(st['delta']), 'Supp.', 'results/stats.json (ours - dev-selected best baseline), test, paired')
            put(f'sd{B}_{m}_{d}_ci', f"[{sgn(st['lo'])}, {sgn(st['hi'])}]", 'Supp.', 'paired bootstrap 95% CI, 10,000 resamples')
            put(f'sd{B}_{m}_{d}_which', NICE[summ[(m, d)]['budgets'][str(B)]['best_base']['which']], 'Supp.', 'dev-selected strongest baseline')
            r = summ[(m, d)]['robust'][str(B)]['ours']
            put(f'rob{B}_{m}_{d}', f"{100 * np.mean([x[0] for x in r]):.1f} $\\pm$ {100 * np.std([x[0] for x in r]):.1f}", 'Supp.', 'mean +- std test acc over 5 dev subsamples (80%)')
for B in [4, 6]:
    put(f'n_debate_r_pos{B}', sum(summ[k]['budgets'][str(B)]['debate']['knob'] >= 1 for k in summ), f'Sec. V B={B}', 'settings where dev selection chose >= 1 debate round for fixed debate')
MNAME = {'qwen25-3b': 'Qwen2.5-3B', 'gemma2-2b': 'Gemma-2-2B', 'qwen3-1.7b': 'Qwen3-1.7B'}
DNAME = {'gsm8k': 'GSM8K', 'arc': 'ARC-Challenge', 'mmlu': 'MMLU'}
put('nloss4_which', '; '.join(f'{MNAME[m]} on {DNAME[d]}, {sgn(stats[f"{m}__{d}__B4"]["best_base"]["delta"])} points' for m in MODELS for d in DSETS
                              if stats[f'{m}__{d}__B4']['best_base']['hi'] < 0), 'Sec. V', 'settings whose CI of (ours - best baseline) lies below zero at B=4')
put('n_unan_infeas4', sum('unanimity' not in summ[k]['budgets']['4'] for k in summ), 'Supp.', 'settings where unanimity stop has no knob with dev cost <= 4')
for m in MODELS:
    for d in DSETS:
        put(f'inv_{m}_{d}', pct(summ[(m, d)]['invalid_rate']), 'Supp.', 'share of unparsable answers among all test answers (12 samples + 6 debate answers)')
        put(f'orc_{m}_{d}', pct(summ[(m, d)]['oracle_reach']), 'Supp.', 'share of test questions solved by at least one node of the tree')
        put(f'a1_{m}_{d}', pct(summ[(m, d)]['node_acc']['a1']), 'Supp.', 'single-agent test accuracy')
# ---------------- frontier figure data: average over models at the same knob, per dataset
for d in DSETS:
    for meth in ['sc', 'ac', 'esc', 'debate', 'unanimity', 'ours', 'debate_pool']:
        sw = [summ[(m, d)]['sweep'][meth] for m in MODELS]
        if meth == 'down':   # DOWN thresholds are dataset quantiles: align by rank
            L = min(len(x) for x in sw); sw = [x[:L] for x in sw]
        L = min(len(x) for x in sw)
        xs = [np.mean([sw[j][i][2] for j in range(len(MODELS))]) for i in range(L)]
        ys = [100 * np.mean([sw[j][i][1] for j in range(len(MODELS))]) for i in range(L)]
        put(f'fig_front_{d}_{meth}_x', ','.join(f'{x:.3f}' for x in xs), 'Fig. 2', 'test sweep over all knob values, averaged over 3 models at equal knob')
        put(f'fig_front_{d}_{meth}_y', ','.join(f'{y:.2f}' for y in ys), 'Fig. 2', 'test sweep, accuracy in %')

with open(OUT, 'w') as f:
    f.write('% Generated by code/write_numbers.py from results/ (do not edit by hand).\n')
    f.write('% Provenance: generation once per (model, dataset, split); dev calibrates, test evaluated once.\n')
    f.write('\n'.join(lines) + '\n')
print('wrote', len(lines), 'keys to', OUT)
