"""Append the fresh-data keys (prefix fr_) to manuscript/numbers.tex. Run after code/write_numbers.py (which rewrites
the file from scratch). Sources: results/v2/eval_fresh/{summary,describe,stats_extra}.json (single confirmatory run of
run_eval_v2.py on the fresh split + descriptive analyses), data/fresh_manifest.json, results/gen/*__fresh__*.meta.json,
results/v2/score/*__fresh__*.meta.json.
Also appends word forms (suffix _w) of small counts used in running text."""
import glob, json, os, re
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
E = os.path.join(ROOT, 'results', 'v2', 'eval_fresh')
OUT = os.environ.get('C1_NUMBERS', os.path.join(ROOT, 'manuscript', 'numbers.tex'))
S = json.load(open(os.path.join(E, 'summary.json')))
D = json.load(open(os.path.join(E, 'describe.json')))
X = json.load(open(os.path.join(E, 'stats_extra.json')))
MAN = json.load(open(os.path.join(ROOT, 'data', 'fresh_manifest.json')))
ST = S['stats']
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']; DSETS = ['gsm8k', 'arc', 'mmlu']
KEYS = [f'{m}__{d}' for m in MODELS for d in DSETS]
MAIN = ['single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down', 'old', 'pac']   # compared in the fresh table
ABL = ['pac_k1', 'pact', 'fast']
NICE = {'single': 'Single', 'sc': 'SC@$k$', 'ac': 'AC', 'esc': 'ESC', 'debate': 'Debate', 'unanimity': 'Unanimity', 'down': 'DOWN'}
PROV = 'results/v2/eval_fresh/summary.json; fresh split evaluated once, knobs selected on the earlier dev+test questions'
lines = []


def put(key, val, where, prov):
    lines.append('\\defres{%s}{%s}  %% [%s] %s' % (key, val, where, prov))


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


def sgn(x, d=1):
    s = f'{100 * x:+.{d}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


def ci(e):
    return f"[{sgn(e['lo'])}, {sgn(e['hi'])}]"


# ---------------- fresh split and generation
for d in DSETS:
    put(f'fr_n_{d}', MAN['benchmarks'][d]['n_fresh'], 'Sec. V / Supp.', 'data/fresh_manifest.json n_fresh')
ntot = sum(MAN['benchmarks'][d]['n_fresh'] for d in DSETS)
put('fr_n_total', f'{ntot:,}'.replace(',', '{,}'), 'Sec. V', 'sum of the three fresh benchmark samples')
put('fr_n_mmlu_pool', f"{MAN['benchmarks']['mmlu']['pool']:,}".replace(',', '{,}'), 'Supp.', 'unused MMLU test questions before the draw')
metas = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, 'results', 'gen', '*__fresh__*.meta.json'))]
assert len(metas) == 9
put('fr_gen_calls', f"{sum(m['n'] * 18 for m in metas):,}".replace(',', '{,}'), 'Supp.', 'fresh questions x 3 models x (12 samples + 2 debate rounds x 3 agents)')
smetas = [json.load(open(f)) for f in glob.glob(os.path.join(ROOT, 'results', 'v2', 'score', '*__fresh__*.meta.json'))]
assert len(smetas) == 9
put('fr_fast_prompts', f"{sum(m['n_prompts'] for m in smetas):,}".replace(',', '{,}'), 'Supp.', 'fast-agent prompts on the fresh split (results/v2/score meta)')

# ---------------- replication of the descriptive findings (fresh)
mean = lambda f: float(np.mean([f(D[k]) for k in KEYS]))
for nd in ['a1', 'a3', 'v6', 'v9', 'v12', 'd1', 'd2']:
    put(f'fr_node_{nd}', pct(mean(lambda x: x['node_acc'][nd])), 'Sec. V', 'describe.json node accuracy (last-round vote), mean over 9 settings')
put('fr_nset_d1_lt_v6', sum(D[k]['node_acc']['d1'] < D[k]['node_acc']['v6'] for k in KEYS), 'Sec. V', 'settings (of 9) with 1 debate round < 6 votes')
put('fr_nset_d2_lt_v9', sum(D[k]['node_acc']['d2'] < D[k]['node_acc']['v9'] for k in KEYS), 'Sec. V', 'settings (of 9) with 2 debate rounds < 9 votes')
for r in ['d1', 'd2']:
    put(f'fr_node_{r}_pool', pct(mean(lambda x: x['node_acc_pool'][r])), 'Sec. V', 'transcript vote accuracy, mean over 9 settings')
    put(f'fr_gain_pool_{r}', sgn(mean(lambda x: x['node_acc_pool'][r] - x['node_acc'][r])), 'Sec. V', 'transcript vote minus last-round vote, mean over 9 settings')
put('fr_unan3', pct(mean(lambda x: x['by_agree']['unanimous']['n'] / x['n'])), 'Sec. V', 'share of fresh questions whose 3 initial answers agree, mean over 9 settings')
put('fr_oracle_B2', pct(mean(lambda x: x['oracle']['B2'])), 'Sec. V', 'per-question oracle on the tree at 2 calls on average, mean over 9 settings')
put('fr_oracle_B12', pct(mean(lambda x: x['oracle']['B12'])), 'Supp.', 'per-question oracle on the tree at 12 calls on average, mean over 9 settings')
put('fr_ndev_qwen', S['settings']['qwen25-3b__gsm8k']['n_dev'], 'Supp.', 'development questions per benchmark for the fresh check, Qwen2.5-3B (earlier dev + test)')
assert len({S['settings'][f'{m}__{d}']['n_dev'] for m in ['gemma2-2b', 'qwen3-1.7b'] for d in DSETS}) == 1
put('fr_ndev_small', S['settings']['gemma2-2b__gsm8k']['n_dev'], 'Supp.', 'development questions per benchmark for the fresh check, Gemma-2-2B and Qwen3-1.7B')

# ---------------- tables: accuracy / calls per setting, means
for B in ['4', '6']:
    feas = {m: all(m in S['settings'][k]['budgets'][B] for k in KEYS) for m in MAIN + ABL}
    for k in KEYS:
        info = S['settings'][k]['budgets'][B]
        best = max(info[m]['acc'] for m in MAIN if m in info)
        m_, d_ = k.split('__')
        for m in MAIN + ABL:
            if m not in info:
                put(f'fr_t{B}_{m}_{m_}_{d_}', '--', f'Supp. fresh B={B}', 'no knob with dev cost <= B' if m != 'fast' else 'fast agent alone: multiple choice only')
                put(f'fr_c{B}_{m}_{m_}_{d_}', '--', f'Supp. fresh B={B}', 'n/a')
                continue
            v = pct(info[m]['acc'])
            if m in MAIN and abs(info[m]['acc'] - best) < 1e-12:
                v = '\\textbf{' + v + '}'
            put(f'fr_t{B}_{m}_{m_}_{d_}', v, f'Supp. fresh B={B}', PROV)
            put(f'fr_a{B}_{m}_{m_}_{d_}', pct(info[m]['acc']), f'Sec. V B={B}', 'same accuracy without table bolding (for running text)')
            put(f'fr_c{B}_{m}_{m_}_{d_}', f"{info[m]['calls']:.2f}", f'Supp. fresh B={B}', 'mean calls on the fresh questions')
    avgs = {m: np.mean([S['settings'][k]['budgets'][B][m]['acc'] for k in KEYS]) for m in MAIN + ABL if feas[m]}
    bavg = max(v for m, v in avgs.items() if m in MAIN)
    for m in MAIN + ABL:
        if not feas[m]:
            put(f'fr_t{B}_{m}_avg', '--', f'Supp. fresh B={B}', 'not available in every setting'); put(f'fr_t{B}_{m}_calls', '--', f'Supp. fresh B={B}', 'n/a')
            continue
        v = pct(avgs[m]); v = '\\textbf{' + v + '}' if (m in MAIN and abs(avgs[m] - bavg) < 1e-12) else v
        put(f'fr_t{B}_{m}_avg', v, f'Sec. V / Supp. fresh B={B}', 'mean of the 9 fresh accuracies')
        put(f'fr_t{B}_{m}_calls', f"{np.mean([S['settings'][k]['budgets'][B][m]['calls'] for k in KEYS]):.2f}", f'Sec. V / Supp. fresh B={B}', 'mean fresh calls over 9 settings')
    # pooled differences: FPC (pac) - X  (run_eval_v2.py statistics)
    for c in ['best_base', 'single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down', 'old', 'pac_k1', 'pact']:
        e = ST.get(f'pooled__B{B}__{c}')
        put(f'fr_d{B}_fpc_{c}', sgn(e['delta']) if e else '--', f'Sec. V B={B}', 'pooled mean over 9 settings of (FPC - X), fresh, paired' if e else 'not available in every setting')
        put(f'fr_d{B}_fpc_{c}_ci', ci(e) if e else '--', f'Sec. V B={B}', 'paired bootstrap 95% CI, 10,000 resamples within settings')
        put(f'fr_d{B}_fpc_{c}_full', f"{sgn(e['delta'])} {ci(e)}" if e else '--', f'Supp. fresh B={B}', 'difference and CI in one cell (table)')
    # pooled differences: analysed controller (old) - X  (stats_fresh_extra.py)
    for c in ['best_base', 'single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down']:
        e = X.get(f'pooled__B{B}__old-{c}')
        put(f'fr_d{B}_old_{c}', sgn(e['delta']) if e else '--', f'Sec. V B={B}', 'stats_extra.json pooled (controller - X), fresh' if e else 'not available in every setting')
        put(f'fr_d{B}_old_{c}_ci', ci(e) if e else '--', f'Sec. V B={B}', 'paired bootstrap 95% CI, 10,000 resamples within settings')
        put(f'fr_d{B}_old_{c}_full', f"{sgn(e['delta'])} {ci(e)}" if e else '--', f'Supp. fresh B={B}', 'difference and CI in one cell (table)')
    # per-setting FPC - strongest baseline
    nwin = nloss = 0
    for k in KEYS:
        e = ST[f'{k}__B{B}']['best_base']; w = e['which']; m_, d_ = k.split('__')
        put(f'fr_sd{B}_{m_}_{d_}', sgn(e['delta']), f'Supp. fresh B={B}', 'FPC - dev-selected strongest baseline, fresh, paired')
        put(f'fr_sd{B}_{m_}_{d_}_ci', ci(e), f'Supp. fresh B={B}', 'paired bootstrap 95% CI')
        put(f'fr_sd{B}_{m_}_{d_}_which', NICE[w], f'Supp. fresh B={B}', 'dev-selected strongest baseline')
        p = ST[f'{k}__B{B}'][w].get('p_holm')
        put(f'fr_sd{B}_{m_}_{d_}_p', f'{p:.2f}' if p is not None else '--', f'Supp. fresh B={B}', 'sign-flip p, Holm over the 7 baselines')
        nwin += e['lo'] > 0; nloss += e['hi'] < 0
    put(f'fr_nsigbest{B}', sum(1 for k in KEYS if ST[f'{k}__B{B}'][ST[f'{k}__B{B}']['best_base']['which']].get('p_holm', 1) < 0.05),
        f'Supp. fresh B={B}', 'settings where FPC vs its strongest baseline has Holm-adjusted p < 0.05')
    put(f'fr_nwin{B}', nwin, f'Sec. V B={B}', 'settings where the CI of (FPC - strongest baseline) lies above 0')
    put(f'fr_nloss{B}', nloss, f'Sec. V B={B}', 'settings where the CI of (FPC - strongest baseline) lies below 0')
    nsig = sum(1 for k in KEYS for c in ['single', 'sc', 'ac', 'esc', 'debate', 'unanimity', 'down']
               if c in ST[f'{k}__B{B}'] and ST[f'{k}__B{B}'][c].get('p_holm', 1) < 0.05 and ST[f'{k}__B{B}'][c]['delta'] < 0)
    put(f'fr_nsigloss{B}', nsig, f'Supp. fresh B={B}', '(setting, baseline) pairs with Holm p < 0.05 and FPC worse')
    put(f'fr_nc0_{B}', sum(1 for k in KEYS if S['settings'][k]['budgets'][B]['pac']['knob'][0] == 0), f'Supp. fresh B={B}', 'settings where dev selection chose c = 0 (FPC = Adaptive-Consistency)')
    put(f'fr_fastonly{B}_qwen_arc', pct(D['qwen25-3b__arc'][f'pac_fast_only_B{B}']), f'Sec. V B={B}', 'share of questions FPC answers with the fast call alone, Qwen2.5-3B ARC')
put('fr_fast_qwen_arc', pct(D['qwen25-3b__arc']['fast']), 'Sec. V', 'fast agent alone, Qwen2.5-3B ARC-Challenge, fresh')
put('fr_fast_mc_avg', pct(np.mean([D[k]['fast'] for k in KEYS if 'fast' in D[k] and D[k]['fast'] is not None])), 'Supp.', 'fast agent alone, mean over the 6 multiple-choice settings')
put('fr_cot1_mc_avg', pct(np.mean([D[k]['cot1'] for k in KEYS if D[k].get('fast') is not None])), 'Supp.', 'one CoT agent, mean over the 6 multiple-choice settings')

# ---------------- word forms (suffix _w) of the small counts that the running text spells out ("eight of nine").
# Values are read from the keys written above and by code/write_numbers.py, so they cannot diverge from the digits.
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
cur = {}
for src in open(OUT).read().splitlines() + lines:
    mm = re.match(r'\\defres\{([^}]*)\}\{([^}]*)\}', src)
    if mm:
        cur[mm.group(1)] = mm.group(2)
for k in ['nset_d1_lt_v6', 'nset_d2_lt_v9', 'nset_pool_d1_pos', 'nset_pool_d2_pos', 'n_debate_r_pos6', 'nbest6_ac',
          'nloss4', 'fr_nset_d1_lt_v6', 'fr_nset_d2_lt_v9']:
    put(f'{k}_w', WORDS[int(cur[k])], 'text', f'word form of {k} (= {cur[k]})')

with open(OUT, 'a') as f:
    f.write('% ---- fresh-data check, appended by code/v2/write_numbers_v2.py (do not edit by hand)\n')
    f.write('\n'.join(lines) + '\n')
print('appended', len(lines), 'fr_ keys to', OUT)
