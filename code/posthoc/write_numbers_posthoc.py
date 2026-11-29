"""Append the post hoc keys (prefix ph_) to manuscript/numbers.tex. Run after code/v2/write_numbers_v2.py.
Source: results/posthoc/summary.json (code/posthoc/summarize.py) and results/posthoc/analysis.json
(code/posthoc/analyze.py). All analyses are post hoc and exploratory (2026-11-24 revision pass): they read the cached
test / fresh / dev transcripts and generation logs, and change no method, knob or pre-registered result."""
import json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.environ.get('C1_NUMBERS', os.path.join(ROOT, 'manuscript', 'numbers.tex'))
S = json.load(open(os.path.join(ROOT, 'results', 'posthoc', 'summary.json')))
A = json.load(open(os.path.join(ROOT, 'results', 'posthoc', 'analysis.json')))
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']; DSETS = ['gsm8k', 'arc', 'mmlu']
lines = []
WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}


def put(key, val, where, prov):
    lines.append('\\defres{%s}{%s}  %% [%s] %s' % (key, val, where, prov))


pct = lambda x, d=1: f'{100 * x:.{d}f}'
def sgn(x, d=1):
    s = f'{100 * x:+.{d}f}'
    return s.replace('-', '$-$')
ci = lambda e: f"[{sgn(e['lo'])}, {sgn(e['hi'])}]"
BOOT = f"paired bootstrap 95% CI, {S['bootstrap']['resamples']:,} resamples stratified, seed {S['bootstrap']['seed']}"

for sp, pre in [('test', 'ph_'), ('fresh', 'ph_fr_')]:
    o = S[sp]
    src = f'results/posthoc/summary.json [{sp}] post hoc; 2-1 questions pooled over 9 settings'
    put(pre + 'n21', f"{o['n_21']:,}".replace(',', '{,}'), 'Sec. V', src + ' (all three initial answers parsable, split 2-1)')
    put(pre + 'nminc', o['n_minc'], 'Sec. V / Supp.', src + ': minority answer correct')
    put(pre + 'nmajc', o['n_majc'], 'Sec. V / Supp.', src + ': majority answer correct')
    put(pre + 'min_to_maj', pct(o['min_to_maj']), 'Sec. V', src + ': share of minority agents whose round-1 answer = majority answer')
    put(pre + 'maj_to_min', pct(o['maj_to_min']), 'Sec. V', src + ': share of majority agents whose round-1 answer = minority answer')
    put(pre + 'minc_giveup', pct(o['minc_min_to_maj']), 'Sec. V', src + ': correct minority agent adopts the (wrong) majority answer')
    put(pre + 'majc_giveup', pct(o['majc_min_to_maj']), 'Sec. V', src + ': wrong minority agent adopts the (correct) majority answer')
    put(pre + 'ratio', f"{o['ratio_majc_minc']:.1f}", 'Sec. V', src + ': n(majority correct) / n(minority correct)')
    for case in ['minc', 'majc']:
        put(pre + f'{case}_d1', pct(o[f'{case}_d1_ok']), 'Sec. V', src + f': [{case}] round-1 plurality correct')
        put(pre + f'{case}_v6', pct(o[f'{case}_v6_ok']), 'Sec. V', src + f': [{case}] vote over 6 independent answers correct')
        put(pre + f'{case}_pool', pct(o[f'{case}_d1pool_ok']), 'Sec. V / Supp.', src + f': [{case}] transcript vote after round 1 correct')
        e = o[f'{case}_d1_minus_v6']
        put(pre + f'{case}_diff', sgn(e['est']), 'Sec. V', src + f': [{case}] debate round 1 minus 6-vote, points')
        put(pre + f'{case}_diff_ci', ci(e), 'Sec. V', BOOT + ' (questions within settings)')
    e = o['giveup_minc_minus_majc']
    put(pre + 'giveup_gap', sgn(e['est']), 'Supp.', src + ': give-up rate correct minority minus wrong minority, points')
    put(pre + 'giveup_gap_ci', ci(e), 'Supp.', BOOT + ' (questions within settings)')
    for f in ['agree_r0', 'agree_r1', 'agree_r2', 'agree_ind', 'agree_cross']:
        put(pre + f, pct(o[f]), 'Sec. V', f'results/posthoc/summary.json [{sp}] mean pairwise agreement ({f}); '
            'r0/r1/r2 = the three agents per round, ind = independent samples 4-6, cross = first answers of the 3 models')
    for c in [3, 6, 9, 12]:
        m = o[f'mixed_{c}']
        msrc = f'results/posthoc/summary.json [{sp}] mixed-model vote, {c} calls ({c // 3} answer(s) per model), mean over 3 benchmarks'
        put(pre + f'mix{c}', pct(m['mix']), 'Sec. V / Supp.', msrc)
        put(pre + f'avg{c}', pct(m['avg_single']), 'Sec. V / Supp.', msrc + ': single-model vote, mean over the 3 models')
        put(pre + f'best{c}', pct(m['best_single']), 'Sec. V / Supp.', msrc + ': best single model per benchmark chosen in hindsight')
        put(pre + f'mix{c}_avg', sgn(m['mix_minus_avg']['est']), 'Sec. V / Supp.', msrc + ': mixed minus single-model mean, points')
        put(pre + f'mix{c}_avg_ci', ci(m['mix_minus_avg']), 'Sec. V / Supp.', BOOT + ' (questions within benchmarks)')
        put(pre + f'mix{c}_best', sgn(m['mix_minus_best']['est']), 'Sec. V / Supp.', msrc + ': mixed minus hindsight-best model, points')
        put(pre + f'mix{c}_best_ci', ci(m['mix_minus_best']), 'Sec. V / Supp.', BOOT + ' (questions within benchmarks)')
        for d in DSETS:
            pb = m['per_bench'][d]
            put(pre + f's_mix{c}_{d}', pct(pb['mix']), 'Supp.', msrc.replace('mean over 3 benchmarks', d))
            for mm in MODELS:
                put(pre + f's_sc{c}_{mm}_{d}', pct(pb['single'][mm]), 'Supp.', msrc.replace('mean over 3 benchmarks', d) + f': SC@{c} of {mm}')

# runtime (GPU wall-clock inside llm.generate / calls of the round), from results/gen/*.meta.json timing
for sp in ['dev', 'test', 'fresh']:
    r = S[sp + '_runtime']
    src = f'results/gen/*__{sp}__*.meta.json timing (9 runs, one shared GPU); time of the round / (questions x calls of the round)'
    pre = 'ph_' if sp == 'test' else f'ph_{sp}_'
    put(pre + 'ms_r0', f"{r['ms_r0']:.1f}", 'Sec. V / Supp.', src + ': independent answers (12 per question, one prompt)')
    put(pre + 'ms_r1', f"{r['ms_r1']:.1f}", 'Sec. V / Supp.', src + ': debate round 1 (3 calls per question)')
    put(pre + 'ms_r2', f"{r['ms_r2']:.1f}", 'Sec. V / Supp.', src + ': debate round 2 (3 calls per question)')
    put(pre + 'sum_r0', f"{r['sum_r0_min']:.1f}", 'Sec. V / Supp.', src + ': minutes summed over the 9 runs, 12 independent answers')
    put(pre + 'sum_r1', f"{r['sum_r1_min']:.1f}", 'Sec. V / Supp.', src + ': minutes summed over the 9 runs, debate round 1')
    put(pre + 'sum_r2', f"{r['sum_r2_min']:.1f}", 'Sec. V / Supp.', src + ': minutes summed over the 9 runs, debate round 2')
ar = S['all_runtime']
put('ph_runs', ar['runs'], 'Sec. V', 'number of generation runs with timing (9 dev + 9 test + 9 fresh)')
put('ph_minratio_r1', f"{ar['min_ratio_r1']:.1f}", 'Sec. V', 'min over the 27 runs of (ms per round-1 call / ms per independent answer)')
put('ph_minratio_r2', f"{ar['min_ratio_r2']:.1f}", 'Supp.', 'min over the 27 runs of (ms per round-2 call / ms per independent answer)')
put('ph_maxratio_r1', f"{ar['max_ratio_r1']:.1f}", 'Supp.', 'max over the 27 runs of (ms per round-1 call / ms per independent answer)')
# per-run table (supplement): ms per call by round
NICE_M = {'qwen25-3b': 'qwen', 'gemma2-2b': 'gemma', 'qwen3-1.7b': 'qwenthree'}
for sp in ['dev', 'test', 'fresh']:
    for m in MODELS:
        for d in DSETS:
            t = A['runtime'][f'{sp}__{m}__{d}']
            for rr in ['r0', 'r1', 'r2']:
                put(f'ph_rt_{sp}_{m}_{d}_{rr}', f"{1000 * t['s_per_call_' + rr]:.1f}", 'Supp.',
                    f'results/gen/{m}__{d}__{sp}__*.meta.json timing; ms per call, {"independent answers" if rr == "r0" else "debate round " + rr[1]}; n={t["n"]} questions')
# per-setting conformity table (supplement)
for sp in ['test', 'fresh']:
    for m in MODELS:
        for d in DSETS:
            c = A['conformity'][f'{sp}__{m}__{d}']
            k = f'ph_c_{sp}_{m}_{d}'
            put(k + '_n', c['n_21'], 'Supp.', f'results/posthoc/analysis.json [{sp} {m} {d}] 2-1 questions')
            put(k + '_m2M', pct(c['min_to_maj'] / c['n_21'], 0), 'Supp.', 'minority agent adopts majority answer, %')
            put(k + '_M2m', pct(c['maj_to_min'] / c['maj_agents'], 0), 'Supp.', 'majority agent adopts minority answer, %')
            nM = c.get('n_majc', 0)
            put(k + '_nmajc', nM, 'Supp.', 'questions with correct majority')
            put(k + '_majc_d1', pct(c.get('majc_d1_ok', 0) / nM, 0) if nM else '--', 'Supp.', 'correct majority kept by debate round 1, %')
            put(k + '_majc_v6', pct(c.get('majc_v6_ok', 0) / nM, 0) if nM else '--', 'Supp.', 'correct majority kept by 6-vote, %')
            nm = c.get('n_minc', 0)
            put(k + '_nminc', nm, 'Supp.', 'questions with correct minority')
            put(k + '_minc_d1', pct(c.get('minc_d1_ok', 0) / nm, 0) if nm else '--', 'Supp.', 'correct minority rescued by debate round 1, %')
            put(k + '_minc_v6', pct(c.get('minc_v6_ok', 0) / nm, 0) if nm else '--', 'Supp.', 'correct minority rescued by 6-vote, %')
put('ph_boot_n', f"{S['bootstrap']['resamples']:,}".replace(',', '{,}'), 'Supp.', 'bootstrap resamples (results/posthoc/summary.json)')
# robustness of the conformity asymmetry: settings (of 9) where minority->majority share > majority->minority share
for sp, pre in [('test', 'ph_'), ('fresh', 'ph_fr_')]:
    n = sum(A['conformity'][f'{sp}__{m}__{d}']['min_to_maj'] / A['conformity'][f'{sp}__{m}__{d}']['n_21'] >
            A['conformity'][f'{sp}__{m}__{d}']['maj_to_min'] / A['conformity'][f'{sp}__{m}__{d}']['maj_agents']
            for m in MODELS for d in DSETS)
    put(pre + 'nset_conform', n, 'reserve / Supp.', f'results/posthoc/analysis.json [{sp}] settings (of 9) with minority->majority share > majority->minority share in round 1')
    put(pre + 'nset_conform_w', WORDS[n], 'text', f'word form of {pre}nset_conform (= {n})')
# word forms
put('ph_runs_w', str(ar['runs']), 'text', 'digits (>= 10)')

txt = open(OUT).read()
start = '% ===== post hoc analyses (code/posthoc/write_numbers_posthoc.py) ====='
if start in txt:
    txt = txt[:txt.index(start)].rstrip('\n') + '\n'
open(OUT, 'w').write(txt + start + '\n' + '\n'.join(lines) + '\n')
print('appended', len(lines), 'ph_ keys to', OUT)
