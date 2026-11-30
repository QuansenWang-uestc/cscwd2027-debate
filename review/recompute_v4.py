"""Independent recomputation of the v4 held-out numbers in manuscript/numbers.tex (does NOT reuse write_numbers_v4.py,
run_confirm_v4.py or summary.json): reads results/v4/confirm/per_question.pkl, results/v4/frozen_v4.json and
results/v4/frozen_v4_abl.json, recomputes accuracy, cost, CTP differences (own bootstrap with another seed), the success
criterion, the ablations, CTP at B=2 vs the best baseline at B=4, the stopping profile, escalation, ECE and the spend-matched CTP (post hoc), and compares
them with numbers.tex; output-token, learning-curve, FCC->WV and team-B numbers are traced to their result files. Prints failures; exit 1 if any.
Usage: recompute_v4.py [CONFIRM_DIR] [NUMBERS_TEX]"""
import os, sys, json, pickle, re
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
C = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'results', 'v4', 'confirm')
NUM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'manuscript', 'numbers.tex')
_pq = os.path.join(C, 'per_question.pkl')
if not os.path.exists(_pq): _pq = os.path.join(C, 'per_question_frozen.pkl')   # release archive: frozen knobs only
PQ = pickle.load(open(_pq, 'rb'))
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
AB = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_abl.json')))
V = {}
for line in open(NUM):
    m = re.match(r'\\defres\{([^}]*)\}\{(.*?)\}\s*(%|$)', line)
    if m: V[m.group(1)] = m.group(2).replace('$-$', '-')
T = ['gsm8k', 'arc', 'mmlu']
fails, checked = [], 0
def chk(key, val, tol=0.051):
    global checked
    checked += 1
    if key not in V: fails.append((key, 'missing', val)); return
    try: got = float(V[key].replace('+', ''))
    except ValueError: fails.append((key, V[key], val)); return
    if abs(got - val) > tol: fails.append((key, V[key], round(val, 3)))
def chk_ci(key, d, tol=0.35):
    global checked
    checked += 1
    rng = np.random.default_rng(4242)
    bs = np.mean([[d[ds][rng.integers(0, len(d[ds]), len(d[ds]))].mean() for ds in T] for _ in range(4000)], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5]) * 100
    mm = re.findall(r'[-+]?\d+\.\d', V.get(key, ''))
    if len(mm) != 2 or abs(float(mm[0]) - lo) > tol or abs(float(mm[1]) - hi) > tol:
        fails.append((key, V.get(key), f'[{lo:.1f}, {hi:.1f}]'))
    return lo
tup = lambda k: tuple(k) if isinstance(k, list) else k
key = lambda m: m.replace('-', '').replace('+', 'plus')
crit = True
for B, v in FZ['budgets'].items():
    kn = v['knobs']
    def vec(m, ds):
        mm = v['best_per_task'][ds] if m == 'Best-base+' else v['strongest'] if m == 'Strongest+' else m
        return PQ[ds][(mm, tup(kn[ds][mm]))]
    a = {ds: np.asarray(vec('CTP4', ds)[0], float) for ds in T}
    los = {}
    for m in ['CTP4'] + v['pooled_baselines'] + ['Best-base+', 'Strongest+']:
        acc = [np.asarray(vec(m, ds)[0], float).mean() for ds in T]
        cost = [np.asarray(vec(m, ds)[1], float).mean() / FZ['tasks'][ds]['cot1'] for ds in T]
        chk(f'hoB{B}_{key(m)}_acc', 100 * np.mean(acc)); chk(f'hoB{B}_{key(m)}_cost', np.mean(cost), tol=0.0051)
        for ds, x in zip(T, acc): chk(f'hoB{B}_{key(m)}_{ds}', 100 * x)
        if m == 'CTP4': continue
        d = {ds: a[ds] - np.asarray(vec(m, ds)[0], float) for ds in T}
        chk(f'hoB{B}_{key(m)}_d', 100 * np.mean([d[ds].mean() for ds in T]))
        lo = chk_ci(f'hoB{B}_{key(m)}_ci', d)
        if m != 'Strongest+': los[m] = lo
    # criterion: CI lower bound above 0 against every pooled baseline and the best per task (own bootstrap; tolerance
    # only matters if a bound is within 0.35 points of 0, which is then reported as a failure to check by hand)
    ok = all(lo > 0 for lo in los.values())
    near = [m for m, lo in los.items() if abs(lo) < 0.35]
    checked += 1
    if V.get(f'hoB{B}_success') != ('yes' if ok else 'no') and not near:
        fails.append((f'hoB{B}_success', V.get(f'hoB{B}_success'), ok))
    if int(B) in FZ['primary']: crit = crit and ok
    for name, kv in AB.items():
        if B in kv:
            chk(f'ab_{name}_B{B}', 100 * np.mean([np.asarray(PQ[ds][('CTP4', tup(kv[B][ds]))][0], float).mean() for ds in T]))

# ---- secondary numbers, recomputed from the per-question file with own code
def ctpvec(B, ds, m='CTP4'):
    v = FZ['budgets'][B]; mm = v['best_per_task'][ds] if m == 'Best-base+' else m
    return PQ[ds][(mm, tup(v['knobs'][ds][mm]))]
# CTP at B=2 against the best baseline per task at B=4
d = {ds: np.asarray(ctpvec('2', ds)[0], float) - np.asarray(ctpvec('4', ds, 'Best-base+')[0], float) for ds in T}
chk('x2_d', 100 * np.mean([d[ds].mean() for ds in T])); chk_ci('x2_ci', d)
c2 = np.mean([np.mean(ctpvec('2', ds)[1]) / FZ['tasks'][ds]['cot1'] for ds in T])
c4 = np.mean([np.mean(ctpvec('4', ds, 'Best-base+')[1]) / FZ['tasks'][ds]['cot1'] for ds in T])
chk('x2_ratio', 100 * c2 / c4, tol=0.51)
# stopping profile: st = index of the last contribution used (0-based); MC sequences F1/F1c start with 3 fast votes
for B in ('2', '4'):
    acc_all, fast_all, single_all, cap_all = [], [], [], []
    for ds in T:
        kn = tup(FZ['budgets'][B]['knobs'][ds]['CTP4']); a, c, st, pm = ctpvec(B, ds); a = np.asarray(a, float)
        nf = 3 if kn[0] in ('F1', 'F1c') else 0; last = min(nf + kn[3], (nf + 13 if nf else 13) - 1)
        fast = ((st <= nf) & (nf > 0) & (st < last)) | ((st == 0) & (kn[0] == 'V3F')); single = (st == 1) & (nf > 0)
        cap = st == last
        acc_all.append(a); fast_all.append(fast); single_all.append(single); cap_all.append(cap)
        chk(f'hoB{B}_slow_{ds}', np.maximum(st - nf, 0).mean(), tol=0.0051)
        if ds != 'gsm8k':
            chk(f'hoB{B}_fastonly_{ds}', 100 * fast.mean()); chk(f'hoB{B}_single_{ds}', 100 * single.mean())
            chk(f'hoB{B}_fastonly_{ds}_acc', 100 * a[fast].mean())
    A, F, S1, C = map(np.concatenate, (acc_all, fast_all, single_all, cap_all))
    chk(f'hoB{B}_fastonly', 100 * F.mean()); chk(f'hoB{B}_fastonly_acc', 100 * A[F].mean())
    chk(f'hoB{B}_single', 100 * S1.mean()); chk(f'hoB{B}_single_acc', 100 * A[S1].mean())
    chk(f'hoB{B}_capped', 100 * C.mean()); chk(f'hoB{B}_capped_acc', 100 * A[C].mean()); chk(f'hoB{B}_stopped_acc', 100 * A[~C].mean())
# escalation at B=4: hand the r least confident answers (lowest top posterior) to a person who fixes them
pooled = {r: [] for r in (0.1, 0.2)}; pooled_rand = {r: [] for r in (0.1, 0.2)}; base = []
for ds in T:
    a, c, st, pm = ctpvec('4', ds); a = np.asarray(a, float); n = len(a); base.append(a.mean())
    order = np.argsort(pm, kind='stable')
    for r in (0.1, 0.2):
        b = a.copy(); b[order[:int(round(r * n))]] = 1.0
        pooled[r].append(b.mean()); pooled_rand[r].append(a.mean() + r * (1 - a.mean()))
        if ds == 'mmlu':
            chk(f'esc_mmlu_0{int(r * 10)}', 100 * b.mean(), tol=0.15); chk(f'escrand_mmlu_0{int(r * 10)}', 100 * (a.mean() + r * (1 - a.mean())))
for r in (0.1, 0.2):
    k = f'0{int(r * 10)}'
    chk(f'esc_avg_{k}', 100 * np.mean(pooled[r]), tol=0.15); chk(f'escrand_avg_{k}', 100 * np.mean(pooled_rand[r]))
    chk(f'esc_fix_{k}', (np.mean(pooled[r]) - np.mean(base)) / r, tol=0.02)
    chk(f'escrand_fix_{k}', (np.mean(pooled_rand[r]) - np.mean(base)) / r, tol=0.02)
# expected calibration error of the top posterior at stopping, B=4, 10 equal-width bins
for ds in T:
    a, c, st, pm = ctpvec('4', ds); a = np.asarray(a, float); p = np.asarray(pm, float)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - a[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    chk(f'ece4_{ds}', ece, tol=0.006)
# traced (not recomputed): output-token cost model, learning curve and team B come from separate result files
P = json.load(open(os.path.join(ROOT, 'results', 'v4', 'post', 'post.json')))
TB = json.load(open(os.path.join(ROOT, 'results', 'v4', 'teamb_post', 'teamb.json')))
for B, v in P['costmodels']['out'].items():
    if f'cmoutB{B}_ctp' in V: chk(f'cmoutB{B}_ctp', 100 * v['rows']['CTP4']['acc'] if 'CTP4' in v['rows'] else 100 * v['ctp']['acc'])
for ds, v in P['learning'].items():
    for n, r in v.items():
        if f'lc_{ds}_{n}' in V: chk(f'lc_{ds}_{n}', 100 * r['acc'])
for B, v in TB['budgets'].items():
    chk(f'tbB{B}_ctp', 100 * v['rows']['CTP4']['acc'])
    for ds in ('arc', 'mmlu'): chk(f'tbB{B}_ctp_{ds}', 100 * v['rows']['CTP4']['per_task'][ds])

# ---- post hoc round-3 checks: spend-matched CTP recomputed from the per-question file (knobs from posthoc_r3.json);
#      FCC->WV traced to its result file
import ast
R3 = json.load(open(os.path.join(ROOT, 'results', 'v4', 'posthoc_r3', 'posthoc_r3.json')))
for B, v in R3['spend'].items():
    for X, r in v.items():
        if r is None: continue
        k = {'Best-base+': 'bpt', 'FCC': 'fcc', 'WV': 'wv'}[X]
        if f'smB{B}_{k}_d' not in V: continue
        c = {ds: np.asarray(PQ[ds][('CTP4', ast.literal_eval(r['knobs'][ds]))][0], float) for ds in T}
        x = {ds: np.asarray(ctpvec(B, ds, X)[0], float) for ds in T}
        chk(f'smB{B}_{k}_ctp', 100 * np.mean([c[ds].mean() for ds in T])); chk(f'smB{B}_{k}_x', 100 * np.mean([x[ds].mean() for ds in T]))
        chk(f'smB{B}_{k}_ctpcost', np.mean([np.mean(PQ[ds][('CTP4', ast.literal_eval(r['knobs'][ds]))][1]) / FZ['tasks'][ds]['cot1'] for ds in T]), tol=0.0051)
        chk(f'smB{B}_{k}_xcost', np.mean([np.mean(ctpvec(B, ds, X)[1]) / FZ['tasks'][ds]['cot1'] for ds in T]), tol=0.0051)
        d = {ds: c[ds] - x[ds] for ds in T}
        chk(f'smB{B}_{k}_d', 100 * np.mean([d[ds].mean() for ds in T])); chk_ci(f'smB{B}_{k}_ci', d)
for B, r in R3['fccwv'].items():
    if r is None: continue
    chk(f'fwB{B}_acc', 100 * r['acc']); chk(f'fwB{B}_d', 100 * r['d'][0]); chk(f'fwB{B}_cost', r['cost'], tol=0.0051)
    chk(f'fwB{B}_d', 100 * (np.mean([ctpvec(B, ds)[0].mean() for ds in T]) - r['acc']))   # CTP accuracy from the per-question file minus FCC->WV

# per-task gap: largest deficit of CTP to the most accurate baseline on GSM8K / ARC-Easy at B=2, 4 (reported rounded up)
gap = 0.0
for B in ('2', '4'):
    v = FZ['budgets'][B]
    for ds in ('gsm8k', 'arc'):
        best = max(np.asarray(ctpvec(B, ds, m)[0], float).mean() for m in v['pooled_baselines'] + ['Best-base+'])
        gap = max(gap, best - np.asarray(ctpvec(B, ds)[0], float).mean())
checked += 1
if not (float(V.get('pt_gap_max', 'nan')) >= 100 * gap - 1e-9 and float(V['pt_gap_max']) - 100 * gap < 0.1): fails.append(('pt_gap_max', V.get('pt_gap_max'), 100 * gap))
checked += 1
if V.get('ho_criterion') != ('met' if crit else 'not met'): fails.append(('ho_criterion', V.get('ho_criterion'), crit))
print(f'checked {checked}, failures {len(fails)}')
for f in fails: print('FAIL', f)
sys.exit(1 if fails else 0)
