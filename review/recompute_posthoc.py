"""Independent recomputation of the post hoc numbers (ph_* keys) from the raw transcripts and generation logs.
Does not import anything from code/ (own reader, plurality, correctness, bootstrap). Point estimates must match
numbers.tex exactly at the printed precision; CI endpoints are recomputed with a different bootstrap seed and must lie
within TOL_CI points of the printed ones. Also re-derives node_a3 / node_d1 / node_d2 used in the new sentences.
Run: env -u PYTHONPATH /home/zyc/auto/research/_shared/venv/bin/python review/recompute_posthoc.py"""
import glob, gzip, json, os, re, random
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GEN = os.path.join(ROOT, 'results', 'gen')
NUM = open(os.path.join(ROOT, 'manuscript', 'numbers.tex')).read()
VAL = dict(re.findall(r'\\defres\{([^}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}', NUM))
MODELS = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']; DSETS = ['gsm8k', 'arc', 'mmlu']
TOL_CI = 0.6
fails, checks = [], 0


def load(model, ds, split):
    fs = []
    for f in glob.glob(os.path.join(GEN, f'{model}__{ds}__{split}__*.jsonl.gz')):
        cfg = json.load(open(f[:-9] + '.meta.json'))['config']
        if split == 'fresh' or (cfg.get('data_version') == 'v2-dev-from-test-pool' and cfg.get('rounds') == 3):
            fs.append(f)
    assert len(fs) == 1, (model, ds, split, fs)
    with gzip.open(fs[0], 'rt') as fh:
        recs = [json.loads(l) for l in fh]
    return recs, json.load(open(fs[0][:-9] + '.meta.json'))


def right(a, gold, typ):
    if a is None:
        return False
    if typ == 'num':
        try:
            return abs(float(a) - float(gold)) < 1e-6
        except ValueError:
            return False
    return a == gold


def plur(xs):
    cnt = {}
    for x in xs:
        if x is not None:
            cnt[x] = cnt.get(x, 0) + 1
    if not cnt:
        return None
    top = max(cnt.values())
    return next(x for x in xs if x is not None and cnt[x] == top)


def fmt(x, d=1):
    return f'{x:.{d}f}'


def sfmt(x):
    s = f'{x:+.1f}'
    return s.replace('-', '$-$')


def check(key, val):
    global checks
    checks += 1
    if key not in VAL:
        fails.append(f'{key}: missing'); return
    if VAL[key] != val:
        fails.append(f'{key}: numbers.tex {VAL[key]} vs recomputed {val}')


def check_ci(key, lo, hi):
    global checks
    checks += 1
    m = re.match(r'\[(.*), (.*)\]', VAL.get(key, ''))
    if not m:
        fails.append(f'{key}: missing CI'); return
    p = [float(v.replace('$-$', '-')) for v in m.groups()]
    if abs(p[0] - lo) > TOL_CI or abs(p[1] - hi) > TOL_CI:
        fails.append(f'{key}: printed {p} vs independent bootstrap [{lo:.2f}, {hi:.2f}]')


def boot(strata, stat, seed=777, nb=4000):
    rng = random.Random(seed); vals = []
    for _ in range(nb):
        vals.append(stat([[s[rng.randrange(len(s))] for _ in range(len(s))] for s in strata]))
    vals.sort()
    return 100 * vals[int(0.025 * nb)], 100 * vals[int(0.975 * nb) - 1]


A_CONF = {}
DATA = {sp: {(m, d): load(m, d, sp) for m in MODELS for d in DSETS} for sp in ['dev', 'test', 'fresh']}

for sp, pre in [('test', 'ph_'), ('fresh', 'ph_fr_')]:
    tot = dict(n=0, minc=0, majc=0, m2M=0, M2m=0, minc_g=0, majc_g=0, majc_d1=0, majc_v6=0, majc_tp=0, minc_d1=0, minc_v6=0, minc_tp=0)
    strata_minc, strata_majc, strata_gap = [], [], []
    agree = {k: [] for k in ['r0', 'r1', 'r2', 'ind']}
    nodes = {'a3': [], 'd1': [], 'd2': []}
    for (m, d), (recs, meta) in DATA[sp].items():
        row = dict(n=0, m2M=0, M2m=0, majc=0, majc_d1=0, majc_v6=0, minc=0, minc_d1=0, minc_v6=0)
        smi, sma, sg = [], [], []
        ag = {k: [] for k in agree}
        acc = {k: 0 for k in nodes}
        for r in recs:
            typ, g = r['type'], r['gold']
            p0 = [x['pred'] for x in r['rounds'][0]]; p1 = [x['pred'] for x in r['rounds'][1]]; p2 = [x['pred'] for x in r['rounds'][2]]
            ind = [x['pred'] for x in r['sc'][3:6]]
            for k, ps in [('r0', p0), ('r1', p1), ('r2', p2), ('ind', ind)]:
                if None not in ps:
                    ag[k].append(((ps[0] == ps[1]) + (ps[0] == ps[2]) + (ps[1] == ps[2])) / 3)
            acc['a3'] += right(plur([x['pred'] for x in r['sc'][:3]]), g, typ)
            acc['d1'] += right(plur(p1), g, typ); acc['d2'] += right(plur(p2), g, typ)
            if None in p0 or len(set(p0)) != 2:
                continue
            maj = next(x for x in p0 if p0.count(x) == 2); mino = next(x for x in p0 if p0.count(x) == 1)
            jm = p0.index(mino)
            row['n'] += 1
            row['m2M'] += p1[jm] == maj
            row['M2m'] += sum(p1[j] == mino for j in range(3) if j != jm)
            d1ok = right(plur(p1), g, typ); v6ok = right(plur([x['pred'] for x in r['sc'][:6]]), g, typ)
            tpok = right(plur(p0 + p1), g, typ)
            if right(mino, g, typ):
                row['minc'] += 1; row['minc_d1'] += d1ok; row['minc_v6'] += v6ok
                tot['minc_g'] += p1[jm] == maj; tot['minc_tp'] += tpok
                smi.append(d1ok - v6ok); sg.append(('c', p1[jm] == maj))
            elif right(maj, g, typ):
                row['majc'] += 1; row['majc_d1'] += d1ok; row['majc_v6'] += v6ok
                tot['majc_g'] += p1[jm] == maj; tot['majc_tp'] += tpok
                sma.append(d1ok - v6ok); sg.append(('w', p1[jm] == maj))
            else:
                sg.append(('n', 0))
        A_CONF[(sp, m, d)] = (row['m2M'] / row['n'], row['M2m'] / (2 * row['n']))
        for k in ['n', 'm2M', 'M2m', 'majc', 'majc_d1', 'majc_v6', 'minc', 'minc_d1', 'minc_v6']:
            tot[k] += row[k]
        strata_minc.append(smi); strata_majc.append(sma); strata_gap.append(sg)
        for k in agree:
            agree[k].append(sum(ag[k]) / len(ag[k]))
        for k in nodes:
            nodes[k].append(acc[k] / len(recs))
        # per-setting supplement table (integers)
        k = f'ph_c_{sp}_{m}_{d}'
        check(k + '_n', str(row['n'])); check(k + '_m2M', fmt(100 * row['m2M'] / row['n'], 0))
        check(k + '_M2m', fmt(100 * row['M2m'] / (2 * row['n']), 0))
        check(k + '_nmajc', str(row['majc'])); check(k + '_nminc', str(row['minc']))
        check(k + '_majc_d1', fmt(100 * row['majc_d1'] / row['majc'], 0)); check(k + '_majc_v6', fmt(100 * row['majc_v6'] / row['majc'], 0))
        check(k + '_minc_d1', fmt(100 * row['minc_d1'] / row['minc'], 0)); check(k + '_minc_v6', fmt(100 * row['minc_v6'] / row['minc'], 0))
    nconf = sum(1 for (m, d) in DATA[sp] for c in [A_CONF[(sp, m, d)]] if c[0] > c[1])
    check(pre + 'nset_conform', str(nconf))
    n = tot['n']
    check(pre + 'n21', f'{n:,}'.replace(',', '{,}')); check(pre + 'nminc', str(tot['minc'])); check(pre + 'nmajc', str(tot['majc']))
    check(pre + 'min_to_maj', fmt(100 * tot['m2M'] / n)); check(pre + 'maj_to_min', fmt(100 * tot['M2m'] / (2 * n)))
    check(pre + 'minc_giveup', fmt(100 * tot['minc_g'] / tot['minc'])); check(pre + 'majc_giveup', fmt(100 * tot['majc_g'] / tot['majc']))
    check(pre + 'ratio', fmt(tot['majc'] / tot['minc']))
    for c in ['minc', 'majc']:
        check(pre + f'{c}_d1', fmt(100 * tot[f'{c}_d1'] / tot[c])); check(pre + f'{c}_v6', fmt(100 * tot[f'{c}_v6'] / tot[c]))
        check(pre + f'{c}_pool', fmt(100 * tot[f'{c}_tp'] / tot[c]))
        check(pre + f'{c}_diff', sfmt(100 * (tot[f'{c}_d1'] - tot[f'{c}_v6']) / tot[c]))
        st = [s for s in (strata_minc if c == 'minc' else strata_majc) if s]
        check_ci(pre + f'{c}_diff_ci', *boot(st, lambda ss: sum(map(sum, ss)) / sum(map(len, ss))))
    def gap(ss):
        flat = [x for s in ss for x in s]
        c = [v for t, v in flat if t == 'c']; w = [v for t, v in flat if t == 'w']
        return sum(c) / len(c) - sum(w) / len(w)
    check(pre + 'giveup_gap', sfmt(100 * gap(strata_gap))); check_ci(pre + 'giveup_gap_ci', *boot(strata_gap, gap))
    for k in agree:
        check(pre + 'agree_' + k, fmt(100 * sum(agree[k]) / 9))
    if sp == 'test':
        for k in nodes:
            check('node_' + k, fmt(100 * sum(nodes[k]) / 9))
    # mixed-model teams
    cross = []
    for c in [3, 6, 9, 12]:
        j = c // 3; mixes, avgs, bests, sa, sb = [], [], [], [], []
        for d in DSETS:
            rs = {m: DATA[sp][(m, d)][0] for m in MODELS}
            ids = [r['id'] for r in rs[MODELS[0]]]
            assert all([r['id'] for r in rs[m]] == ids for m in MODELS)
            mix = [right(plur([rs[m][i]['sc'][a]['pred'] for a in range(j) for m in MODELS]), rs[MODELS[0]][i]['gold'], rs[MODELS[0]][i]['type'])
                   for i in range(len(ids))]
            sing = {m: [right(plur([x['pred'] for x in r['sc'][:c]]), r['gold'], r['type']) for r in rs[m]] for m in MODELS}
            acc = {m: sum(v) / len(v) for m, v in sing.items()}
            best = max(MODELS, key=lambda m: acc[m])
            mixes.append(sum(mix) / len(mix)); avgs.append(sum(acc.values()) / 3); bests.append(acc[best])
            sa.append([mix[i] - sum(sing[m][i] for m in MODELS) / 3 for i in range(len(ids))])
            sb.append([mix[i] - sing[best][i] for i in range(len(ids))])
            check(pre + f's_mix{c}_{d}', fmt(100 * mixes[-1]))
            for m in MODELS:
                check(pre + f's_sc{c}_{m}_{d}', fmt(100 * acc[m]))
            if c == 3:
                ag = [((p[0] == p[1]) + (p[0] == p[2]) + (p[1] == p[2])) / 3 for p in
                      ([rs[m][i]['sc'][0]['pred'] for m in MODELS] for i in range(len(ids))) if None not in p]
                cross.append(sum(ag) / len(ag))
        mean3 = lambda xs: sum(xs) / 3
        check(pre + f'mix{c}', fmt(100 * mean3(mixes))); check(pre + f'avg{c}', fmt(100 * mean3(avgs))); check(pre + f'best{c}', fmt(100 * mean3(bests)))
        bm = lambda ss: sum(sum(s) / len(s) for s in ss) / len(ss)
        check(pre + f'mix{c}_avg', sfmt(100 * bm(sa))); check(pre + f'mix{c}_best', sfmt(100 * bm(sb)))
        check_ci(pre + f'mix{c}_avg_ci', *boot(sa, bm)); check_ci(pre + f'mix{c}_best_ci', *boot(sb, bm))
    check(pre + 'agree_cross', fmt(100 * sum(cross) / 3))

# runtime from the generation logs
ratios1, ratios2 = [], []
for sp in ['dev', 'test', 'fresh']:
    pre = 'ph_' if sp == 'test' else f'ph_{sp}_'
    r0s, r1s, r2s, t0, t1, t2 = [], [], [], 0, 0, 0
    for (m, d), (recs, meta) in DATA[sp].items():
        t = meta['timing']; n = len(recs)
        assert n == meta['n']
        a, b, c = 1000 * t['round0_s'] / (12 * n), 1000 * t['round1_s'] / (3 * n), 1000 * t['round2_s'] / (3 * n)
        r0s.append(a); r1s.append(b); r2s.append(c); ratios1.append(b / a); ratios2.append(c / a)
        t0 += t['round0_s']; t1 += t['round1_s']; t2 += t['round2_s']
        for rr, v in [('r0', a), ('r1', b), ('r2', c)]:
            check(f'ph_rt_{sp}_{m}_{d}_{rr}', fmt(v))
    check(pre + 'ms_r0', fmt(sum(r0s) / 9)); check(pre + 'ms_r1', fmt(sum(r1s) / 9)); check(pre + 'ms_r2', fmt(sum(r2s) / 9))
    check(pre + 'sum_r0', fmt(t0 / 60)); check(pre + 'sum_r1', fmt(t1 / 60)); check(pre + 'sum_r2', fmt(t2 / 60))
check('ph_runs', str(len(ratios1))); check('ph_minratio_r1', fmt(min(ratios1))); check('ph_maxratio_r1', fmt(max(ratios1)))
check('ph_minratio_r2', fmt(min(ratios2)))
print(f'{checks} checks, {len(fails)} failures')
for f in fails:
    print('  FAIL', f)
