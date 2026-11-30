"""Round-2 revision (post hoc): compare CTP (frozen pipeline, all knobs) against old + new label-using baselines.
  (1) frozen budget rule (dev-selected knob, dev mean cost <= B*cot1), three cost models:
        tot = total tokens (paper), out = output tokens only (unit: mean output tokens of one slow vote on dev),
        lat = critical-path decode tokens (parallel calls count once; same unit as out)
  (2) Best-base+ = per task, the baseline (old or new) with the best dev accuracy under the rule; Strongest+ = the single
      baseline with the best pooled dev accuracy.
  (3) hindsight oracle: per task, the best held-out accuracy over ALL baseline (method, knob) pairs whose held-out mean
      cost <= B*cot1 (optimistic for the baselines).
  (4) equal cost: per task and method, the two-knob randomised mixture on the dev upper hull whose dev cost is exactly
      B*cot1 (dev mixture), and the held-out upper hull at exactly B*cot1 (oracle mixture; same for CTP).
Paired stratified bootstrap (10,000, seed 20261128) of CTP minus each comparator, equal task weights.
Input results/v3/r2/baselines.pkl; output results/v3/r2/analysis.json"""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE); sys.path.insert(0, V3)
ROOT = os.path.abspath(os.path.join(V3, '..', '..'))
from budget import select, boot_diff
D = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'r2', 'baselines.pkl'), 'rb'))
TASKS = ['gsm8k', 'arc', 'mmlu']; BUD = [2, 3, 4, 6]
OLD = ['SC-single', 'AC-single', 'ESC-single', 'SC-team', 'AC-team', 'ESC-team', 'Fast-best', 'Fast-team', 'Gate-AC']
NEW = ['WV', 'FCC', 'CISC', 'Gate+']; BASE = OLD + NEW
CI = {'tot': 1, 'out': 2, 'lat': 4}
groups = np.concatenate([[t] * D[t]['n_ho'] for t in TASKS])

def unit(ds, cm): return D[ds]['cot1'] if cm == 'tot' else D[ds]['cot1_out']

def view(R, cm):  # {(m,k): (acc, cost)} for a cost model
    return {k: (v[0], v[CI[cm]]) for k, v in R.items()}

def sel_all(cm, B):
    """per task: {method: (knob, dev_acc, dev_cost)}"""
    return {ds: select(view(D[ds]['res']['dev'], cm), unit(ds, cm), B) for ds in TASKS}

def ho(ds, m, k): return D[ds]['res']['ho'][(m, k)]

def summarize(per_task_vecs, cm, costs):
    acc = float(np.mean([v.mean() for v in per_task_vecs])); return acc

def hull_mix(points, C):
    """points: list of (cost, acc, key). Max acc of a two-point mixture with expected cost exactly C (or single point
    with cost <= C if no point above C). Returns (acc, [(w, key), ...])."""
    below = [p for p in points if p[0] <= C + 1e-9]; above = [p for p in points if p[0] > C + 1e-9]
    if not below: return None
    best = max(below, key=lambda p: (p[1], -p[0])); res = (best[1], [(1.0, best[2])])
    for a in below:
        for b in above:
            w = (b[0] - C) / (b[0] - a[0]); acc = w * a[1] + (1 - w) * b[1]
            if acc > res[0] + 1e-12: res = (acc, [(w, a[2]), (1 - w, b[2])])
    return res

def mix_vec(ds, comps, cm):
    a = sum(w * ho(ds, *k)[0] for w, k in comps); c = sum(w * ho(ds, *k)[CI[cm]] for w, k in comps); return a, c

def thin(points, maxn=60):
    """keep the dev upper hull candidates only (pareto points) to keep the pair search small"""
    pts = sorted(points, key=lambda p: (p[0], -p[1])); out = []; best = -1
    for p in pts:
        if p[1] > best + 1e-12: out.append(p); best = p[1]
    return out

OUT = {}
for cm in ('tot', 'out', 'lat'):
    OUT[cm] = {}
    for B in BUD:
        S = sel_all(cm, B); rows = {}
        vec = {}
        for m in BASE + ['CTP']:
            if not all(m in S[ds] for ds in TASKS):
                rows[m] = dict(feasible=[ds for ds in TASKS if m in S[ds]],
                               per_task={ds: dict(knob=str(S[ds][m][0]), dev_acc=S[ds][m][1], ho_acc=float(ho(ds, m, S[ds][m][0])[0].mean()))
                                         for ds in TASKS if m in S[ds]})
                continue
            v = [ho(ds, m, S[ds][m][0]) for ds in TASKS]
            vec[m] = np.concatenate([x[0] for x in v])
            rows[m] = dict(ho_acc=float(np.mean([x[0].mean() for x in v])), dev_acc=float(np.mean([S[ds][m][1] for ds in TASKS])),
                           ho_cost=float(np.mean([x[CI[cm]].mean() / unit(ds, cm) for x, ds in zip(v, TASKS)])),
                           per_task={ds: dict(knob=str(S[ds][m][0]), dev_acc=S[ds][m][1], ho_acc=float(x[0].mean()),
                                              ho_cost=float(x[CI[cm]].mean() / unit(ds, cm))) for x, ds in zip(v, TASKS)})
        # Best-base+ (per task, dev-best baseline) and the old Best-base (old baselines only)
        for tag, pool in (('Best-base+', BASE), ('Best-base', OLD)):
            pick = {ds: max([m for m in pool if m in S[ds]], key=lambda m: (S[ds][m][1], -S[ds][m][2])) for ds in TASKS}
            v = [ho(ds, pick[ds], S[ds][pick[ds]][0]) for ds in TASKS]; vec[tag] = np.concatenate([x[0] for x in v])
            rows[tag] = dict(ho_acc=float(np.mean([x[0].mean() for x in v])), dev_acc=float(np.mean([S[ds][pick[ds]][1] for ds in TASKS])),
                             ho_cost=float(np.mean([x[CI[cm]].mean() / unit(ds, cm) for x, ds in zip(v, TASKS)])),
                             per_task={ds: dict(method=pick[ds], knob=str(S[ds][pick[ds]][0]), ho_acc=float(x[0].mean()))
                                       for x, ds in zip(v, TASKS)})
        pooled = [m for m in BASE if m in vec]
        strongest = max(pooled, key=lambda m: rows[m]['dev_acc']); rows['Strongest+'] = dict(rows[strongest], method=strongest)
        vec['Strongest+'] = vec[strongest]
        # hindsight oracle over all baseline (method, knob) pairs, held-out cost <= B*unit
        hv = []; hpt = {}
        for ds in TASKS:
            C = B * unit(ds, cm); best = None
            for (m, k), v in D[ds]['res']['ho'].items():
                if m in BASE and v[CI[cm]].mean() <= C and (best is None or v[0].mean() > best[0]): best = (v[0].mean(), m, k)
            hv.append(ho(ds, best[1], best[2])[0]); hpt[ds] = dict(method=best[1], knob=str(best[2]), ho_acc=float(best[0]))
        vec['Hindsight'] = np.concatenate(hv); rows['Hindsight'] = dict(ho_acc=float(np.mean([x.mean() for x in hv])), per_task=hpt)
        # bootstrap CTP minus comparators
        for m in list(vec):
            if m == 'CTP': continue
            p, lo, hi = boot_diff(vec['CTP'], vec[m], groups); rows[m]['d_ctp'] = [float(p), float(lo), float(hi)]
        # equal cost mixtures (dev hull -> held-out expectation; held-out hull = oracle), per method
        mix = {}
        for m in BASE + ['CTP', 'ALLBASE']:
            dvv, hvv, ok = [], [], True; detail = {}
            for ds in TASKS:
                C = B * unit(ds, cm); Rd, Rh = D[ds]['res']['dev'], D[ds]['res']['ho']
                keys = [k for k in Rd if (k[0] == m or (m == 'ALLBASE' and k[0] in BASE))]
                md = hull_mix(thin([(Rd[k][CI[cm]].mean(), Rd[k][0].mean(), k) for k in keys]), C)
                mh = hull_mix(thin([(Rh[k][CI[cm]].mean(), Rh[k][0].mean(), k) for k in keys]), C)
                if md is None or mh is None: ok = False; break
                a, c = mix_vec(ds, md[1], cm); dvv.append(a); hvv.append(mix_vec(ds, mh[1], cm)[0])
                detail[ds] = dict(dev_mix_ho_acc=float(a.mean()), dev_mix_ho_cost=float(c.mean() / unit(ds, cm)),
                                  ho_hull_acc=float(mh[0]), comps=[(float(w), str(k)) for w, k in md[1]])
            if ok: mix[m] = dict(dev_mix=np.concatenate(dvv), ho_hull=np.concatenate(hvv), detail=detail)
        mrows = {}
        for m, v in mix.items():
            mrows[m] = dict(dev_mix_acc=float(np.mean([v['dev_mix'][groups == t].mean() for t in TASKS])),
                            ho_hull_acc=float(np.mean([v['ho_hull'][groups == t].mean() for t in TASKS])), detail=v['detail'])
            if m != 'CTP':
                mrows[m]['d_ctp_dev_mix'] = [float(x) for x in boot_diff(mix['CTP']['dev_mix'], v['dev_mix'], groups)]
                mrows[m]['d_ctp_ho_hull'] = [float(x) for x in boot_diff(mix['CTP']['ho_hull'], v['ho_hull'], groups)]
        OUT[cm][B] = dict(rows=rows, strongest=strongest, mix=mrows)
        best_new = max([m for m in NEW if m in vec], key=lambda m: rows[m]['ho_acc'])
        print(f"[{cm}] B={B}: CTP {rows['CTP']['ho_acc']*100:.2f} | Best-base+ {rows['Best-base+']['ho_acc']*100:.2f} "
              f"d={[round(x*100,2) for x in rows['Best-base+']['d_ctp']]} | Strongest+ {strongest} {rows['Strongest+']['ho_acc']*100:.2f} | "
              f"best new {best_new} {rows[best_new]['ho_acc']*100:.2f} d={[round(x*100,2) for x in rows[best_new]['d_ctp']]} | "
              f"hindsight {rows['Hindsight']['ho_acc']*100:.2f} d={[round(x*100,2) for x in rows['Hindsight']['d_ctp']]} | "
              f"mix CTP {mrows['CTP']['dev_mix_acc']*100:.2f} vs ALLBASE {mrows['ALLBASE']['dev_mix_acc']*100:.2f}; "
              f"ho-hull CTP {mrows['CTP']['ho_hull_acc']*100:.2f} vs ALLBASE {mrows['ALLBASE']['ho_hull_acc']*100:.2f}", flush=True)
        for m in NEW:
            if m in rows and 'ho_acc' in rows[m]:
                print(f"      {m:6s} ho {rows[m]['ho_acc']*100:.2f} dev {rows[m]['dev_acc']*100:.2f} cost {rows[m]['ho_cost']:.2f} "
                      f"d={[round(x*100,2) for x in rows[m]['d_ctp']]} " + ' '.join(f"{ds}:{rows[m]['per_task'][ds]['knob']}" for ds in TASKS))
            elif m in rows: print(f"      {m:6s} infeasible on some task: {rows[m]}")
json.dump(OUT, open(os.path.join(ROOT, 'results', 'v3', 'r2', 'analysis.json'), 'w'), indent=1, default=str)
print('wrote results/v3/r2/analysis.json')
