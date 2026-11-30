"""Descriptive analyses after the confirmatory run (pre-specified in section 8 of experiments/preregistration_v3.md):
stopping profile and reliability at stopping of CTP, cost composition, GPU time per call. Writes <confirm>/extra.json
(keys for write_numbers_v3.py) and <confirm>/curves.json (held-out accuracy-cost curves for Fig. 2)."""
import os, sys, json, pickle, glob, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
ap = argparse.ArgumentParser(); ap.add_argument('--confirm', default=os.path.join(ROOT, 'results', 'v3', 'confirm'))
args = ap.parse_args()
S = json.load(open(os.path.join(args.confirm, 'summary.json')))
PQ = pickle.load(open(os.path.join(args.confirm, 'per_question.pkl'), 'rb'))
FZ = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
T = ['gsm8k', 'arc', 'mmlu']; E = {}
pct = lambda x: f'{100 * x:.1f}'
for B in ('2', '4'):
    kn = FZ['budgets'][B]['knobs']
    acc = []; t0 = []; capped = []; tau = []
    for t in T:
        mode = kn[t]['CTP'][0]
        a, c, calls = PQ[t][('CTP', tuple(kn[t]['CTP']))]
        s = calls - (3 if mode == 'fast' else 0)
        acc.append(a); t0.append(s == 0); capped.append(s >= kn[t]['CTP'][2]); tau.append(np.full(len(a), kn[t]['CTP'][1])); cap = kn[t]['CTP'][2]
        E[f'hoB{B}_ctp_tau_{t}'] = (f"{kn[t]['CTP'][1]:.2f}", f'B={B}: frozen tau on {t}')
        E[f'hoB{B}_ctp_cap_{t}'] = (str(kn[t]['CTP'][2]), f'B={B}: frozen cap on slow votes on {t}')
        E[f'hoB{B}_ctp_mode_{t}'] = ('with' if mode == 'fast' else 'without', f'B={B}: CTP uses fast votes on {t}')
        E[f'hoB{B}_ctp_fastonly_{t}'] = (pct(np.mean(s == 0)), f'B={B}: share of {t} questions answered from fast votes alone')
        E[f'hoB{B}_ctp_fastonly_acc_{t}'] = (pct(a[s == 0].mean()) if (s == 0).any() else '--', f'B={B}: accuracy of those answers on {t}')
        E[f'hoB{B}_ctp_slow_{t}'] = (f'{np.mean(s):.1f}', f'B={B}: mean slow votes per {t} question')
    acc = np.concatenate(acc); t0 = np.concatenate(t0); capped = np.concatenate(capped); tau = np.concatenate(tau)
    E[f'hoB{B}_ctp_fastonly'] = (pct(t0.mean()), f'B={B}: share of all held-out questions answered from fast votes alone')
    E[f'hoB{B}_ctp_fastonly_acc'] = (pct(acc[t0].mean()), f'B={B}: accuracy of fast-only answers')
    st = ~capped
    E[f'hoB{B}_ctp_stopped_acc'] = (pct(acc[st].mean()), f'B={B}: accuracy of answers returned before the cap')
    E[f'hoB{B}_ctp_stopped_tau'] = (pct(tau[st].mean()), f'B={B}: mean tau of those questions (Proposition 2 bound)')
    E[f'hoB{B}_ctp_capped'] = (pct(capped.mean()), f'B={B}: share of questions that reached the frozen cap on slow votes')
    E[f'hoB{B}_ctp_capped_acc'] = (pct(acc[capped].mean()), f'B={B}: accuracy of answers returned at the cap')
# GPU time per call from the generation metadata (batched throughput on a shared GPU; not a latency benchmark)
gs, gn = 0.0, 0; fs, fn = 0.0, 0
for f in glob.glob(os.path.join(ROOT, 'results', 'v3', 'gen', '*.meta.json')):
    m = json.load(open(f)); gs += m['timing']['round0_s']; gn += m['n'] * 12
for f in glob.glob(os.path.join(ROOT, 'results', 'v3', 'fast_heldout', '*direct*.meta.json')):
    m = json.load(open(f)); fs += m['total_s']; fn += m['n']
E['ho_ms_slow'] = (f'{1000 * gs / gn:.1f}', 'GPU ms per slow vote (batched, held-out generation)')
E['ho_ms_fast'] = (f'{1000 * fs / fn:.1f}', 'GPU ms per fast vote (batched, held-out)')
E['ho_ms_ratio'] = (f'{(gs / gn) / (fs / fn):.0f}', 'slow / fast GPU time per call')
json.dump(E, open(os.path.join(args.confirm, 'extra.json'), 'w'), indent=1)
# curves
cur = {}
for t in T:
    R = PQ[t]; cot1 = FZ['tasks'][t]['cot1']; d = {}
    for (n, k), v in [(k, v) for k, v in R.items() if not isinstance(k, str)]:
        d.setdefault(n, []).append((float(v[1].mean() / cot1), float(v[0].mean()), k))
    mode4 = FZ['budgets']['4']['knobs'][t]['CTP'][0]          # mode frozen on development data at B=4
    cv = R['_curve_' + mode4]                                   # pipeline.ctp_target_outcomes stores '_curve_fast' / '_curve_slow'
    d['CTP-curve'] = [(float(v[1].mean() / cot1), float(v[0].mean()), tc) for tc, v in cv.items()]
    cur[t] = d
json.dump(cur, open(os.path.join(args.confirm, 'curves.json'), 'w'), indent=1, default=str)
print(json.dumps({k: v[0] for k, v in E.items()}, indent=0))
