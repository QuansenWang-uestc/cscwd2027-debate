"""Pre-specified ablations of CTP4 (secondary analyses): the same budget rule on the frozen development outcomes
(results/v4/frozen_v4_dev.pkl), with the sequence restricted to a subset of variants. Writes results/v4/frozen_v4_abl.json."""
import os, sys, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'v3'))
from budget import select
FZ = json.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4.json')))
DEV = pickle.load(open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_dev.pkl'), 'rb'))
ABL = {  # name: (allowed variants for multiple choice, allowed variants for numeric answers)
    'v3design': (['V3F', 'V3S'], ['V3F', 'V3S']),                       # earlier design: fast votes as one block or none
    'noconf': (['F1', 'S', 'V3F', 'V3S'], ['V3F', 'V3S', 'SGL']),        # without slow-vote confidence features
    'nofast': (['S', 'Sc', 'V3S'], ['V3S', 'SGL', 'V3Sc', 'SGLc']),      # never asks for fast votes
    'nosingle': (['S', 'Sc', 'V3F', 'V3S'], ['V3F', 'V3S', 'SGL', 'V3Sc', 'SGLc']),   # no stopping after single fast votes
}
out = {}
for name, (mc, num) in ABL.items():
    out[name] = {}
    for B in FZ['budgets']:
        out[name][B] = {}
        for ds in ('gsm8k', 'arc', 'mmlu'):
            allow = num if ds == 'gsm8k' else mc
            R = {k: v for k, v in DEV[ds]['R'].items() if k[0] == 'CTP4' and k[1][0] in allow}
            s = select(R, FZ['tasks'][ds]['cot1'], int(B))
            out[name][B][ds] = list(s['CTP4'][0]) if 'CTP4' in s else None
json.dump(out, open(os.path.join(ROOT, 'results', 'v4', 'frozen_v4_abl.json'), 'w'), indent=1)
print(json.dumps(out)[:1500])
