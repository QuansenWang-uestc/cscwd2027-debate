import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from budget import *
files = sys.argv[1:]
D = {}
for f in files: D.update(pickle.load(open(f, 'rb')))
for B in (1, 2, 3, 4, 6):
    sel = {ds: select(D[ds]['R'], D[ds]['cot1'], B) for ds in D}
    if not all("CTP" in sel[ds] for ds in D): print(f"B={B}: CTP infeasible"); continue
    names = [n for n in BASELINES + ['CTP'] if all(n in sel[ds] for ds in D)]
    pooled = {n: np.mean([sel[ds][n][1] for ds in D]) for n in names}
    sb = max([n for n in names if n != 'CTP'], key=lambda n: pooled[n])
    a = np.concatenate([D[ds]['R'][('CTP', sel[ds]['CTP'][0])][0] for ds in D])
    b = np.concatenate([D[ds]['R'][(sb, sel[ds][sb][0])][0] for ds in D])
    g = np.concatenate([[ds] * D[ds]['n'] for ds in D])
    pt, lo, hi = boot_diff(a, b, g, nb=2000)
    print(f'B={B}: CTP {pooled["CTP"]*100:.1f} | strongest {sb} {pooled[sb]*100:.1f} | diff {pt*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] | ' +
          ' '.join(f'{ds}:CTP{sel[ds]["CTP"][1]*100:.1f}/{sel[ds][sb][1]*100:.1f}' for ds in D))
    print('    ', ' '.join(f'{n}={pooled[n]*100:.1f}' for n in names))
