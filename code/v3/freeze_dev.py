"""Run the frozen pipeline on all development data and write results/v3/frozen_v3.json (+ dev outcomes pickle)."""
import os, sys, json, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pipeline import *
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
J = pickle.load(open(os.path.join(ROOT, 'results', 'v3', 'joint_dev.pkl'), 'rb'))
fast_dirs = [os.environ.get('FASTDIR', os.path.join(ROOT, 'results', 'v3', 'fast'))]
tasks = sys.argv[1:] or ['gsm8k', 'arc', 'mmlu']
dev = {}
for ds in tasks:
    t0 = time.time(); task, dev[ds] = dev_all(J[ds], fast_dirs); print(ds, 'done', round(time.time() - t0), 's', flush=True)
fz = freeze(dev)
tag = os.environ.get('TAG', 'frozen_v3')
pickle.dump(dev, open(os.path.join(ROOT, 'results', 'v3', f'{tag}_dev.pkl'), 'wb'))
meta = {ds: dict(order=dev[ds]['order'], fast_member=dev[ds]['fast_member'], cot1=dev[ds]['cot1'], n=dev[ds]['n']) for ds in dev}
json.dump(dict(created=time.strftime('%Y-%m-%d %H:%M:%S %Z'), tasks=meta, budgets={str(B): v for B, v in fz.items()},
               fits={f'{a}/{b}': c for (a, b), c in FITS.items()}, variants=VARIANTS, taus=TAUS, tmax=TMAX, act=ACT, primary=list(PRIMARY)),
          open(os.path.join(ROOT, 'results', 'v3', f'{tag}.json'), 'w'), indent=1, default=str)
for B, v in fz.items():
    print(f"B={B} best-per-task={v['best_per_task']} dev={v['best_per_task_dev']*100:.1f} strongest={v['strongest']} " + ' '.join(f"{n}={a*100:.1f}" for n, a in sorted(v['pooled_dev'].items(), key=lambda x: -x[1])))
