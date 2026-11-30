"""Write experiments/preregistration_v3.md from the draft, fill dev sizes and the sha256 of every frozen file,
record its hash and timestamp in logs/v3/prereg_hash.txt and make it read-only. Run ONCE, before unsealing."""
import os, sys, hashlib, json, time, stat
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
draft = open(sys.argv[1]).read()
out = os.path.join(ROOT, 'experiments', 'preregistration_v3.md')
assert not os.path.exists(out), 'already written'
FZ = json.load(open(os.path.join(ROOT, 'results', 'v3', 'frozen_v3.json')))
files = ['code/v3/joint.py', 'code/v3/ctp.py', 'code/v3/pipeline.py', 'code/v3/budget.py', 'code/v3/run_confirm.py',
         'code/v3/freeze_dev.py', 'code/v3/gen_team.py', 'code/v3/gen_fast.py', 'code/v3/prepare_heldout.py',
         'results/v3/frozen_v3.json', 'results/v3/joint_dev.pkl', 'data/heldout/manifest.json',
         'data/heldout/gsm8k_heldout.jsonl', 'data/heldout/arc_heldout.jsonl', 'data/heldout/mmlu_heldout.jsonl']
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), 'rb').read()).hexdigest()
hl = '\n'.join(f'- `{sha(p)}`  `{p}`' for p in files)
man = json.load(open(os.path.join(ROOT, 'data', 'heldout', 'manifest.json')))
hl += f"\n- sealed labels sha256 (from the manifest, file not opened): `{man['sealed_labels_sha256']}`"
txt = (draft.replace('__WRITTEN__', time.strftime('%Y-%m-%d %H:%M:%S'))
            .replace('__N_G__', str(FZ['tasks']['gsm8k']['n'])).replace('__N_A__', str(FZ['tasks']['arc']['n']))
            .replace('__N_M__', str(FZ['tasks']['mmlu']['n'])).replace('__HASHES__', hl)
            .replace('__LASTIT__', sys.argv[2]))
assert '__' not in txt.replace('__init__', ''), 'unfilled placeholder'
open(out, 'w').write(txt)
h = sha('experiments/preregistration_v3.md')
os.makedirs(os.path.join(ROOT, 'logs', 'v3'), exist_ok=True)
with open(os.path.join(ROOT, 'logs', 'v3', 'prereg_hash.txt'), 'a') as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} sha256 {h} experiments/preregistration_v3.md (sections 1-10, before unsealing)\n")
os.chmod(out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
print(h)
