"""v3 held-out split (REDESIGN round 3, 2026-11-28). Run ONCE.
The GSM8K and ARC-Challenge test splits are exhausted by earlier rounds, so the held-out questions come from
never-used rows of the same benchmarks: GSM8K train, ARC-Challenge train+validation, MMLU test.
Disjoint from every earlier data file (old dev, old test, old train-dev, 2026-11-23 fresh) by id AND exact question text.
Seed 20261128 (+ benchmark offset). 800 questions per benchmark.
Writes questions WITHOUT answers to data/heldout/<b>_heldout.jsonl and seals the labels in
data/heldout_sealed/labels.jsonl (read-only; not read before the pre-specification hash is recorded).
Writes data/heldout/manifest.json (sha256 of id lists, question files and the sealed label file)."""
import glob, hashlib, json, os, random, time, stat
from datasets import Dataset
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, 'data'); HF = os.path.join(DATA, 'hf_cache')
SEED = 20261128; N = 800; OFFSET = {'gsm8k': 0, 'arc': 1, 'mmlu': 2}
OUT = os.path.join(DATA, 'heldout'); SEAL = os.path.join(DATA, 'heldout_sealed')

def arrow(pattern):
    fs = glob.glob(os.path.join(HF, pattern)); assert len(fs) == 1, fs
    return Dataset.from_file(fs[0])

def arc_rows(split):
    out = []
    for ex in arrow(f'allenai___ai2_arc/ARC-Challenge/0.0.0/*/ai2_arc-{split}.arrow'):
        labels = ex['choices']['label']; texts = ex['choices']['text']; letters = 'ABCDE'[:len(labels)]
        if ex['answerKey'] not in labels: continue
        opts = '\n'.join(f'{letters[j]}. {t}' for j, t in enumerate(texts))
        out.append({'id': f"arc-{split}-{ex['id']}", 'question': ex['question'] + '\n' + opts,
                    'answer': letters[labels.index(ex['answerKey'])], 'type': 'mc', 'n_opts': len(labels)})
    return out

def build():
    rows = {}
    g = arrow('openai___gsm8k/main/0.0.0/*/gsm8k-train.arrow')
    rows['gsm8k'] = [{'id': f'gsm8k-train-{i}', 'question': ex['question'],
                      'answer': ex['answer'].split('####')[-1].strip().replace(',', ''), 'type': 'num'} for i, ex in enumerate(g)]
    rows['arc'] = arc_rows('train') + arc_rows('validation')
    m = arrow('cais___mmlu/all/0.0.0/*/mmlu-test.arrow')
    rows['mmlu'] = [{'id': f'mmlu-test-{i}', 'subject': ex['subject'],
                     'question': ex['question'] + '\n' + '\n'.join(f'{"ABCD"[j]}. {t}' for j, t in enumerate(ex['choices'])),
                     'answer': 'ABCD'[ex['answer']], 'type': 'mc', 'n_opts': 4} for i, ex in enumerate(m)]
    return rows

def main():
    assert not os.path.exists(SEAL), 'held-out split already drawn'
    os.makedirs(OUT, exist_ok=True); os.makedirs(SEAL)
    rows = build(); man = dict(seed=SEED, n_per_benchmark=N, benchmarks={})
    used = []
    for f in glob.glob(os.path.join(DATA, '*.jsonl')) + glob.glob(os.path.join(DATA, 'old_dev_from_train', '*.jsonl')):
        used += [json.loads(l) for l in open(f)]
    used_ids = {r['id'] for r in used}; used_q = {r['question'].strip() for r in used}
    labels = []
    for b, rs in rows.items():
        pool = [r for r in rs if r['id'] not in used_ids and r['question'].strip() not in used_q]
        seen = set(); pool2 = []
        for r in pool:                        # also drop duplicate texts inside the pool
            if r['question'].strip() in seen: continue
            seen.add(r['question'].strip()); pool2.append(r)
        random.Random(SEED + OFFSET[b]).shuffle(pool2)
        sel = pool2[:N]; assert len(sel) == N
        with open(os.path.join(OUT, f'{b}_heldout.jsonl'), 'w') as f:
            for r in sel:
                q = {k: v for k, v in r.items() if k != 'answer'}; q['answer'] = None
                f.write(json.dumps(q) + '\n'); labels.append({'id': r['id'], 'answer': r['answer']})
        ids = '\n'.join(r['id'] for r in sel)
        man['benchmarks'][b] = dict(source_rows=len(rs), excluded_used=len(rs) - len(pool), excluded_dupes=len(pool) - len(pool2),
                                    pool=len(pool2), n=len(sel), seed=SEED + OFFSET[b],
                                    ids_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                                    file_sha256=hashlib.sha256(open(os.path.join(OUT, f'{b}_heldout.jsonl'), 'rb').read()).hexdigest())
        print(b, {k: v for k, v in man['benchmarks'][b].items() if 'sha' not in k}, flush=True)
    lp = os.path.join(SEAL, 'labels.jsonl')
    with open(lp, 'w') as f:
        for r in labels: f.write(json.dumps(r) + '\n')
    man['sealed_labels_sha256'] = hashlib.sha256(open(lp, 'rb').read()).hexdigest()
    man['created'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    os.chmod(lp, 0o444); os.chmod(SEAL, 0o555)

if __name__ == '__main__':
    main()
