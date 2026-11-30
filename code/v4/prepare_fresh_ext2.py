"""v4 fresh held-out split SECOND EXTENSION (v4y, 2026-11-29 23:00): the next 800 questions per benchmark of the SAME
seeded shuffle as code/v4/prepare_fresh.py (positions 1200..1999), drawn before any v4/v4x label was read and before the
v4 pre-specification was written, to increase power (2,000 fresh questions per benchmark in total).
Docstring of prepare_fresh_ext.py (v4x) follows: the next 400 questions per benchmark (positions 800..1199).
Original docstring of prepare_fresh.py follows.
v4 fresh held-out split (round 3, revision 2, 2026-11-29). Run ONCE.
Every earlier question file is excluded by id AND exact question text: old dev/test/fresh, old train-dev, and the v3
held-out set (which became development data after the round-2 post hoc analysis).
  gsm8k : never-used rows of GSM8K train
  mmlu  : never-used rows of MMLU test
  arc   : ARC-Easy test (never used in any earlier round; ARC-Challenge has only 317 unused rows left). Same science
          multiple-choice style and prompt as ARC-Challenge; every method keeps its ARC-Challenge development tuning.
Seed 20261129 (+ benchmark offset), 800 questions per benchmark. Questions WITHOUT answers go to
data/v4_heldout/<b>_v4.jsonl; labels are sealed in data/v4_sealed/labels.jsonl (read-only, not read before the
v4 pre-specification hash is recorded). Manifest: data/v4_heldout/manifest.json."""
import glob, hashlib, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code', 'v3'))
import prepare_heldout as P                     # frozen v3 readers (GSM8K, MMLU)
from datasets import Dataset
DATA = os.path.join(ROOT, 'data'); OUT = os.path.join(DATA, 'v4_heldout'); SEAL = os.path.join(DATA, 'v4y_sealed')
SEED = 20261129; N0 = 1200; N = 800; OFFSET = {'gsm8k': 0, 'arc': 1, 'mmlu': 2}

def arce_test():
    fs = glob.glob(os.path.join(DATA, 'hf_cache', 'allenai___ai2_arc', 'ARC-Easy', '0.0.0', '*', 'ai2_arc-test.arrow'))
    assert len(fs) == 1, fs; out = []
    for ex in Dataset.from_file(fs[0]):
        labels = ex['choices']['label']; texts = ex['choices']['text']; letters = 'ABCDE'[:len(labels)]
        if ex['answerKey'] not in labels: continue
        opts = '\n'.join(f'{letters[j]}. {t}' for j, t in enumerate(texts))
        out.append({'id': f"arce-test-{ex['id']}", 'question': ex['question'] + '\n' + opts,
                    'answer': letters[labels.index(ex['answerKey'])], 'type': 'mc', 'n_opts': len(labels)})
    return out

def main():
    assert not os.path.exists(SEAL), 'v4y extension already drawn'
    os.makedirs(OUT, exist_ok=True); os.makedirs(SEAL)
    base = P.build(); rows = {'gsm8k': base['gsm8k'], 'arc': arce_test(), 'mmlu': base['mmlu']}
    used = []
    for f in (glob.glob(os.path.join(DATA, '*.jsonl')) + glob.glob(os.path.join(DATA, 'old_dev_from_train', '*.jsonl'))
              + glob.glob(os.path.join(DATA, 'heldout', '*.jsonl'))):
        used += [json.loads(l) for l in open(f)]
    used_ids = {r['id'] for r in used}; used_q = {r['question'].strip() for r in used}
    man = dict(seed=SEED, positions=[N0, N0 + N], n_per_benchmark=N, n_used_rows=len(used), benchmarks={}); labels = []
    for b, rs in rows.items():
        pool = [r for r in rs if r['id'] not in used_ids and r['question'].strip() not in used_q]
        seen = set(); pool2 = []
        for r in pool:
            if r['question'].strip() in seen: continue
            seen.add(r['question'].strip()); pool2.append(r)
        random.Random(SEED + OFFSET[b]).shuffle(pool2)
        first = pool2[:N0]; sel = pool2[N0:N0 + N]; assert len(sel) == N
        v4ids = [json.loads(l)['id'] for sp in ('v4', 'v4x') for l in open(os.path.join(OUT, f'{b}_{sp}.jsonl'))]
        assert [r['id'] for r in first] == v4ids, 'shuffle does not reproduce the v4 + v4x draws'
        with open(os.path.join(OUT, f'{b}_v4y.jsonl'), 'w') as f:
            for r in sel:
                q = {k: v for k, v in r.items() if k != 'answer'}; q['answer'] = None
                f.write(json.dumps(q) + '\n'); labels.append({'id': r['id'], 'answer': r['answer']})
        ids = '\n'.join(r['id'] for r in sel)
        man['benchmarks'][b] = dict(source=('ARC-Easy test' if b == 'arc' else 'GSM8K train' if b == 'gsm8k' else 'MMLU test'),
                                    source_rows=len(rs), excluded_used=len(rs) - len(pool), excluded_dupes=len(pool) - len(pool2),
                                    pool=len(pool2), n=len(sel), seed=SEED + OFFSET[b],
                                    ids_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                                    file_sha256=hashlib.sha256(open(os.path.join(OUT, f'{b}_v4y.jsonl'), 'rb').read()).hexdigest())
        print(b, {k: v for k, v in man['benchmarks'][b].items() if 'sha' not in k}, flush=True)
    lp = os.path.join(SEAL, 'labels.jsonl')
    with open(lp, 'w') as f:
        for r in labels: f.write(json.dumps(r) + '\n')
    man['sealed_labels_sha256'] = hashlib.sha256(open(lp, 'rb').read()).hexdigest()
    man['created'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    json.dump(man, open(os.path.join(OUT, 'manifest_v4y.json'), 'w'), indent=1)
    os.chmod(lp, 0o444); os.chmod(SEAL, 0o555)

if __name__ == '__main__':
    main()
