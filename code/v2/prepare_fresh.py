"""v2 fresh held-out test split (REDESIGN 2026-11-23). Run ONCE, after experiments/preregistration_v2.md is written.
Draws new questions from the official test splits (GSM8K test, ARC-Challenge test, MMLU test), disjoint from every
question in any earlier data file (old dev, old test incl. the 200 never-generated test rows, old train-dev files),
by id AND by exact question text. Same record format and id scheme as code/prepare_data.py.
Seed 20261123 (+ benchmark offset); sizes: GSM8K 500, ARC-Challenge all remaining (<= 500), MMLU 500.
Writes data/<benchmark>_fresh.jsonl and data/fresh_manifest.json (sha256 of the id lists)."""
import glob, hashlib, json, os, random
from datasets import Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA = os.path.join(ROOT, 'data'); HF = os.path.join(DATA, 'hf_cache')
SEED = 20261123
SIZES = {'gsm8k': 500, 'arc': 500, 'mmlu': 500}
OFFSET = {'gsm8k': 0, 'arc': 1, 'mmlu': 2}


def arrow(pattern):
    fs = glob.glob(os.path.join(HF, pattern)); assert len(fs) == 1, fs
    return Dataset.from_file(fs[0])


def build():
    rows = {}
    g = arrow('openai___gsm8k/main/0.0.0/*/gsm8k-test.arrow')
    rows['gsm8k'] = [{'id': f'gsm8k-test-{i}', 'question': ex['question'],
                      'answer': ex['answer'].split('####')[-1].strip().replace(',', ''), 'type': 'num'}
                     for i, ex in enumerate(g)]
    a = arrow('allenai___ai2_arc/ARC-Challenge/0.0.0/*/ai2_arc-test.arrow'); ar = []
    for ex in a:
        labels = ex['choices']['label']; texts = ex['choices']['text']; letters = 'ABCDE'[:len(labels)]
        if ex['answerKey'] not in labels:
            continue
        opts = '\n'.join(f'{letters[j]}. {t}' for j, t in enumerate(texts))
        ar.append({'id': f"arc-test-{ex['id']}", 'question': ex['question'] + '\n' + opts,
                   'answer': letters[labels.index(ex['answerKey'])], 'type': 'mc', 'n_opts': len(labels)})
    rows['arc'] = ar
    m = arrow('cais___mmlu/all/0.0.0/*/mmlu-test.arrow')
    rows['mmlu'] = [{'id': f'mmlu-test-{i}', 'subject': ex['subject'],
                     'question': ex['question'] + '\n' + '\n'.join(f'{"ABCD"[j]}. {t}' for j, t in enumerate(ex['choices'])),
                     'answer': 'ABCD'[ex['answer']], 'type': 'mc', 'n_opts': 4} for i, ex in enumerate(m)]
    return rows


def main():
    rows = build()
    man = dict(seed=SEED, created=None, benchmarks={})
    for b, rs in rows.items():
        used = []
        for f in glob.glob(os.path.join(DATA, f'{b}_*.jsonl')) + glob.glob(os.path.join(DATA, 'old_dev_from_train', f'{b}_*.jsonl')):
            if f.endswith('_fresh.jsonl'):
                continue
            used += [json.loads(l) for l in open(f)]
        used_ids = {r['id'] for r in used}; used_q = {r['question'].strip() for r in used}
        by_id = {r['id']: r for r in rs}
        # consistency: earlier test-split rows must be reproduced exactly by this loader
        n_chk = 0
        for r in used:
            if r['id'] in by_id:
                assert by_id[r['id']]['question'] == r['question'] and by_id[r['id']]['answer'] == r['answer'], r['id']
                n_chk += 1
        pool = [r for r in rs if r['id'] not in used_ids and r['question'].strip() not in used_q]
        random.Random(SEED + OFFSET[b]).shuffle(pool)
        fresh = pool[:SIZES[b]]
        assert not ({r['id'] for r in fresh} & used_ids) and len({r['id'] for r in fresh}) == len(fresh)
        with open(os.path.join(DATA, f'{b}_fresh.jsonl'), 'w') as f:
            for r in fresh:
                f.write(json.dumps(r) + '\n')
        ids = '\n'.join(r['id'] for r in fresh)
        man['benchmarks'][b] = dict(official_rows=len(rs), used_before=len(used_ids), verified_old_rows=n_chk,
                                    excluded_text_dupes=len([r for r in rs if r['id'] not in used_ids]) - len(pool),
                                    pool=len(pool), n_fresh=len(fresh), seed=SEED + OFFSET[b],
                                    ids_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                                    file_sha256=hashlib.sha256(open(os.path.join(DATA, f'{b}_fresh.jsonl'), 'rb').read()).hexdigest())
        print(b, man['benchmarks'][b], flush=True)
    import time
    man['created'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    json.dump(man, open(os.path.join(DATA, 'fresh_manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
