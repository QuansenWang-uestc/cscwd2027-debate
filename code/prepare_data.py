"""Download public benchmarks and write fixed dev/test splits to data/*.jsonl.
Revision (2026-11-19 15:55, before any test generation): dev and test are disjoint random samples of the SAME
official evaluation split (GSM8K test, ARC-Challenge test, MMLU test), so that calibration data are exchangeable
with test data. The earlier dev files (drawn from train splits) are kept in data/old_dev_from_train/."""
import json, os, random
from datasets import load_dataset
OUT = os.path.join(os.path.dirname(__file__), '..', 'data')
SEED = 20261119
N_DEV, N_TEST = 300, 500

def dump(name, split, rows):
    with open(os.path.join(OUT, f'{name}_{split}.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(name, split, len(rows))

def split_pool(rows, name):
    rows = list(rows); random.Random(SEED).shuffle(rows)
    test, dev = rows[:N_TEST], rows[N_TEST:N_TEST + N_DEV]
    assert not ({r['id'] for r in test} & {r['id'] for r in dev})
    dump(name, 'test', test); dump(name, 'dev', dev)

g = load_dataset('openai/gsm8k', 'main')
gs = []
for i, ex in enumerate(g['test']):
    ans = ex['answer'].split('####')[-1].strip().replace(',', '')
    gs.append({'id': f'gsm8k-test-{i}', 'question': ex['question'], 'answer': ans, 'type': 'num'})
split_pool(gs, 'gsm8k')

a = load_dataset('allenai/ai2_arc', 'ARC-Challenge')
ar = []
for ex in a['test']:
    labels = ex['choices']['label']; texts = ex['choices']['text']
    letters = 'ABCDE'[:len(labels)]
    if ex['answerKey'] not in labels:
        continue
    opts = '\n'.join(f'{letters[j]}. {t}' for j, t in enumerate(texts))
    ar.append({'id': f"arc-test-{ex['id']}", 'question': ex['question'] + '\n' + opts,
               'answer': letters[labels.index(ex['answerKey'])], 'type': 'mc', 'n_opts': len(labels)})
split_pool(ar, 'arc')

m = load_dataset('cais/mmlu', 'all')
mm = []
for i, ex in enumerate(m['test']):
    opts = '\n'.join(f'{"ABCD"[j]}. {t}' for j, t in enumerate(ex['choices']))
    mm.append({'id': f'mmlu-test-{i}', 'subject': ex['subject'], 'question': ex['question'] + '\n' + opts,
               'answer': 'ABCD'[ex['answer']], 'type': 'mc', 'n_opts': 4})
split_pool(mm, 'mmlu')
