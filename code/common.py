"""Shared helpers: dataset loading, prompts (Du et al. 2023 style), answer parsing."""
import json, os, re, hashlib, gzip
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
GEN = os.path.join(ROOT, 'results', 'gen')

MODELS = {
    'qwen25-3b': 'Qwen/Qwen2.5-3B-Instruct',
    'gemma2-2b': os.path.join(ROOT, 'code', 'models', 'gemma-2-2b-it'),
    'granite33-2b': 'ibm-granite/granite-3.3-2b-instruct',
    'qwen3-1.7b': 'Qwen/Qwen3-1.7B',
    'smollm3-3b': 'HuggingFaceTB/SmolLM3-3B',
    'qwen25-0.5b': 'Qwen/Qwen2.5-0.5B-Instruct',
    'phi35-mini': 'microsoft/Phi-3.5-mini-instruct',   # tried as a team-B candidate; not used (SmolLM3-3B was used instead)
}

def load_split(dataset, split):
    with open(os.path.join(DATA, f'{dataset}_{split}.jsonl')) as f:
        return [json.loads(l) for l in f]

def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]

def gen_path(cfg):
    return os.path.join(GEN, f"{cfg['model']}__{cfg['dataset']}__{cfg['split']}__{config_hash(cfg)}.jsonl.gz")

# ---------- prompts (adapted from the public code of Du et al., 2023) ----------
def first_prompt(ex):
    if ex['type'] == 'num':
        return ("Can you solve the following math problem? " + ex['question'] +
                " Explain your reasoning. Your final answer should be a single numerical number, "
                "in the form \\boxed{answer}, at the end of your response.")
    return ("Can you answer the following question as accurately as possible? " + ex['question'] +
            "\nExplain your answer, putting the answer in the form (X) at the end of your response.")

def debate_prompt(ex, others):
    body = "These are the solutions to the problem from other agents: "
    for o in others:
        body += "\n\n One agent solution: ```" + o + "```"
    if ex['type'] == 'num':
        body += ("\n\n Using the solutions from other agents as additional information, can you provide your "
                 "answer to the math problem? \n The original math problem is " + ex['question'] +
                 " Your final answer should be a single numerical number, in the form \\boxed{answer}, "
                 "at the end of your response.")
    else:
        body += ("\n\n Using the reasoning from other agents as additional advice, can you give an updated "
                 "answer? Examine your solution and that other agents step by step. Put your answer in the "
                 "form (X) at the end of your response.")
    return body

# ---------- answer parsing ----------
_num = re.compile(r'-?\d[\d,]*\.?\d*')

def _to_num(s):
    s = s.replace(',', '').replace('$', '').replace('\\%', '').replace('%', '').strip()
    m = _num.findall(s)
    if not m:
        return None
    try:
        v = float(m[-1].replace(',', ''))
    except ValueError:
        return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else ('%.6g' % v)

def parse_answer(text, typ, n_opts=4):
    if text is None:
        return None
    if typ == 'num':
        boxed = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', text)
        for b in reversed(boxed):
            v = _to_num(b)
            if v is not None:
                return v
        m = re.findall(r'answer is[:\s]*\$?\\?\(?\s*(-?[\d,]*\.?\d+)', text, flags=re.I)
        if m:
            return _to_num(m[-1])
        return _to_num(text[-200:])
    letters = 'ABCDE'[:n_opts]
    pats = [r'\(([%s])\)' % letters, r'[Aa]nswer(?: is|:)?\s*\(?\**([%s])\b' % letters,
            r'\\boxed\{\(?([%s])\)?\}' % letters, r'\*\*\(?([%s])[\).]' % letters]
    best = None
    for p in pats:
        for m in re.finditer(p, text):
            if best is None or m.start() > best[0]:
                best = (m.start(), m.group(1))
    return best[1] if best else None

def is_correct(pred, gold, typ):
    if pred is None:
        return False
    if typ == 'num':
        try:
            return abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            return False
    return pred == gold

def read_gen(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(l) for l in f]
