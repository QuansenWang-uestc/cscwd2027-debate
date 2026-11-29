"""v2: review calls on cached transcripts ("generate once, evaluate many").
For every question whose first k independent answers (k in KS) contain >= 2 distinct valid answers, one
representative solution per distinct answer (its first occurrence, at most MAXC answers, by support) is shown to
a reviewer agent of the same model. Recorded signals (all read from next-token log-probabilities, no sampling):
  j1_fwd / j1_rev : reviewer selection without reasoning, candidates in order of first appearance / reversed;
                    P(label) over the candidate labels after the forced prefix "The correct solution is Solution ".
  ver             : per-candidate peer check, P(Yes) / (P(Yes) + P(No)) for "Is the final answer correct?".
  j2              : reviewer selection with short reasoning (greedy, <= 640 tokens), parsed final choice.
Usage: gen_review.py MODEL TRANSCRIPT.jsonl.gz [TRANSCRIPT ...]  (all files must belong to MODEL)
Output: results/v2/review/<basename of transcript>__review-<hash>.jsonl.gz and .meta.json"""
import argparse, gzip, json, math, os, re, sys, time, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import MODELS, read_gen, load_split, DATA

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('paths', nargs='+')
ap.add_argument('--budget_s', type=float, default=3300)
ap.add_argument('--no_j2', action='store_true')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--outd', default='')
args = ap.parse_args()
T0 = time.time()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUTD = args.outd or os.path.join(ROOT, 'results', 'v2', 'review'); os.makedirs(OUTD, exist_ok=True)
CFG = dict(review_version='r1', ks=[3, 6], maxc=4, j2_max_tokens=640, gpu_mem=0.29, max_model_len=8192,
           prefix_j1='The correct solution is Solution ', j2=not args.no_j2)
H = hashlib.sha1(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:8]

import torch
from vllm import LLM, SamplingParams
llm = LLM(model=MODELS[args.model], gpu_memory_utilization=CFG['gpu_mem'], max_model_len=CFG['max_model_len'],
          dtype='bfloat16', seed=20261123, enable_prefix_caching=True)
tok = llm.get_tokenizer()
t_load = time.time() - T0


def render(msgs, prefix=''):
    kw = {}
    if args.model.startswith('qwen3'):
        kw['enable_thinking'] = False
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    if tok.bos_token and p.startswith(tok.bos_token):
        p = p[len(tok.bos_token):]
    return p + prefix


def ntok(p):
    return len(tok(p, add_special_tokens=False).input_ids)


def j_prompt(q, sols, cot):
    body = f"The following question was answered by {len(sols)} agents who reached different final answers.\n\nQuestion: {q}\n\n"
    for l, s in enumerate(sols, 1):
        body += f"Solution {l}:\n{s.strip()}\n\n"
    if cot:
        body += ("Which solution reaches the correct final answer? Check the reasoning of each solution step by step, "
                 "then end your reply with 'Final choice: Solution N'.")
    else:
        body += ("Which solution reaches the correct final answer? Check the reasoning of each solution carefully. "
                 "Reply with the solution number only.")
    return body


def v_prompt(q, sol):
    return (f"Question: {q}\n\nProposed solution:\n{sol.strip()}\n\n"
            "Is the final answer of the proposed solution correct? Reply with Yes or No only.")


def top_probs(o):
    """dict token_string -> prob for the first generated position."""
    lp = o.outputs[0].logprobs[0]
    return {v.decoded_token: math.exp(v.logprob) for v in lp.values()}


def label_dist(d, m):
    p = [0.0] * m
    for t, pr in d.items():
        s = t.strip()
        if re.fullmatch(r'[0-9]', s) and 1 <= int(s) <= m:
            p[int(s) - 1] += pr
    z = sum(p)
    return [x / z for x in p] if z > 0 else [1.0 / m] * m, z


def yes_prob(d):
    y = sum(pr for t, pr in d.items() if t.strip().lower() in ('yes', 'yes.', 'yes,'))
    n = sum(pr for t, pr in d.items() if t.strip().lower() in ('no', 'no.', 'no,'))
    return (y / (y + n) if y + n > 0 else 0.5), y + n


SP1 = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=20)
SP2 = SamplingParams(n=1, temperature=0.0, max_tokens=CFG['j2_max_tokens'])

for path in args.paths:
    if time.time() - T0 > args.budget_s:
        print('budget reached, not starting', path, flush=True); break
    base = os.path.basename(path).replace('.jsonl.gz', '')
    out_path = os.path.join(OUTD, f'{base}__review-{H}.jsonl.gz')
    if os.path.exists(out_path):
        print('exists', out_path, flush=True); continue
    t_start = time.time()
    dataset = base.split('__')[1]
    recs = read_gen(path)
    if args.limit:
        recs = recs[:args.limit]
    # question text by id (transcripts store ids only)
    qtext = {}
    for f in os.listdir(DATA):
        if f.startswith(dataset + '_') and f.endswith('.jsonl'):
            for l in open(os.path.join(DATA, f)):
                ex = json.loads(l); qtext[ex['id']] = ex['question']
    jobs = []          # (rec_index, k, kind, extra, prompt)
    ctxs = []
    for ri, r in enumerate(recs):
        q = qtext[r['id']]
        for k in CFG['ks']:
            preds = [s['pred'] for s in r['sc'][:k]]
            first, cnt = {}, {}
            for j, p in enumerate(preds):
                if p is None:
                    continue
                first.setdefault(p, j); cnt[p] = cnt.get(p, 0) + 1
            if len(first) < 2:
                continue
            cands = sorted(first, key=lambda a: (-cnt[a], first[a]))[:CFG['maxc']]
            cands = sorted(cands, key=lambda a: first[a])          # presentation order: first appearance
            sols = [r['sc'][first[a]]['text'] for a in cands]
            ci = len(ctxs)
            ctxs.append(dict(ri=ri, k=k, cands=cands, rep=[first[a] for a in cands], counts=[cnt[a] for a in cands]))
            jobs.append((ci, 'j1_fwd', render([{'role': 'user', 'content': j_prompt(q, sols, False)}], CFG['prefix_j1'])))
            jobs.append((ci, 'j1_rev', render([{'role': 'user', 'content': j_prompt(q, sols[::-1], False)}], CFG['prefix_j1'])))
            for l, s in enumerate(sols):
                jobs.append((ci, f'ver{l}', render([{'role': 'user', 'content': v_prompt(q, s)}])))
            if CFG['j2']:
                jobs.append((ci, 'j2', render([{'role': 'user', 'content': j_prompt(q, sols, True)}])))
    one = [j for j in jobs if j[1] != 'j2']; two = [j for j in jobs if j[1] == 'j2']
    t1 = time.time()
    outs1 = llm.generate([j[2] for j in one], SP1) if one else []
    t_one = time.time() - t1
    t2 = time.time()
    outs2 = llm.generate([j[2] for j in two], SP2) if two else []
    t_two = time.time() - t2
    for c in ctxs:
        c.update(ver=[None] * len(c['cands']), ver_mass=[None] * len(c['cands']))
    for (ci, kind, p), o in zip(one, outs1):
        c = ctxs[ci]; d = top_probs(o); m = len(c['cands'])
        if kind == 'j1_fwd':
            c['j1_fwd'], c['j1_fwd_mass'] = label_dist(d, m); c['j1_ntok'] = ntok(p)
        elif kind == 'j1_rev':
            pr, mass = label_dist(d, m); c['j1_rev'] = pr[::-1]; c['j1_rev_mass'] = mass   # mapped back to fwd order
        else:
            l = int(kind[3:]); c['ver'][l], c['ver_mass'][l] = yes_prob(d)
            c.setdefault('ver_ntok', [0] * m); c['ver_ntok'][l] = ntok(p)
    for (ci, kind, p), o in zip(two, outs2):
        c = ctxs[ci]; txt = o.outputs[0].text
        mm = re.findall(r'[Ff]inal choice\W*(?:Solution)?\s*([0-9])', txt)
        ch = int(mm[-1]) - 1 if mm and 1 <= int(mm[-1]) <= len(c['cands']) else None
        c['j2'] = ch; c['j2_text'] = txt; c['j2_ngen'] = len(o.outputs[0].token_ids); c['j2_ntok'] = ntok(p)
    by = {}
    for c in ctxs:
        by.setdefault(c['ri'], {})[str(c['k'])] = {k: v for k, v in c.items() if k not in ('ri', 'k')}
    tmp = out_path + '.tmp'
    with gzip.open(tmp, 'wt') as f:
        for ri, r in enumerate(recs):
            f.write(json.dumps(dict(id=r['id'], ctx=by.get(ri, {}))) + '\n')
    os.replace(tmp, out_path)
    meta = dict(config=CFG, hash=H, model=args.model, transcript=path, n=len(recs), n_ctx=len(ctxs),
                n_calls_1tok=len(one), n_calls_j2=len(two), t_load=t_load, t_one=t_one, t_two=t_two,
                total_s=time.time() - t_start, vllm=__import__('vllm').__version__,
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(meta, open(out_path.replace('.jsonl.gz', '.meta.json'), 'w'), indent=1)
    print('saved', out_path, json.dumps({k: meta[k] for k in ['n', 'n_ctx', 'n_calls_1tok', 'n_calls_j2', 't_one', 't_two', 'total_s']}), flush=True)
print('ALL DONE', time.time() - T0, flush=True)
