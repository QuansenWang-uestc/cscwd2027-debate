"""v3 held-out transcripts: identical sampling to code/gen_multi.py (same prompts, temperature, top_p, max_tokens,
seed scheme, 12 i.i.d. samples per question) but WITHOUT debate rounds (rounds=1) and WITHOUT labels: questions are read
from data/heldout/<dataset>_<split>.jsonl, whose answer field is null (labels are sealed elsewhere).
Usage: gen_team.py MODEL DATASET:SPLIT:LIMIT [...] [--datadir DIR] [--outd DIR]"""
import argparse, gzip, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('jobs', nargs='+')
ap.add_argument('--kv', default='auto'); ap.add_argument('--budget_s', type=float, default=1500)
ap.add_argument('--datadir', default=os.path.join(ROOT, 'data', 'heldout'))
ap.add_argument('--outd', default=os.path.join(ROOT, 'results', 'v3', 'gen'))
args = ap.parse_args()
T_START = time.time()

def make_cfg(dataset, split, limit):
    return dict(model=args.model, dataset=dataset, split=split, limit=limit,
                n_agents=3, rounds=1, n_sc=12, temperature=0.7, top_p=0.95, max_tokens=512,
                max_model_len=8192, prompt_version='du2023-v1', seed_base=20261119,
                data_version='v3-teamb', kv_cache_dtype=args.kv, gpu_mem=0.29)

import torch
from vllm import LLM, SamplingParams
C0 = make_cfg('x', 'x', 0)
llm = LLM(model=MODELS[args.model], gpu_memory_utilization=C0['gpu_mem'], max_model_len=C0['max_model_len'],
          dtype='bfloat16', seed=C0['seed_base'], enable_prefix_caching=True, kv_cache_dtype=C0['kv_cache_dtype'])
tok = llm.get_tokenizer()
t_load = time.time() - T_START
LOADED_COUNTED = []   # model load time is attributed to the first job of this process only

def render(msgs):
    kw = {}
    if args.model.startswith('qwen3') or args.model.startswith('smollm3'):
        kw['enable_thinking'] = False
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    # vLLM adds the BOS token itself when tokenizing a text prompt; avoid a double BOS (Gemma templates include it).
    if tok.bos_token and p.startswith(tok.bos_token):
        p = p[len(tok.bos_token):]
    return p

def summarize(o):
    """o: CompletionOutput. Returns text and token statistics (mean token probability as in DOWN)."""
    lps = []
    if o.logprobs:
        for tid, d in zip(o.token_ids, o.logprobs):
            if tid in d:
                lps.append(d[tid].logprob)
    n = len(o.token_ids)
    mean_p = float(sum(math.exp(x) for x in lps) / len(lps)) if lps else None
    mean_lp = float(sum(lps) / len(lps)) if lps else None
    return dict(text=o.text, n_gen=n, mean_p=mean_p, mean_lp=mean_lp, finish=o.finish_reason)

def sp(n, seed):
    return SamplingParams(n=n, temperature=C0['temperature'], top_p=C0['top_p'], max_tokens=C0['max_tokens'],
                          seed=seed, logprobs=0)

def trim(msgs, limit):
    """Drop the oldest exchange (keeping the first question) if the prompt is too long."""
    p = render(msgs)
    while len(tok(p, add_special_tokens=False).input_ids) > limit and len(msgs) > 3:
        msgs = [msgs[0]] + msgs[3:]
        p = render(msgs)
    return p, len(tok(p, add_special_tokens=False).input_ids)


def run_job(dataset, split, limit):
    CFG = make_cfg(dataset, split, limit)
    out_path = os.path.join(args.outd, os.path.basename(gen_path(CFG)))
    os.makedirs(args.outd, exist_ok=True)
    if os.path.exists(out_path):
        print('exists', out_path, flush=True); return
    t_start = time.time()
    exs = [json.loads(l) for l in open(os.path.join(args.datadir, f'{dataset}_{split}.jsonl'))]
    pass  # team B (post hoc): development files carry labels; held-out files have answer=None
    if limit:
        exs = exs[:limit]
    N, R, NSC = CFG['n_agents'], CFG['rounds'], CFG['n_sc']
    recs = [dict(id=ex['id'], gold=ex['answer'], type=ex['type'], rounds=[[None] * N for _ in range(R)], sc=[])
            for ex in exs]
    ctx = [[[{'role': 'user', 'content': first_prompt(ex)}] for _ in range(N)] for ex in exs]
    # Round 0 + independent samples: n_sc i.i.d. samples of the same first prompt; samples 0..N-1 are the agents.
    prompts, plen = [], []
    for ex in exs:
        p = render([{'role': 'user', 'content': first_prompt(ex)}]); prompts.append(p)
        plen.append(len(tok(p, add_special_tokens=False).input_ids))
    t0 = time.time()
    outs = llm.generate(prompts, [sp(NSC, CFG['seed_base'] + 7919 * qi) for qi in range(len(exs))])
    timing = {'load_s': t_load, 'round0_s': time.time() - t0, 'shared_process': True}
    for qi, (ex, o) in enumerate(zip(exs, outs)):
        samples = [summarize(c) for c in o.outputs]
        for s in samples:
            s['pred'] = parse_answer(s['text'], ex['type'], ex.get('n_opts', 4)); s['n_prompt'] = plen[qi]
        recs[qi]['sc'] = samples
        for i in range(N):
            recs[qi]['rounds'][0][i] = samples[i]
            ctx[qi][i].append({'role': 'assistant', 'content': samples[i]['text']})
    # Debate rounds 1..R-1
    for r in range(1, R):
        prompts, idx, plens = [], [], []
        for qi, ex in enumerate(exs):
            for i in range(N):
                others = [recs[qi]['rounds'][r - 1][j]['text'] for j in range(N) if j != i]
                ctx[qi][i].append({'role': 'user', 'content': debate_prompt(ex, others)})
                p, L = trim(ctx[qi][i], CFG['max_model_len'] - CFG['max_tokens'] - 16)
                prompts.append(p); idx.append((qi, i)); plens.append(L)
        t0 = time.time()
        outs = llm.generate(prompts, [sp(1, CFG['seed_base'] + 7919 * qi + 104729 * r + 13 * i) for (qi, i) in idx])
        timing[f'round{r}_s'] = time.time() - t0
        for (qi, i), L, o in zip(idx, plens, outs):
            ex = exs[qi]; s = summarize(o.outputs[0])
            s['pred'] = parse_answer(s['text'], ex['type'], ex.get('n_opts', 4)); s['n_prompt'] = L
            recs[qi]['rounds'][r][i] = s
            ctx[qi][i].append({'role': 'assistant', 'content': s['text']})
        print(f'round {r} done {timing[f"round{r}_s"]:.1f}s', flush=True)

    tmp = out_path + '.tmp'
    with gzip.open(tmp, 'wt') as f:
        for rec in recs:
            f.write(json.dumps(rec) + '\n')
    os.replace(tmp, out_path)
    meta = dict(config=CFG, hash=config_hash(CFG), path=out_path, timing=timing, n=len(exs),
                vllm=__import__('vllm').__version__, torch=torch.__version__,
                finished=time.strftime('%Y-%m-%d %H:%M:%S'), total_s=time.time() - t_start + (t_load if not LOADED_COUNTED else 0.0))
    with open(out_path.replace('.jsonl.gz', '.meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    LOADED_COUNTED.append(1)
    print('saved', out_path, json.dumps(timing), flush=True)

for spec in args.jobs:
    if time.time() - T_START > args.budget_s:
        print('budget reached, not starting', spec, flush=True); break
    d, s, l = spec.split(':')
    run_job(d, s, int(l))
    print('DONE', spec, flush=True)
