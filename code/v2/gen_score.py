"""v2: direct-answer ("fast agent") signals on cached transcripts ("generate once, evaluate many").
One extra agent of the same model answers WITHOUT reasoning; nothing is sampled, all signals are read from
log-probabilities (greedy, deterministic):
  mc  (ARC, MMLU): one call per question; distribution over the option letters at the first answer position
                   after the forced prefix "The answer is (".
  num (GSM8K)    : for every distinct valid answer among the 12 cached samples, the log-likelihood of
                   " <answer>." after the forced prefix "The answer is" (teacher forcing; one prompt per candidate,
                   shared prefix cached).
Usage: gen_score.py MODEL TRANSCRIPT.jsonl.gz [...]  -> results/v2/score/<basename>__score-<hash>.jsonl.gz"""
import argparse, gzip, json, math, os, re, sys, time, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import MODELS, read_gen, DATA

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('paths', nargs='+')
ap.add_argument('--budget_s', type=float, default=3300)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--outd', default='')
args = ap.parse_args()
T0 = time.time()
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUTD = args.outd or os.path.join(ROOT, 'results', 'v2', 'score'); os.makedirs(OUTD, exist_ok=True)
CFG = dict(score_version='s1', gpu_mem=0.29, max_model_len=4096, prefix_mc='The answer is (', prefix_num='The answer is',
           suffix_num='.')
H = hashlib.sha1(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:8]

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


def mc_prompt(q):
    return ("Answer the following multiple-choice question.\n\n" + q +
            "\n\nReply with the letter of the correct option only, in the form (X).")


def num_prompt(q):
    return ("Solve the following math problem. " + q +
            "\n\nReply with the final numerical answer only, without any explanation.")


SP_MC = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=20)
SP_NUM = SamplingParams(n=1, temperature=0.0, max_tokens=1, prompt_logprobs=0)

for path in args.paths:
    if time.time() - T0 > args.budget_s:
        print('budget reached, not starting', path, flush=True); break
    base = os.path.basename(path).replace('.jsonl.gz', '')
    out_path = os.path.join(OUTD, f'{base}__score-{H}.jsonl.gz')
    if os.path.exists(out_path):
        print('exists', out_path, flush=True); continue
    t_start = time.time()
    dataset = base.split('__')[1]
    recs = read_gen(path)
    if args.limit:
        recs = recs[:args.limit]
    qex = {}
    for f in os.listdir(DATA):
        if f.startswith(dataset + '_') and f.endswith('.jsonl'):
            for l in open(os.path.join(DATA, f)):
                ex = json.loads(l); qex[ex['id']] = ex
    out = []
    if recs[0]['type'] == 'mc':
        prompts = [render([{'role': 'user', 'content': mc_prompt(qex[r['id']]['question'])}], CFG['prefix_mc']) for r in recs]
        outs = llm.generate(prompts, SP_MC)
        for r, p, o in zip(recs, prompts, outs):
            letters = 'ABCDE'[:qex[r['id']].get('n_opts', 4)]
            d = {}
            for v in o.outputs[0].logprobs[0].values():
                s = v.decoded_token.strip().strip('()').strip()
                if s in letters:
                    d[s] = d.get(s, 0.0) + math.exp(v.logprob)
            z = sum(d.values())
            out.append(dict(id=r['id'], direct={a: d.get(a, 0.0) / z if z > 0 else 1 / len(letters) for a in letters},
                            mass=z, ntok=len(tok(p, add_special_tokens=False).input_ids), ncall=1))
        n_prompts = len(prompts)
    else:
        jobs = []
        for ri, r in enumerate(recs):
            q = qex[r['id']]['question']
            head = render([{'role': 'user', 'content': num_prompt(q)}], CFG['prefix_num'])
            hid = tok(head, add_special_tokens=False).input_ids
            cands = []
            for s in r['sc']:
                if s['pred'] is not None and s['pred'] not in cands:
                    cands.append(s['pred'])
            for a in cands:
                full = head + ' ' + a + CFG['suffix_num']
                fid = tok(full, add_special_tokens=False).input_ids
                # first position where the tokenisations differ (the boundary token can merge)
                j = 0
                while j < min(len(hid), len(fid)) and hid[j] == fid[j]:
                    j += 1
                jobs.append((ri, a, full, j, len(fid)))
        outs = llm.generate([j[2] for j in jobs], SP_NUM)
        sc = [dict() for _ in recs]; nt = [0] * len(recs)
        for (ri, a, full, j, L), o in zip(jobs, outs):
            pl = o.prompt_logprobs          # list aligned with prompt tokens (first entry None)
            ids = o.prompt_token_ids
            off = len(ids) - L               # vLLM may prepend BOS
            lp = 0.0
            for t in range(j + off, len(ids)):
                lp += pl[t][ids[t]].logprob
            sc[ri][a] = dict(lp=lp, n=len(ids) - (j + off))
            nt[ri] += len(ids)
        for ri, r in enumerate(recs):
            out.append(dict(id=r['id'], cand=sc[ri], ntok=nt[ri], ncall=len(sc[ri])))
        n_prompts = len(jobs)
    tmp = out_path + '.tmp'
    with gzip.open(tmp, 'wt') as f:
        for x in out:
            f.write(json.dumps(x) + '\n')
    os.replace(tmp, out_path)
    meta = dict(config=CFG, hash=H, model=args.model, transcript=path, n=len(recs), n_prompts=n_prompts, t_load=t_load,
                total_s=time.time() - t_start, vllm=__import__('vllm').__version__, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(meta, open(out_path.replace('.jsonl.gz', '.meta.json'), 'w'), indent=1)
    print('saved', out_path, json.dumps({k: meta[k] for k in ['n', 'n_prompts', 'total_s']}), flush=True)
print('ALL DONE', time.time() - T0, flush=True)
