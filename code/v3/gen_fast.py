"""v3 fast-agent signals for a heterogeneous team ("generate once, evaluate many"). No sampling, greedy only.
mode direct : mc  -> distribution over option letters after the forced prefix "The answer is (" (1 output token).
              num -> greedy direct answer (<= 24 tokens) after the forced prefix "The answer is", parsed number + logprob.
mode score  : num only -> teacher-forced log-likelihood of " <cand>." after "The answer is" for every distinct candidate
              in the union of all three models' 12 cached samples and the three direct answers (peer scoring).
Usage: gen_fast.py MODE MODEL DATASET:SPLIT [...] [--gendir DIR] [--datadir DIR] [--outd DIR]
Output: <outd>/<model>__<dataset>__<split>__<mode>-<hash>.jsonl.gz (+ .meta.json)"""
import argparse, gzip, json, math, os, sys, time, hashlib, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
from common import MODELS, parse_answer
ap = argparse.ArgumentParser()
ap.add_argument('mode'); ap.add_argument('model'); ap.add_argument('items', nargs='+', help='dataset:split ...')
ap.add_argument('--gendir', default=os.path.join(ROOT, 'results', 'gen'))
ap.add_argument('--datadir', default=os.path.join(ROOT, 'data'))
ap.add_argument('--outd', default=os.path.join(ROOT, 'results', 'v3', 'fast'))
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
T0 = time.time(); os.makedirs(args.outd, exist_ok=True)
CFG = dict(fast_version='f1', gpu_mem=0.29, max_model_len=4096, prefix_mc='The answer is (', prefix_num='The answer is',
           suffix_num='.', num_max_tokens=24)
H = hashlib.sha1(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:8]
TEAM = ['qwen25-3b', 'gemma2-2b', 'qwen3-1.7b']
args.items = [it for it in args.items if not os.path.exists(os.path.join(
    args.outd, f"{args.model}__{it.split(':')[0]}__{it.split(':')[1]}__{args.mode}-{H}.jsonl.gz"))]
if not args.items:
    print('ALL DONE (nothing to do)'); sys.exit(0)
# GPU memory is capped by vLLM's gpu_memory_utilization=0.29 (~9.5 GiB of 32 GiB); initialising CUDA in this process
# before vLLM would force the slow 'spawn' worker start, so torch.cuda is not touched here.
from vllm import LLM, SamplingParams
llm = LLM(model=MODELS[args.model], gpu_memory_utilization=CFG['gpu_mem'], max_model_len=CFG['max_model_len'],
          dtype='bfloat16', seed=20261128, enable_prefix_caching=True)
tok = llm.get_tokenizer(); t_load = time.time() - T0

def render(msgs, prefix=''):
    kw = {'enable_thinking': False} if args.model.startswith(('qwen3', 'smollm3')) else {}
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    if tok.bos_token and p.startswith(tok.bos_token): p = p[len(tok.bos_token):]
    return p + prefix
def mc_prompt(q):
    return ("Answer the following multiple-choice question.\n\n" + q + "\n\nReply with the letter of the correct option only, in the form (X).")
def num_prompt(q):
    return ("Solve the following math problem. " + q + "\n\nReply with the final numerical answer only, without any explanation.")
def ntok(s): return len(tok(s, add_special_tokens=False).input_ids)

def process(item):
    args.dataset, args.split = item.split(':')
    out_path = os.path.join(args.outd, f'{args.model}__{args.dataset}__{args.split}__{args.mode}-{H}.jsonl.gz')
    if os.path.exists(out_path):
        print('exists', out_path); return
    qs = [json.loads(l) for l in open(os.path.join(args.datadir, f'{args.dataset}_{args.split}.jsonl'))]
    if args.limit: qs = qs[:args.limit]
    typ = qs[0]['type']

    def read_gen(m):
        fs = sorted(glob.glob(os.path.join(args.gendir, f'{m}__{args.dataset}__{args.split}__*.jsonl.gz')))
        fs = [f for f in fs if json.load(open(f.replace('.jsonl.gz', '.meta.json')))['config'].get('n_sc') == 12]
        assert len(fs) == 1, fs
        with gzip.open(fs[0], 'rt') as f:
            return {r['id']: r for r in map(json.loads, f)}

    out = []; t1 = time.time()
    if args.mode == 'direct' and typ == 'mc':
        prompts = [render([{'role': 'user', 'content': mc_prompt(q['question'])}], CFG['prefix_mc']) for q in qs]
        outs = llm.generate(prompts, SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=20))
        for q, p, o in zip(qs, prompts, outs):
            letters = 'ABCDE'[:q.get('n_opts', 4)]; d = {}
            for v in o.outputs[0].logprobs[0].values():
                s = v.decoded_token.strip().strip('()').strip()
                if s in letters: d[s] = d.get(s, 0.0) + math.exp(v.logprob)
            z = sum(d.values())
            out.append(dict(id=q['id'], direct={a: d.get(a, 0.0) / z if z > 0 else 1 / len(letters) for a in letters},
                            mass=z, ntok=ntok(p) + 1))
    elif args.mode == 'direct' and typ == 'num':
        prompts = [render([{'role': 'user', 'content': num_prompt(q['question'])}], CFG['prefix_num']) for q in qs]
        outs = llm.generate(prompts, SamplingParams(n=1, temperature=0.0, max_tokens=CFG['num_max_tokens'], logprobs=0))
        for q, p, o in zip(qs, prompts, outs):
            o0 = o.outputs[0]; txt = o0.text
            pred = parse_answer('The answer is' + txt, 'num')
            lp = sum(next(iter(d.values())).logprob for d in o0.logprobs) if o0.logprobs else None
            out.append(dict(id=q['id'], text=txt, pred=pred, lp=lp, n_gen=len(o0.token_ids), ntok=ntok(p) + len(o0.token_ids)))
    elif args.mode == 'score' and typ == 'num':
        gens = {m: read_gen(m) for m in TEAM}
        dirs = {}
        for m in TEAM:
            fs = glob.glob(os.path.join(args.outd, f'{m}__{args.dataset}__{args.split}__direct-{H}.jsonl.gz'))
            assert len(fs) == 1, ('need direct files of all team members first', m)
            with gzip.open(fs[0], 'rt') as f:
                dirs[m] = {r['id']: r for r in map(json.loads, f)}
        jobs = []
        for qi, q in enumerate(qs):
            head = render([{'role': 'user', 'content': num_prompt(q['question'])}], CFG['prefix_num'])
            hid = tok(head, add_special_tokens=False).input_ids
            cands = []
            for m in TEAM:
                for s in (gens[m][q['id']]['sc'] if q['id'] in gens[m] else []):
                    if s['pred'] is not None and s['pred'] not in cands: cands.append(s['pred'])
                dp = dirs[m][q['id']]['pred'] if q['id'] in dirs[m] else None
                if dp is not None and dp not in cands: cands.append(dp)
            for a in cands:
                full = head + ' ' + a + CFG['suffix_num']; fid = tok(full, add_special_tokens=False).input_ids
                j = 0
                while j < min(len(hid), len(fid)) and hid[j] == fid[j]: j += 1
                jobs.append((qi, a, full, j, len(fid)))
        outs = llm.generate([j[2] for j in jobs], SamplingParams(n=1, temperature=0.0, max_tokens=1, prompt_logprobs=0))
        sc = [dict() for _ in qs]
        for (qi, a, full, j, L), o in zip(jobs, outs):
            pl = o.prompt_logprobs; ids = o.prompt_token_ids; off = len(ids) - L
            lp = sum(pl[t][ids[t]].logprob for t in range(j + off, len(ids)))
            sc[qi][a] = dict(lp=lp, n=len(ids) - (j + off), ntok=len(ids))
        for qi, q in enumerate(qs):
            out.append(dict(id=q['id'], cand=sc[qi]))
    else:
        print('nothing to do for mode %s on %s' % (args.mode, typ)); return
    tmp = out_path + '.tmp'
    with gzip.open(tmp, 'wt') as f:
        for x in out: f.write(json.dumps(x) + '\n')
    os.replace(tmp, out_path)
    json.dump(dict(config=CFG, hash=H, model=args.model, dataset=args.dataset, split=args.split, mode=args.mode, n=len(out),
                   t_load=t_load, total_s=time.time() - t1, vllm=__import__('vllm').__version__,
                   finished=time.strftime('%Y-%m-%d %H:%M:%S')), open(out_path.replace('.jsonl.gz', '.meta.json'), 'w'), indent=1)
    print('saved', out_path, len(out), 'compute_s %.1f' % (time.time() - t1), flush=True)


for it in args.items:
    process(it)
print('ALL DONE', flush=True)
