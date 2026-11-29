import time, sys, os
from vllm import LLM, SamplingParams
m = sys.argv[1]
t0 = time.time()
llm = LLM(model=m, gpu_memory_utilization=0.28, max_model_len=4096, seed=0, dtype='bfloat16')
print('load', time.time() - t0, flush=True)
tok = llm.get_tokenizer()
qs = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"] * 1024
prompts = [tok.apply_chat_template([{"role": "user", "content": q + " Reason step by step and end with 'The answer is X'."}], tokenize=False, add_generation_prompt=True) for q in qs]
sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=512, seed=None, logprobs=1)
t0 = time.time(); out = llm.generate(prompts, sp); dt = time.time() - t0
ntok = sum(len(o.outputs[0].token_ids) for o in out)
print('gen', dt, 'tokens', ntok, 'tok/s', ntok / dt, flush=True)
print(out[0].outputs[0].text[-300:])
