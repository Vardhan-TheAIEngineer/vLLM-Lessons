"""Two generation loops side by side: the naive one (Lessons 1-2) and the KV-cache one.

Both are generators that yield one event per token:
    {"token_id", "phase", "latency_s", "tokens_in"}
"tokens_in" is how many tokens went through the model in that step. Compare the two:
    naive  : prompt_len, prompt_len+1, prompt_len+2, ...   (grows every step)
    cached : prompt_len, 1, 1, 1, ...                      (one new token per step)
"""
import time

import torch

from common.sampling import sample
from qwen3_with_cache import KVCache, forward


@torch.inference_mode()
def generate_naive(model, prompt_ids, params, eos_ids=()):
    tokens = list(prompt_ids)
    for step in range(params.max_new_tokens):
        torch.cuda.synchronize()
        start = time.perf_counter()

        x = torch.tensor([tokens], device=model.device)                 # the WHOLE sequence
        next_id = sample(model(x, use_cache=False).logits[:, -1, :], params).item()

        tokens.append(next_id)
        yield {"token_id": next_id, "phase": "prefill" if step == 0 else "decode",
               "latency_s": time.perf_counter() - start, "tokens_in": x.shape[1]}
        if not params.ignore_eos and next_id in eos_ids:
            break


@torch.inference_mode()
def generate_with_cache(model, prompt_ids, params, eos_ids=()):
    # Reserve room for the prompt plus every token we might generate. (Lesson 4 looks at
    # how wasteful this up-front reservation is.)
    cache = KVCache(model, max_len=len(prompt_ids) + params.max_new_tokens)

    x = torch.tensor([prompt_ids], device=model.device)                 # step 0: the whole prompt
    for step in range(params.max_new_tokens):
        torch.cuda.synchronize()
        start = time.perf_counter()

        next_id = sample(forward(model, x, cache), params).item()

        yield {"token_id": next_id, "phase": "prefill" if step == 0 else "decode",
               "latency_s": time.perf_counter() - start, "tokens_in": x.shape[1]}
        if not params.ignore_eos and next_id in eos_ids:
            break
        x = torch.tensor([[next_id]], device=model.device)              # next step: ONLY the new token
