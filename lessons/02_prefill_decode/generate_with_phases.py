"""Lesson 2: the same naive loop as Lesson 1, but every step is labeled with its PHASE.

    PREFILL  = step 0. The model reads the whole prompt (many tokens at once)
               and produces the first new token.          → measured as TTFT
    DECODE   = every step after that. The model produces one more token.
                                                           → measured as ITL (inter-token latency)

There's still no cache, so our "decode" step still re-reads the whole sequence.
This lesson measures how big that gap is; Lesson 3 closes it.

The function is a *generator*: it yields one dict per token, so the Streamlit app can show
text as it's produced, and experiments can collect timings.
"""
import time

import torch

from common.sampling import sample


@torch.inference_mode()
def generate_with_phases(model, prompt_ids, params, eos_ids=()):
    tokens = list(prompt_ids)

    for step in range(params.max_new_tokens):
        phase = "prefill" if step == 0 else "decode"

        torch.cuda.synchronize()          # start the clock with an idle GPU
        start = time.perf_counter()

        x = torch.tensor([tokens], device=model.device)
        logits = model(x, use_cache=False).logits
        next_id = sample(logits[:, -1, :], params).item()   # .item() waits for the GPU to finish

        latency = time.perf_counter() - start
        tokens.append(next_id)

        yield {"token_id": next_id, "phase": phase, "latency_s": latency, "tokens_in": x.shape[1]}

        if not params.ignore_eos and next_id in eos_ids:
            break
