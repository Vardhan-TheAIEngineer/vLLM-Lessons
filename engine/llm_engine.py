"""LLM: the user-facing entry point, shaped like vLLM's `LLM(model).generate(prompts, params)`.

State after Lesson 2: one request at a time, full recompute every step (no cache yet),
but every step is labeled prefill or decode. `stream()` yields one event per token,
which the Streamlit app (ui/app.py) uses to show text and timings live.
"""
import time

import torch

from common.device import pick_device, sync
from common.model import DEFAULT_MODEL, load_model
from common.sampling import SamplingParams, sample


class LLM:
    name = "Lesson 2: naive loop, no cache"

    def __init__(self, model=DEFAULT_MODEL, device=None, dtype=None):
        self.device = device or pick_device()
        self.model, self.tokenizer = load_model(model, self.device, dtype)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    @torch.inference_mode()
    def stream(self, prompt_ids, params):
        """Yield {"token_id", "phase", "latency_s", "tokens_in"} for each generated token."""
        tokens = list(prompt_ids)
        for step in range(params.max_new_tokens):
            sync(self.device)
            start = time.perf_counter()
            x = torch.tensor([tokens], device=self.device)
            logits = self.model(x, use_cache=False).logits
            next_id = sample(logits[:, -1, :], params).item()
            latency = time.perf_counter() - start

            tokens.append(next_id)
            yield {"token_id": next_id, "phase": "prefill" if step == 0 else "decode",
                   "latency_s": latency, "tokens_in": x.shape[1]}
            if not params.ignore_eos and next_id in self.eos_ids:
                break

    def generate(self, prompts, params=None):
        params = params or SamplingParams()
        results = []
        for p in prompts:  # one at a time: batching arrives in Phase 3
            ids = [e["token_id"] for e in self.stream(self.tokenizer(p)["input_ids"], params)]
            results.append({"text": self.tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids})
        return results
