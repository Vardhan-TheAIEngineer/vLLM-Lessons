"""LLM: the user-facing entry point, shaped like vLLM's `LLM(model).generate(prompts, params)`.

Lesson 1 state: one request at a time, full recompute every step. Later lessons replace the
internals (KV cache, paged memory, scheduler, batching) while keeping this API stable.
"""
from __future__ import annotations

import torch

from common.device import pick_device
from common.model import DEFAULT_MODEL, load_model
from common.sampling import SamplingParams, sample


class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        self.device = device or pick_device()
        self.model, self.tokenizer = load_model(model, self.device, dtype)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    @torch.inference_mode()
    def _generate_one(self, prompt_ids: list[int], params: SamplingParams) -> list[int]:
        tokens, out = list(prompt_ids), []
        for _ in range(params.max_new_tokens):
            logits = self.model(torch.tensor([tokens], device=self.device), use_cache=False).logits
            nxt = sample(logits[:, -1, :], params).item()
            tokens.append(nxt)
            out.append(nxt)
            if not params.ignore_eos and nxt in self.eos_ids:
                break
        return out

    def generate(self, prompts: list[str], params: SamplingParams | None = None) -> list[dict]:
        params = params or SamplingParams()
        results = []
        for p in prompts:  # one at a time: batching arrives in Phase 3
            ids = self._generate_one(self.tokenizer(p)["input_ids"], params)
            results.append({"text": self.tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids})
        return results
