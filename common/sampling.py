"""Turning logits into a next token.

The model outputs one score ("logit") per vocabulary entry (~151k for Qwen3).
Sampling decides which token we actually emit:

  greedy       : argmax. Deterministic. Used for correctness tests.
  temperature  : divide logits by T. T<1 sharpens the distribution, T>1 flattens it.
  top-k        : keep only the k highest-scoring tokens.
  top-p        : keep the smallest set of tokens whose probabilities sum to >= p ("nucleus").

Sampling is cheap compared to the forward pass (it's one vector of 151k numbers per
sequence), so we keep it simple and readable.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0      # 0.0 means greedy
    top_k: int = 0                # 0 disables
    top_p: float = 1.0            # 1.0 disables
    max_new_tokens: int = 64
    ignore_eos: bool = False      # benchmarks set this so every request generates exactly max_new_tokens


def sample(logits: torch.Tensor, params: SamplingParams, generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [batch, vocab] -> token ids: [batch]"""
    if params.temperature == 0.0:
        return logits.argmax(dim=-1)

    logits = logits.float() / params.temperature

    if params.top_k > 0:
        k = min(params.top_k, logits.size(-1))
        kth_best = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    if params.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
        cum_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        # Drop a token if the tokens *before* it already reach top_p (so the best token always survives).
        drop_sorted = (cum_probs - sorted_logits.softmax(dim=-1)) >= params.top_p
        drop = drop_sorted.scatter(-1, sorted_idx, drop_sorted)
        logits = logits.masked_fill(drop, float("-inf"))

    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
