"""Lesson 1: the most naive way to generate text with an LLM.

    prompt text ──tokenizer──▶ token ids ──▶ ┌──────────────────────────────┐
                                              │  model(ENTIRE sequence)      │ ◀─┐
                                              │  → logits for every position │   │ append the new
                                              │  → keep only the LAST row    │   │ token and run the
                                              │  → sample one token          │ ──┘ whole thing again
                                              └──────────────────────────────┘

An LLM is a function: f(tokens[0..n-1]) -> probability distribution over token n.
To generate N tokens we call it N times, each time on a sequence one token longer.

The deliberate inefficiency: step i feeds ALL (prompt_len + i) tokens through all 28 layers,
although only one token is new. Everything computed for the old tokens is identical to the
previous step, and it's thrown away. We also compute logits for every position (a
[seq_len x 151,936] matrix) when sampling only needs the last row.

This file has no cache and no tricks on purpose. It's the baseline every later lesson beats.
"""
from __future__ import annotations

import time

import torch

from common.device import sync
from common.sampling import SamplingParams, sample


@torch.inference_mode()  # no autograd bookkeeping: we never call backward() during inference
def naive_generate(model, prompt_ids: list[int], params: SamplingParams, eos_ids: set[int] = frozenset(),
                   collector=None, req_id: int = 0, generator: torch.Generator | None = None,
                   system_every: int = 0) -> dict:
    """Generate up to params.max_new_tokens for ONE prompt. Returns generated ids + per-step timings."""
    device = model.device
    tokens = list(prompt_ids)          # the full sequence so far: prompt + everything generated
    generated: list[int] = []
    steps: list[dict] = []

    if collector:
        collector.on_arrival(req_id, len(prompt_ids))
        collector.on_scheduled(req_id)  # single request: no queue, so it's scheduled immediately

    for i in range(params.max_new_tokens):
        # 1) Build the input: the WHOLE sequence, every single step.  Shape [batch=1, seq_len]
        x = torch.tensor([tokens], device=device)

        sync(device)                       # make sure nothing from before leaks into this timing
        t0 = time.perf_counter()

        # 2) Forward pass through all 28 layers for all seq_len positions.
        #    use_cache=False: HF must not keep anything between calls. Every step starts from zero.
        logits = model(x, use_cache=False).logits      # [1, seq_len, vocab]

        # On a GPU, model() returns as soon as Python has *queued* the kernels. If this time is
        # close to the total, the GPU spent the step waiting for Python, not the other way round.
        t_launch = time.perf_counter()

        # 3) Only the last position predicts the next token. The other seq_len-1 rows are waste.
        next_id = sample(logits[:, -1, :], params, generator).item()  # .item() waits for the GPU
        t1 = time.perf_counter()

        # 4) Append and loop.
        tokens.append(next_id)
        generated.append(next_id)

        rec = {"i": i, "seq_len": x.shape[1], "latency_s": t1 - t0, "launch_s": t_launch - t0}
        steps.append(rec)
        if collector:
            collector.on_step("forward", rec["latency_s"], batch_size=1, num_tokens=rec["seq_len"],
                              seq_len=rec["seq_len"], launch_s=rec["launch_s"])
            collector.on_token(req_id)
            if system_every and i % system_every == 0:
                collector.on_system()

        if not params.ignore_eos and next_id in eos_ids:
            break

    if collector:
        collector.on_finish(req_id)
    return {"token_ids": generated, "steps": steps}


def eos_token_ids(model, tokenizer) -> set[int]:
    """Qwen3 can end with more than one token (<|im_end|>, <|endoftext|>); generation_config lists them."""
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids
