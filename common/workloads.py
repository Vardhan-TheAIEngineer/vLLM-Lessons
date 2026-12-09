"""Standard benchmark workloads, so every lesson is measured on the SAME inputs.

If lesson 7 is measured on different prompts than lesson 3, a speedup could just be
"easier inputs". So workloads here are deterministic (seeded) and versioned by their
parameters.

Shapes we care about:
  - fixed_length     : every request identical in size. Clean for controlled experiments.
  - random_lengths   : uniformly varying prompt/output lengths (like nano-vllm's bench: 100-1024).
                       Variation is what later breaks static batching.
  - poisson_arrivals : requests arrive over time instead of all at t=0, like a real server.
  - shared_prefix    : many requests share a long system prompt (used for prefix caching).

Prompts are random token IDs by default: for *timing*, the model does the same work no
matter what the tokens mean. For *reading output*, use TEXT_PROMPTS.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# Qwen3's regular vocab is ids [0, 151643); ids above that are special/control tokens.
SAFE_VOCAB_RANGE = (0, 151_000)

TEXT_PROMPTS = [
    "The key idea behind an inference engine for large language models is",
    "Explain in simple terms why GPUs are good at matrix multiplication:",
    "Here is a short story about a robot who learns to paint:",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]


@dataclass
class Request:
    req_id: int
    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival_time: float = 0.0          # seconds after benchmark start
    meta: dict = field(default_factory=dict)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)


def _random_tokens(rng: random.Random, n: int) -> list[int]:
    lo, hi = SAFE_VOCAB_RANGE
    return [rng.randrange(lo, hi) for _ in range(n)]


def fixed_length(num_requests: int, prompt_len: int, output_len: int, seed: int = 0) -> list[Request]:
    rng = random.Random(seed)
    return [Request(i, _random_tokens(rng, prompt_len), output_len) for i in range(num_requests)]


def random_lengths(num_requests: int, prompt_range=(100, 1024), output_range=(100, 1024),
                   seed: int = 0) -> list[Request]:
    rng = random.Random(seed)
    return [Request(i, _random_tokens(rng, rng.randint(*prompt_range)), rng.randint(*output_range))
            for i in range(num_requests)]


def poisson_arrivals(requests: list[Request], rate_per_s: float, seed: int = 0) -> list[Request]:
    """Assign arrival times with exponential inter-arrival gaps (= a Poisson process).
    That's the standard model of independent users hitting a server."""
    rng = random.Random(seed)
    t = 0.0
    for r in requests:
        t += rng.expovariate(rate_per_s)
        r.arrival_time = t
    return requests


def shared_prefix(num_requests: int, prefix_len: int = 512, suffix_range=(16, 128),
                  output_range=(32, 128), seed: int = 0) -> list[Request]:
    rng = random.Random(seed)
    prefix = _random_tokens(rng, prefix_len)
    return [Request(i, prefix + _random_tokens(rng, rng.randint(*suffix_range)), rng.randint(*output_range),
                    meta={"prefix_len": prefix_len}) for i in range(num_requests)]


def text_requests(tokenizer, max_new_tokens: int = 64) -> list[Request]:
    return [Request(i, tokenizer(p)["input_ids"], max_new_tokens, meta={"text": p})
            for i, p in enumerate(TEXT_PROMPTS)]
