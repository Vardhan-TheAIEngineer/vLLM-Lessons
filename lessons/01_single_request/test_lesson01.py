"""Lesson 1 sanity tests.

1. Our naive loop must produce exactly what HF's own `generate()` produces under greedy decoding.
   If it doesn't, every later speedup is meaningless: being fast at the wrong answer is easy.
   We test in fp32: fp16 rounding can legitimately flip a near-tie argmax between two
   different-but-correct computation orders, and we want a strict test here.
2. Sampling helpers behave: top_k=1 and a tiny top_p collapse to greedy; a seeded generator is reproducible.
"""
import pytest
import torch

from common.model import load_model
from common.sampling import SamplingParams, sample
from common.workloads import TEXT_PROMPTS
from naive_generate import eos_token_ids, naive_generate

N_NEW = 32


@pytest.fixture(scope="module")
def fp32_model():
    return load_model(dtype=torch.float32)


@pytest.mark.parametrize("prompt", TEXT_PROMPTS)
def test_matches_hf_generate_greedy(fp32_model, prompt):
    model, tok = fp32_model
    ids = tok(prompt)["input_ids"]
    ours = naive_generate(model, ids, SamplingParams(max_new_tokens=N_NEW), eos_token_ids(model, tok))["token_ids"]
    x = torch.tensor([ids], device=model.device)
    hf = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N_NEW, do_sample=False,
                        temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
    assert ours == hf, f"\nours: {tok.decode(ours)!r}\nhf:   {tok.decode(hf)!r}"


def test_sampling_degenerate_cases_equal_greedy():
    logits = torch.randn(4, 1000)
    greedy = sample(logits, SamplingParams(temperature=0.0))
    assert torch.equal(sample(logits, SamplingParams(temperature=1.0, top_k=1)), greedy)
    assert torch.equal(sample(logits, SamplingParams(temperature=1.0, top_p=1e-6)), greedy)


def test_sampling_seeded_reproducible():
    logits = torch.randn(4, 1000)
    p = SamplingParams(temperature=0.8, top_k=50, top_p=0.9)
    a = sample(logits, p, torch.Generator().manual_seed(123))
    b = sample(logits, p, torch.Generator().manual_seed(123))
    assert torch.equal(a, b)
