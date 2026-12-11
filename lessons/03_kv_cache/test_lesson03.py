"""Lesson 3 tests: the KV cache must not change the answer, only the speed.

1. Our hand-written forward gives the same logits as Hugging Face's model.
2. Greedy generation with the cache gives exactly the same tokens as the naive loop and HF generate().
We test in fp32 so tiny rounding differences can't flip a close call between two tokens.
"""
import pytest
import torch

from common.model import load_model
from common.sampling import SamplingParams
from common.workloads import TEXT_PROMPTS
from generate import generate_naive, generate_with_cache
from qwen3_with_cache import KVCache, forward


@pytest.fixture(scope="module")
def fp32():
    return load_model(dtype=torch.float32)


def test_prefill_logits_match_hf(fp32):
    model, tok = fp32
    ids = torch.tensor([tok(TEXT_PROMPTS[0])["input_ids"]], device=model.device)
    ours = forward(model, ids, KVCache(model, max_len=ids.shape[1]))
    theirs = model(ids, use_cache=False).logits[:, -1, :]
    torch.testing.assert_close(ours, theirs, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("prompt", TEXT_PROMPTS[:2])
def test_cache_gives_same_tokens(fp32, prompt):
    model, tok = fp32
    ids = tok(prompt)["input_ids"]
    params = SamplingParams(max_new_tokens=32)

    cached = [e["token_id"] for e in generate_with_cache(model, ids, params)]
    naive = [e["token_id"] for e in generate_naive(model, ids, params)]
    x = torch.tensor([ids], device=model.device)
    hf = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=32, do_sample=False,
                        temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()

    assert cached == naive == hf
