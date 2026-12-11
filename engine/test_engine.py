"""Engine test: with or without the KV cache, the engine must match HF greedy output."""
import pytest
import torch

from common.sampling import SamplingParams
from common.workloads import TEXT_PROMPTS
from engine import LLM


@pytest.fixture(scope="module")
def llm():
    return LLM(dtype=torch.float32)


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_engine_matches_hf_greedy(llm, use_kv_cache):
    ids = llm.tokenizer(TEXT_PROMPTS[1])["input_ids"]
    ours = [e["token_id"] for e in llm.stream(ids, SamplingParams(max_new_tokens=24), use_kv_cache)]
    x = torch.tensor([ids], device=llm.device)
    hf = llm.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=24, do_sample=False,
                            temperature=None, top_p=None, top_k=None)[0, len(ids):].tolist()
    assert ours == hf
