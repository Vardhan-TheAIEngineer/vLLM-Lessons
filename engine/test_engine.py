"""Engine smoke test: the evolving engine must keep matching HF greedy output as internals change."""
import torch

from common.workloads import TEXT_PROMPTS
from engine import LLM, SamplingParams


def test_engine_matches_hf_greedy():
    llm = LLM(dtype=torch.float32)
    out = llm.generate(TEXT_PROMPTS[:2], SamplingParams(max_new_tokens=24))
    for prompt, o in zip(TEXT_PROMPTS[:2], out):
        x = torch.tensor([llm.tokenizer(prompt)["input_ids"]], device=llm.device)
        hf = llm.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=24, do_sample=False,
                                temperature=None, top_p=None, top_k=None)[0, x.shape[1]:].tolist()
        assert o["token_ids"] == hf
