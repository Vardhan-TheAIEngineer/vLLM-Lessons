"""Lesson 2 test: labeling phases must not change the output.
Our loop must still produce exactly what HF generate() produces (greedy, fp32)."""
import torch

from common.model import load_model
from common.sampling import SamplingParams
from common.workloads import TEXT_PROMPTS
from generate_with_phases import generate_with_phases


def test_same_tokens_as_hf_and_phases_are_labeled():
    model, tok = load_model(dtype=torch.float32)
    prompt_ids = tok(TEXT_PROMPTS[0])["input_ids"]

    events = list(generate_with_phases(model, prompt_ids, SamplingParams(max_new_tokens=16)))
    ours = [e["token_id"] for e in events]

    x = torch.tensor([prompt_ids], device=model.device)
    hf = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=16, do_sample=False,
                        temperature=None, top_p=None, top_k=None)[0, len(prompt_ids):].tolist()

    assert ours == hf
    assert events[0]["phase"] == "prefill"
    assert all(e["phase"] == "decode" for e in events[1:])
