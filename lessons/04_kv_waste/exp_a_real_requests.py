"""Experiment A: how much of each request's reserved KV cache is actually used?

We ask the model 30 real questions (chat format) and let it stop by itself when it emits
an end-of-sequence token, like a real server. For each request:

    reserved slots = prompt + MAX_NEW_TOKENS     (what Lesson 3's KVCache allocates up front)
    used slots     = prompt + tokens generated   (what the request actually needed)

Run:  uv run python exp_a_real_requests.py      (~4 min)
"""
import json
import time
from pathlib import Path

import torch

from common.model import load_model
from common.plotting import SERIES, new_fig, save
from common.sampling import SamplingParams, sample
from qwen3_with_cache import KVCache, forward

RESULTS = Path(__file__).parent / "results"
MAX_NEW_TOKENS = 768      # the limit a client might typically ask for

QUESTIONS = [
    "What is the capital of France?",
    "Say hello in Spanish.",
    "What is 17 times 23?",
    "Name three primary colors.",
    "In one sentence, what is a GPU?",
    "Is a tomato a fruit or a vegetable? Answer briefly.",
    "Give me a synonym for 'happy'.",
    "What year did the first person walk on the moon?",
    "Translate 'good morning' into French and German.",
    "What does HTTP stand for?",
    "List five fruits that are red.",
    "Write a haiku about coffee.",
    "Explain what a hash table is in two sentences.",
    "Give three tips for better sleep.",
    "What is the difference between a list and a tuple in Python?",
    "Write a Python function that reverses a string.",
    "Summarize the plot of Romeo and Juliet in a short paragraph.",
    "Explain how a refrigerator keeps food cold.",
    "What are the pros and cons of remote work?",
    "Describe the water cycle.",
    "Write a short story (about 150 words) about a lost umbrella.",
    "Explain how public-key cryptography works, with an example.",
    "Write a SQL query that finds the top 5 customers by total order value, and explain it.",
    "Compare TCP and UDP in a table.",
    "Explain gradient descent to a high-school student.",
    "Write a cover letter for a junior data analyst position.",
    "Explain the causes of World War I in detail.",
    "Write a detailed guide to planning a one-week trip to Japan.",
    "Explain how a transformer neural network works, step by step.",
    "Write a Python class for a bank account with deposit, withdraw and balance methods, plus unit tests.",
]


@torch.inference_mode()
def generate_until_eos(model, prompt_ids, eos_ids):
    cache = KVCache(model, max_len=len(prompt_ids) + MAX_NEW_TOKENS)   # reserve the worst case
    x = torch.tensor([prompt_ids], device=model.device)
    times, tokens = [], []
    for _ in range(MAX_NEW_TOKENS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        next_id = sample(forward(model, x, cache), SamplingParams()).item()   # greedy
        times.append(time.perf_counter() - start)
        tokens.append(next_id)
        if next_id in eos_ids:
            break
        x = torch.tensor([[next_id]], device=model.device)
    return tokens, times, cache.size_mb()


def main():
    model, tok = load_model()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    c = model.config
    kb_per_slot = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2 / 1024

    rows = []
    for i, q in enumerate(QUESTIONS):
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tok(text)["input_ids"]
        tokens, times, reserved_mb = generate_until_eos(model, prompt_ids, eos_ids)

        reserved = len(prompt_ids) + MAX_NEW_TOKENS
        used = len(prompt_ids) + len(tokens)
        rows.append({"question": q, "prompt_len": len(prompt_ids), "generated": len(tokens),
                     "hit_limit": len(tokens) == MAX_NEW_TOKENS and tokens[-1] not in eos_ids,
                     "reserved_slots": reserved, "used_slots": used,
                     "ttft_s": times[0], "decode_s_per_token": sum(times[1:]) / max(1, len(times) - 1)})
        print(f"{i + 1:2d}. prompt {len(prompt_ids):3d} + generated {len(tokens):3d} = used {used:4d} of {reserved:4d}"
              f" reserved ({100 * (1 - used / reserved):3.0f}% wasted)  {q[:50]}")

    total_reserved = sum(r["reserved_slots"] for r in rows)
    total_used = sum(r["used_slots"] for r in rows)
    summary = {
        "max_new_tokens": MAX_NEW_TOKENS, "kb_per_slot": kb_per_slot,
        "total_reserved_mb": total_reserved * kb_per_slot / 1024,
        "total_used_mb": total_used * kb_per_slot / 1024,
        "internal_waste_percent": 100 * (1 - total_used / total_reserved),
        "requests_hit_limit": sum(r["hit_limit"] for r in rows),
    }
    print(f"\nReserved {summary['total_reserved_mb']:.0f} MB, used {summary['total_used_mb']:.0f} MB"
          f" -> {summary['internal_waste_percent']:.0f}% of the reserved KV cache was never used"
          f" ({summary['requests_hit_limit']} of {len(rows)} requests hit the {MAX_NEW_TOKENS}-token limit)")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp_a_real_requests.json").write_text(json.dumps({"summary": summary, "requests": rows}, indent=2))

    rows.sort(key=lambda r: r["used_slots"])
    x = range(len(rows))
    fig, axs = new_fig(w=9)
    ax = axs[0][0]
    ax.bar(x, [r["used_slots"] for r in rows], color=SERIES[2], label="used (prompt + generated)")
    ax.bar(x, [r["reserved_slots"] - r["used_slots"] for r in rows], bottom=[r["used_slots"] for r in rows],
           color="#d0d0d0", label="reserved but never used")
    ax.set_xticks([])
    ax.set_xlabel("30 real requests, sorted by how many slots they used")
    ax.set_ylabel("KV cache slots (tokens)")
    ax.set_title(f"{summary['internal_waste_percent']:.0f}% of reserved KV cache is wasted (internal waste)")
    ax.set_ylim(0, MAX_NEW_TOKENS * 1.35)   # headroom for the legend
    ax.legend(loc="upper left", ncol=2)
    print("saved", save(fig, RESULTS / "exp_a_real_requests.png"))


if __name__ == "__main__":
    main()
