"""Experiment B: Lesson 2's prompt-length sweep, now naive vs KV cache.

For prompts of 16 / 256 / 1,024 / 2,048 tokens (64 new tokens each) we measure
TTFT, time per decode token, peak GPU memory, and how big the KV cache is.
Every run is also logged to results/*.jsonl so you can open it in the Streamlit app.

Run:  uv run python exp_b_prompt_sweep.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from common.model import load_model
from common.plotting import SERIES, new_fig, save
from common.sampling import SamplingParams
from common.workloads import fixed_length
from generate import generate_naive, generate_with_cache
from observability import MetricsCollector

RESULTS = Path(__file__).parent / "results"
PROMPT_LENGTHS = [16, 256, 1024, 2048]
NEW_TOKENS = 64


def run(model, gen, name, prompt_len):
    prompt_ids = fixed_length(1, prompt_len, NEW_TOKENS, seed=prompt_len)[0].prompt_token_ids
    params = SamplingParams(max_new_tokens=NEW_TOKENS, ignore_eos=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    metrics = MetricsCollector(f"exp_b_{name}_prompt{prompt_len}", RESULTS)
    metrics.on_arrival(0, prompt_len)
    metrics.on_scheduled(0)
    for e in gen(model, prompt_ids, params):
        metrics.on_step(e["phase"], e["latency_s"], batch_size=1, num_tokens=e["tokens_in"])
        metrics.on_token(0)
    metrics.on_finish(0)
    s = metrics.close()

    return {"method": name, "prompt_len": prompt_len,
            "ttft_ms": s["ttft_s"]["mean"] * 1000,
            "itl_p50_ms": s["itl_s"]["p50"] * 1000,
            "decode_tokens_per_s": 1 / s["itl_s"]["p50"],
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20}


def main():
    model, _ = load_model()
    c = model.config
    # bytes per token = 2 (k and v) x layers x kv_heads x head_dim x 2 bytes (fp16)
    kv_bytes_per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2
    print(f"KV cache costs {kv_bytes_per_token / 1024:.0f} KB per token")

    run(model, generate_with_cache, "warmup", 16)
    rows = []
    for prompt_len in PROMPT_LENGTHS:
        for name, gen in [("naive", generate_naive), ("kv_cache", generate_with_cache)]:
            r = run(model, gen, name, prompt_len)
            r["kv_cache_mb"] = kv_bytes_per_token * (prompt_len + NEW_TOKENS) / 2**20 if name == "kv_cache" else 0
            rows.append(r)
            print(f"prompt {prompt_len:5d} {name:9s} | TTFT {r['ttft_ms']:6.1f} ms | decode {r['itl_p50_ms']:6.1f} ms/token"
                  f" = {r['decode_tokens_per_s']:5.1f} tok/s | peak GPU {r['peak_gpu_mb']:6.0f} MB"
                  f" | KV cache {r['kv_cache_mb']:5.0f} MB")
    for p in (RESULTS / "exp_b_warmup_prompt16.jsonl", RESULTS / "exp_b_warmup_prompt16_summary.json"):
        p.unlink()
    (RESULTS / "exp_b_prompt_sweep.json").write_text(json.dumps(rows, indent=2))

    x = np.arange(len(PROMPT_LENGTHS))
    fig, axs = new_fig()
    ax = axs[0][0]
    for offset, name, color in [(-0.2, "naive", SERIES[0]), (0.2, "kv_cache", SERIES[2])]:
        vals = [r["decode_tokens_per_s"] for r in rows if r["method"] == name]
        ax.bar(x + offset, vals, width=0.4, color=color, label=name.replace("_", " "))
        for xi, v in zip(x + offset, vals):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, [str(p) for p in PROMPT_LENGTHS])
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("decode speed (new tokens / s)")
    ax.set_title("Decode speed: KV cache no longer slows down with long prompts")
    ax.set_ylim(0, max(r["decode_tokens_per_s"] for r in rows) * 1.35)  # room for the legend
    ax.legend(loc="upper center", ncol=2)
    print("saved", save(fig, RESULTS / "exp_b_prompt_sweep.png"))


if __name__ == "__main__":
    main()
