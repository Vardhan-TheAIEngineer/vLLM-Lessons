"""Experiment A: how does time per token change as the text gets longer, without vs with a KV cache?

Same short prompt, 1,024 new tokens, greedy. Lesson 1 showed the naive line growing;
now we put the cached line next to it.

Run:  uv run python exp_a_growth.py      (~1.5 min; the naive run is the slow part)
"""
import json
from pathlib import Path

import numpy as np

from common.model import load_model
from common.plotting import SERIES, label_line_end, new_fig, save
from common.sampling import SamplingParams
from common.workloads import TEXT_PROMPTS
from generate import generate_naive, generate_with_cache

RESULTS = Path(__file__).parent / "results"
NEW_TOKENS = 1024


def main():
    model, tok = load_model()
    prompt_ids = tok(TEXT_PROMPTS[0])["input_ids"]
    params = SamplingParams(max_new_tokens=NEW_TOKENS, ignore_eos=True)

    list(generate_with_cache(model, prompt_ids, SamplingParams(max_new_tokens=8)))  # warm-up

    results = {}
    for name, gen in [("naive", generate_naive), ("kv_cache", generate_with_cache)]:
        events = list(gen(model, prompt_ids, params))
        ms = [e["latency_s"] * 1000 for e in events]
        results[name] = {
            "ms_per_step": ms,
            "first_64_median_ms": float(np.median(ms[:64])),
            "last_64_median_ms": float(np.median(ms[-64:])),
            "total_s": sum(ms) / 1000,
            "tokens_processed": sum(e["tokens_in"] for e in events),
        }
        r = results[name]
        print(f"{name:9s} first 64 steps {r['first_64_median_ms']:6.1f} ms | last 64 steps {r['last_64_median_ms']:6.1f} ms"
              f" | total {r['total_s']:6.1f} s | tokens through the model {r['tokens_processed']:,}")

    speedup = results["naive"]["total_s"] / results["kv_cache"]["total_s"]
    print(f"KV cache is {speedup:.1f}x faster for {NEW_TOKENS} tokens")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp_a_growth.json").write_text(json.dumps(
        {"prompt_len": len(prompt_ids), "new_tokens": NEW_TOKENS, "speedup": speedup, **results}, indent=2))

    fig, axs = new_fig()
    ax = axs[0][0]
    seq = len(prompt_ids) + np.arange(NEW_TOKENS)
    for name, color in [("naive", SERIES[0]), ("kv_cache", SERIES[2])]:
        ms = results[name]["ms_per_step"]
        ax.plot(seq, ms, color=color, linewidth=1, label=name.replace("_", " "))
        label_line_end(ax, seq, ms, f"{np.median(ms[-64:]):.0f} ms")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("sequence length (tokens)")
    ax.set_ylabel("ms per new token")
    ax.set_title("With a KV cache, time per token stays flat")
    ax.legend(loc="upper left")
    print("saved", save(fig, RESULTS / "exp_a_growth.png"))


if __name__ == "__main__":
    main()
