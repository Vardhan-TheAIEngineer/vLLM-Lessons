"""Experiment C: measure prefill and decode SEPARATELY in our real generation loop.

For each prompt length we generate 64 tokens and report:
  prefill  : TTFT, and prompt tokens read per second  (= prompt_len / TTFT)
  decode   : time per new token (ITL), and new tokens per second (= 1 / ITL)

Run:  uv run python lessons/02_prefill_decode/exp_c_phases.py
"""
import json
from pathlib import Path

import numpy as np

from common.model import load_model
from common.plotting import SERIES, new_fig, save
from common.sampling import SamplingParams
from common.workloads import fixed_length
from generate_with_phases import generate_with_phases
from observability import MetricsCollector

RESULTS = Path(__file__).parent / "results"
PROMPT_LENGTHS = [16, 256, 1024, 2048]
NEW_TOKENS = 64


def run_one(model, prompt_len):
    request = fixed_length(1, prompt_len, NEW_TOKENS, seed=prompt_len)[0]
    params = SamplingParams(max_new_tokens=NEW_TOKENS, ignore_eos=True)

    # The collector writes every event to a JSONL file (the Streamlit app can open it later).
    metrics = MetricsCollector(f"exp_c_prompt{prompt_len}", RESULTS)
    metrics.on_arrival(0, prompt_len)
    metrics.on_scheduled(0)
    for event in generate_with_phases(model, request.prompt_token_ids, params):
        metrics.on_step(event["phase"], event["latency_s"], batch_size=1, num_tokens=event["tokens_in"])
        metrics.on_token(0)
    metrics.on_finish(0)
    summary = metrics.close()

    ttft = summary["ttft_s"]["mean"]
    itl = summary["itl_s"]["p50"]
    return {
        "prompt_len": prompt_len,
        "ttft_ms": ttft * 1000,
        "itl_p50_ms": itl * 1000,
        "prefill_tokens_per_s": prompt_len / ttft,   # prompt tokens read per second
        "decode_tokens_per_s": 1 / itl,              # new tokens written per second
    }


def main():
    model, _ = load_model()
    run_one(model, 16)  # warm-up run, not recorded in the table
    rows = []
    for prompt_len in PROMPT_LENGTHS:
        r = run_one(model, prompt_len)
        rows.append(r)
        print(f"prompt {prompt_len:5d} | PREFILL TTFT {r['ttft_ms']:6.1f} ms = {r['prefill_tokens_per_s']:7.0f} tok/s"
              f" | DECODE {r['itl_p50_ms']:6.1f} ms/token = {r['decode_tokens_per_s']:5.1f} tok/s")

    (RESULTS / "exp_c_phases.json").write_text(json.dumps(rows, indent=2))

    x = np.arange(len(rows))
    fig, axs = new_fig()
    ax = axs[0][0]
    ax.bar(x - 0.2, [r["prefill_tokens_per_s"] for r in rows], width=0.4, color=SERIES[0], label="prefill (prompt tokens/s)")
    ax.bar(x + 0.2, [r["decode_tokens_per_s"] for r in rows], width=0.4, color=SERIES[1], label="decode (new tokens/s)")
    ax.set_yscale("log")
    ax.set_ylim(1, 300_000)  # headroom above the bars so the legend doesn't cover them
    ax.set_xticks(x, [str(r["prompt_len"]) for r in rows])
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("tokens per second (log scale)")
    ax.set_title("Prefill reads thousands of tokens/s; decode writes a few")
    ax.legend(loc="upper left")
    print("saved", save(fig, RESULTS / "exp_c_phases.png"))


if __name__ == "__main__":
    main()
