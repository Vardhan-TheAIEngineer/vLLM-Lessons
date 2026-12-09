"""Lesson 1 benchmark: measure how the naive loop behaves as the sequence grows.

Experiments (same seeded inputs every run):
  A. growth  : one short text prompt, generate many tokens greedily. Plot latency of every step
               against the sequence length that step had to process.
  B. sweep   : prompts of 16 / 256 / 1024 / 2048 tokens, 256 new tokens each.
               How do time-to-first-token and per-token latency depend on prompt length?
  C. waste   : count tokens pushed through the model vs tokens that actually needed computing.

Usage:  python lessons/01_single_request/run_lesson.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repo root, for `common` and `observability`

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.device import hardware_summary, pick_device  # noqa: E402
from common.model import load_model, model_facts  # noqa: E402
from common.plotting import INK_2, SERIES, label_line_end, new_fig, save  # noqa: E402
from common.sampling import SamplingParams  # noqa: E402
from common.workloads import TEXT_PROMPTS, fixed_length  # noqa: E402
from naive_generate import eos_token_ids, naive_generate  # noqa: E402
from observability import MetricsCollector  # noqa: E402

RESULTS = HERE / "results"


def warmup(model, tok):
    """The first CUDA calls pay one-time costs (context init, kernel selection, memory pool growth).
    Never let those pollute a measurement."""
    naive_generate(model, tok(TEXT_PROMPTS[0])["input_ids"], SamplingParams(max_new_tokens=8, ignore_eos=True))


def exp_growth(model, tok, meta, n_new):
    prompt = tok(TEXT_PROMPTS[0])["input_ids"]
    col = MetricsCollector("A_growth", RESULTS, meta | {"experiment": "growth", "prompt_len": len(prompt)})
    out = naive_generate(model, prompt, SamplingParams(max_new_tokens=n_new, ignore_eos=True),
                         collector=col, system_every=64)
    summary = col.close()
    print(f"[A] prompt={len(prompt)} new={n_new}: wall {summary['wall_time_s']:.1f}s, "
          f"{summary['output_tokens_per_s']:.1f} tok/s")
    print("    sample text:", repr(tok.decode(out["token_ids"][:60]))[:300])
    return out["steps"], summary, len(prompt)


def exp_sweep(model, meta, prompt_lens, n_new):
    rows = []
    for L in prompt_lens:
        req = fixed_length(1, L, n_new, seed=L)[0]
        col = MetricsCollector(f"B_sweep_p{L}", RESULTS, meta | {"experiment": "sweep", "prompt_len": L})
        naive_generate(model, req.prompt_token_ids, SamplingParams(max_new_tokens=n_new, ignore_eos=True),
                       collector=col)
        s = col.close()
        rows.append({"prompt_len": L, "new_tokens": n_new, "ttft_s": s["ttft_s"]["mean"],
                     "itl_p50_s": s["itl_s"]["p50"], "itl_p99_s": s["itl_s"]["p99"],
                     "e2e_s": s["e2e_s"]["mean"], "output_tokens_per_s": s["output_tokens_per_s"],
                     "tokens_processed": s["tokens_processed"], "tokens_needed": L + n_new})
        r = rows[-1]
        print(f"[B] prompt={L:5d}: TTFT {r['ttft_s']*1e3:6.1f} ms | ITL p50 {r['itl_p50_s']*1e3:6.1f} ms "
              f"p99 {r['itl_p99_s']*1e3:6.1f} ms | {r['output_tokens_per_s']:5.1f} tok/s | "
              f"processed {r['tokens_processed']:,} vs needed {r['tokens_needed']:,} tokens")
    return rows


# ---------------------------------------------------------------------------------------- plots
def plot_growth(steps, prompt_len):
    seq = np.array([s["seq_len"] for s in steps])
    lat = np.array([s["latency_s"] for s in steps]) * 1e3
    launch = np.array([s["launch_s"] for s in steps]) * 1e3
    fig, axs = new_fig(1, 1)
    ax = axs[0][0]
    ax.plot(seq, lat, color=SERIES[0], linewidth=1, alpha=0.35)
    k = 15  # rolling median removes one-off spikes (OS jitter, the occasional allocator call)
    smooth = np.array([np.median(lat[max(0, i - k):i + 1]) for i in range(len(lat))])
    ax.plot(seq, smooth, color=SERIES[0], label="step latency")
    ax.plot(seq, launch, color=SERIES[1], linewidth=1.5, label="time for Python to launch the work")
    label_line_end(ax, seq, smooth, f"{smooth[-1]:.0f} ms")
    ax.set_xlabel("sequence length processed in this step (tokens)")
    ax.set_ylabel("ms per generated token")
    ax.set_ylim(bottom=0)
    ax.set_title(f"No cache: step latency grows with sequence length (prompt {prompt_len})")
    ax.legend(loc="upper left")
    return save(fig, RESULTS / "A_step_latency_vs_seq_len.png")


def plot_waste(steps, prompt_len):
    i = np.arange(1, len(steps) + 1)
    processed = np.cumsum([s["seq_len"] for s in steps])
    needed = prompt_len + i  # each token's work only truly has to happen once
    fig, axs = new_fig(1, 1)
    ax = axs[0][0]
    ax.plot(i, processed / 1e6, color=SERIES[0], label="tokens pushed through the model (naive)")
    ax.plot(i, needed / 1e6, color=SERIES[2], label="tokens that needed computing")
    label_line_end(ax, i, processed / 1e6, f"{processed[-1]/1e6:.2f} M")
    label_line_end(ax, i, needed / 1e6, f"{needed[-1]/1e3:.1f} k")
    ax.set_xlabel("tokens generated")
    ax.set_ylabel("cumulative tokens processed (millions)")
    ax.set_title(f"Quadratic vs linear work: {processed[-1] / needed[-1]:.0f}x redundant after {len(steps)} tokens")
    ax.legend(loc="upper left")
    return save(fig, RESULTS / "C_cumulative_work.png")


def plot_sweep(rows):
    labels = [str(r["prompt_len"]) for r in rows]
    x = np.arange(len(rows))
    fig, axs = new_fig(1, 2, w=5.2)
    for ax, key, title, color in [(axs[0][0], "ttft_s", "Time to first token", SERIES[0]),
                                  (axs[0][1], "itl_p50_s", "Per-token latency after that (p50)", SERIES[1])]:
        vals = np.array([r[key] for r in rows]) * 1e3
        ax.bar(x, vals, color=color, width=0.6)
        for xi, v in zip(x, vals):
            ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color=INK_2)
        ax.set_xticks(x, labels)
        ax.set_xlabel("prompt length (tokens)")
        ax.set_ylabel("ms")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    return save(fig, RESULTS / "B_prompt_sweep.png")


def plot_gpu_vs_user(steps):
    """Two panels on purpose (different units): how hard the GPU works vs what the user sees."""
    seq = np.array([s["seq_len"] for s in steps])
    lat = np.array([s["latency_s"] for s in steps])
    k = 15
    smooth = np.array([np.median(lat[max(0, i - k):i + 1]) for i in range(len(lat))])
    fig, axs = new_fig(1, 2, w=5.2)
    a, b = axs[0][0], axs[0][1]
    a.plot(seq, seq / smooth / 1e3, color=SERIES[0])
    a.set_title("GPU: tokens processed / s")
    a.set_ylabel("thousand tokens / s")
    b.plot(seq, 1 / smooth, color=SERIES[1])
    b.set_title("User: new tokens / s")
    b.set_ylabel("tokens / s")
    for ax in (a, b):
        ax.set_xlabel("sequence length (tokens)")
        ax.set_ylim(bottom=0)
    return save(fig, RESULTS / "A_gpu_work_vs_user_speed.png")


def replot():
    """Rebuild all plots from saved results (no model, no GPU needed)."""
    from observability import load_jsonl
    steps = [r for r in load_jsonl(RESULTS / "A_growth.jsonl") if r["type"] == "step"]
    report = json.loads((RESULTS / "lesson01_report.json").read_text(encoding="utf-8"))
    p = report["growth"]["prompt_len"]
    for f in (plot_growth(steps, p), plot_waste(steps, p), plot_sweep(report["sweep"]), plot_gpu_vs_user(steps)):
        print("wrote", f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke test")
    ap.add_argument("--replot", action="store_true", help="only regenerate plots from results/")
    args = ap.parse_args()
    if args.replot:
        return replot()
    n_growth, sweep_lens, n_sweep = (64, [16, 256], 32) if args.quick else (2000, [16, 256, 1024, 2048], 256)

    torch.manual_seed(0)
    device = pick_device()
    model, tok = load_model(device=device)
    meta = {"lesson": "01_single_request", "hardware": hardware_summary(device), "model": model_facts(model)}
    RESULTS.mkdir(exist_ok=True)
    print(json.dumps(meta, indent=1))

    warmup(model, tok)
    steps, growth_summary, prompt_len = exp_growth(model, tok, meta, n_growth)
    rows = exp_sweep(model, meta, sweep_lens, n_sweep)

    plots = [plot_growth(steps, prompt_len), plot_waste(steps, prompt_len), plot_sweep(rows),
             plot_gpu_vs_user(steps)]

    lat = np.array([s["latency_s"] for s in steps])
    report = {
        "meta": meta,
        "growth": {"prompt_len": prompt_len, "new_tokens": len(steps),
                   "first_64_steps_ms_median": float(np.median(lat[:64]) * 1e3),
                   "last_64_steps_ms_median": float(np.median(lat[-64:]) * 1e3),
                   "launch_ms_median_first_64": float(np.median([s["launch_s"] for s in steps[:64]]) * 1e3),
                   "wall_s": growth_summary["wall_time_s"],
                   "tokens_processed": int(sum(s["seq_len"] for s in steps)),
                   "tokens_needed": prompt_len + len(steps),
                   "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None},
        "sweep": rows,
        "plots": [p.name for p in plots],
    }
    with open(RESULTS / "lesson01_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    g = report["growth"]
    print(f"[A] step latency: first 64 steps {g['first_64_steps_ms_median']:.1f} ms -> "
          f"last 64 steps {g['last_64_steps_ms_median']:.1f} ms; launch {g['launch_ms_median_first_64']:.1f} ms")
    print(f"[C] processed {g['tokens_processed']:,} tokens for {g['tokens_needed']:,} needed "
          f"({g['tokens_processed'] / g['tokens_needed']:.0f}x)")
    print("plots:", [str(p) for p in plots])


if __name__ == "__main__":
    main()
