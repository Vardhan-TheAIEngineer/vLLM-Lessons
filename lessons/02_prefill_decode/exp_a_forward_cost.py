"""Experiment A: how long does ONE forward pass take for N tokens?

We time the full model on N = 1, 2, 4, ... 2048 tokens and record two numbers:

  wall time  : what we wait for (Python + GPU together)
  GPU busy   : the sum of the time the GPU actually spent running kernels
               (measured with torch.profiler)

If wall time >> GPU busy, the GPU is sitting idle, waiting for Python to send work.

Run:  uv run python lessons/02_prefill_decode/exp_a_forward_cost.py
"""
import json
import time
from pathlib import Path

import torch

from common.model import load_model
from common.plotting import SERIES, label_line_end, new_fig, save

RESULTS = Path(__file__).parent / "results"
SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]


def wall_time_ms(model, x, repeats=10):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        model(x, use_cache=False)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000


def gpu_busy_ms(model, x):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        model(x, use_cache=False)
        torch.cuda.synchronize()
    # add up the time of every GPU kernel that ran (microseconds -> ms)
    return sum(e.self_device_time_total for e in prof.key_averages()) / 1000


@torch.inference_mode()
def main():
    model, _ = load_model()
    rows = []
    for n in SIZES:
        x = torch.randint(0, 150_000, (1, n), device="cuda")
        model(x, use_cache=False)  # warm-up: the first call for a new shape is slower
        wall = wall_time_ms(model, x)
        busy = gpu_busy_ms(model, x)
        rows.append({"tokens": n, "wall_ms": wall, "gpu_busy_ms": busy, "wall_ms_per_token": wall / n})
        print(f"N={n:5d}  wall {wall:7.1f} ms   GPU busy {busy:7.1f} ms   "
              f"GPU idle {100 * (1 - busy / wall):4.0f}%   per token {wall / n:7.3f} ms")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp_a_forward_cost.json").write_text(json.dumps(rows, indent=2))

    n = [r["tokens"] for r in rows]
    wall = [r["wall_ms"] for r in rows]
    busy = [r["gpu_busy_ms"] for r in rows]
    fig, axs = new_fig()
    ax = axs[0][0]
    ax.plot(n, wall, marker="o", color=SERIES[0], label="wall time (what we wait)")
    ax.plot(n, busy, marker="o", color=SERIES[1], label="GPU busy time")
    label_line_end(ax, n, wall, f"{wall[-1]:.0f} ms")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("tokens in one forward pass (log scale)")
    ax.set_ylabel("ms")
    ax.set_title("One forward pass: 1 token costs about the same as 256")
    ax.legend(loc="upper left")
    print("saved", save(fig, RESULTS / "exp_a_forward_cost.png"))


if __name__ == "__main__":
    main()
