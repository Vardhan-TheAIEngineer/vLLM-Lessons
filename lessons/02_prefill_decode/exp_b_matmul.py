"""Experiment B: WHY is 1 token as expensive as 256? Look at a single matrix multiply.

Most of a transformer is "multiply the tokens by a weight matrix":

    output[N, 4096] = x[N, 4096] @ W[4096, 4096]      (W is 32 MB in fp16)

Two costs, whichever is bigger wins:
  1. MEMORY: the GPU must read all of W from its memory. 32 MB, no matter what N is.
             T4 memory bandwidth = 320 GB/s  ->  at least 0.1 ms.
  2. MATH:   2 * N * 4096 * 4096 floating-point operations (multiply + add).
             T4 fp16 peak = 65 TFLOP/s     ->  grows with N.

Small N: reading W dominates  -> time is flat           = MEMORY-BOUND  (this is decode)
Large N: math dominates       -> time grows with N      = COMPUTE-BOUND (this is a long prefill)

Run:  uv run python lessons/02_prefill_decode/exp_b_matmul.py
"""
import json
from pathlib import Path

import torch

from common.plotting import SERIES, new_fig, save

RESULTS = Path(__file__).parent / "results"
SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
D = 4096
T4_BANDWIDTH_GBS = 320    # spec sheet
T4_PEAK_TFLOPS = 65       # spec sheet, fp16 tensor cores


def time_matmul_ms(x, w, repeats=50):
    # CUDA events measure time on the GPU itself, so Python overhead is not included.
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        x @ w                                  # warm-up
    start.record()
    for _ in range(repeats):
        x @ w
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def main():
    w = torch.randn(D, D, device="cuda", dtype=torch.float16)
    rows = []
    for n in SIZES:
        x = torch.randn(n, D, device="cuda", dtype=torch.float16)
        ms = time_matmul_ms(x, w)
        flops = 2 * n * D * D
        bytes_moved = 2 * (D * D + 2 * n * D)          # read W and x, write the output (2 bytes each)
        tflops = flops / (ms / 1000) / 1e12
        gbs = bytes_moved / (ms / 1000) / 1e9
        rows.append({"tokens": n, "ms": ms, "tflops": tflops, "gb_per_s": gbs})
        print(f"N={n:5d}  {ms:7.3f} ms   {tflops:5.1f} TFLOP/s ({100 * tflops / T4_PEAK_TFLOPS:3.0f}% of peak)"
              f"   {gbs:6.0f} GB/s ({100 * gbs / T4_BANDWIDTH_GBS:3.0f}% of peak)")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp_b_matmul.json").write_text(json.dumps(rows, indent=2))

    n = [r["tokens"] for r in rows]
    fig, axs = new_fig(1, 2, w=5.2)
    left, right = axs[0][0], axs[0][1]
    left.plot(n, [r["ms"] for r in rows], marker="o", color=SERIES[0])
    left.set_title("Time for x[N,4096] @ W[4096,4096]")
    left.set_ylabel("ms")
    right.plot(n, [r["gb_per_s"] for r in rows], marker="o", color=SERIES[0], label="memory used (GB/s)")
    right.plot(n, [r["tflops"] * 10 for r in rows], marker="o", color=SERIES[1], label="math used (TFLOP/s x10)")
    right.axhline(T4_BANDWIDTH_GBS, color=SERIES[0], linestyle="--", linewidth=1)
    right.axhline(T4_PEAK_TFLOPS * 10, color=SERIES[1], linestyle="--", linewidth=1)
    right.set_title("Which resource is the limit? (dashed = T4 peak)")
    right.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N tokens (log scale)")
    print("saved", save(fig, RESULTS / "exp_b_matmul.png"))


if __name__ == "__main__":
    main()
