"""Experiment B: replay the real requests from Experiment A through a shared, fixed-size KV pool.

Our engine still serves one request at a time (batching is Phase 3), so we can't yet run
many requests at once on the GPU. But memory is just bookkeeping: which slots belong to whom.
So we REPLAY the real numbers from Experiment A (prompt length, answer length, measured
time per token) as if a server ran many of them at the same time, and watch the pool.

Setup (same for both policies):
  - pool of 16,384 slots (1.75 GB of KV cache at 112 KB per slot)
  - 150 requests arrive at random times, about 3 per second (a Poisson process)
  - each client asks for max_tokens = 256, 512, 1024 or 2048 (picked at random)
  - first come, first served: if the next request doesn't fit, it waits (and so does everyone behind it)

Two policies:
  reserve_max : reserve prompt + max_tokens up front    (what Lesson 3 does)
  exact       : reserve prompt + the real answer length  (impossible: nobody knows the answer length
                in advance. It's the best case, for comparison.)

Assumption to keep in mind: each request runs at the per-token speed measured in Experiment A
(one at a time). A real batched server would run at a different speed; the MEMORY picture is what we study.

Run:  uv run python exp_b_pool_replay.py      (instant, no GPU; needs Experiment A's results)
"""
import json
import random
from collections import deque
from pathlib import Path

import numpy as np

from common.plotting import SERIES, new_fig, save
from contiguous_pool import ContiguousPool

RESULTS = Path(__file__).parent / "results"
POOL_SLOTS = 16_384
NUM_ARRIVALS = 150
ARRIVALS_PER_SECOND = 3.0
CLIENT_MAX_TOKENS = [256, 512, 1024, 2048]
TICK = 0.05   # simulation time step, seconds


def make_requests(measured):
    rng = random.Random(0)
    t, requests = 0.0, []
    for i in range(NUM_ARRIVALS):
        t += rng.expovariate(ARRIVALS_PER_SECOND)
        m = measured[i % len(measured)]
        max_tokens = rng.choice(CLIENT_MAX_TOKENS)
        out = min(m["generated"], max_tokens)
        requests.append({"id": i, "arrival": t, "prompt": m["prompt_len"], "out": out, "max_tokens": max_tokens,
                         "s_per_token": m["decode_s_per_token"],
                         "duration": m["ttft_s"] + out * m["decode_s_per_token"]})
    return requests


def replay(requests, policy):
    pool = ContiguousPool(POOL_SLOTS)
    todo = deque(dict(r) for r in requests)      # copies, so both policies start fresh
    waiting, running, done = deque(), [], []
    timeline, worst_snapshot = [], None
    t = 0.0

    while todo or waiting or running:
        while todo and todo[0]["arrival"] <= t:          # new arrivals join the queue
            waiting.append(todo.popleft())

        for r in [r for r in running if t >= r["end"]]:   # finished requests free their block
            pool.free(r["slot"], r["reserved"])
            running.remove(r)
            done.append(r)

        while waiting:                                     # admit in arrival order
            r = waiting[0]
            r["reserved"] = r["prompt"] + (r["max_tokens"] if policy == "reserve_max" else r["out"])
            slot = pool.allocate(r["reserved"])
            if slot is None:
                if pool.total_free() >= r["reserved"]:     # enough memory in total, but not in one piece
                    r["blocked_by_fragmentation"] = True
                    if worst_snapshot is None or pool.total_free() > worst_snapshot["free"]:
                        worst_snapshot = {"t": t, "free": pool.total_free(), "needed": r["reserved"],
                                          "holes": list(pool.holes),
                                          "blocks": [(x["slot"], x["reserved"]) for x in running]}
                break
            r.update(slot=slot, start=t, end=t + r["duration"])
            running.append(waiting.popleft())

        used = sum(r["prompt"] + min(r["out"], int((t - r["start"]) / r["s_per_token"])) for r in running)
        timeline.append({"t": t, "reserved": POOL_SLOTS - pool.total_free(), "used": used,
                         "free": pool.total_free(), "largest_hole": pool.largest_hole(),
                         "running": len(running), "waiting": len(waiting)})
        t += TICK

    busy = [x for x in timeline if x["running"] > 0]
    queued = [x for x in timeline if x["waiting"] > 0 and x["free"] > 0]
    return {
        "policy": policy,
        "total_time_s": t,
        "avg_running": float(np.mean([x["running"] for x in busy])),
        "avg_wait_s": float(np.mean([r["start"] - r["arrival"] for r in done])),
        "p95_wait_s": float(np.percentile([r["start"] - r["arrival"] for r in done], 95)),
        "used_of_reserved_percent": 100 * sum(x["used"] for x in busy) / sum(x["reserved"] for x in busy),
        "external_fragmentation_percent": 100 * float(np.mean([1 - x["largest_hole"] / x["free"] for x in queued]))
                                          if queued else 0.0,
        "requests_blocked_by_fragmentation": sum(1 for r in done if r.get("blocked_by_fragmentation")),
        "timeline": timeline,
        "worst_snapshot": worst_snapshot,
    }


def main():
    measured = json.loads((RESULTS / "exp_a_real_requests.json").read_text())["requests"]
    requests = make_requests(measured)
    results = [replay(requests, "reserve_max"), replay(requests, "exact")]

    for r in results:
        print(f"{r['policy']:11s} | all done in {r['total_time_s']:5.1f} s | avg running {r['avg_running']:5.1f}"
              f" | avg wait {r['avg_wait_s']:5.1f} s (p95 {r['p95_wait_s']:5.1f} s)"
              f" | used/reserved {r['used_of_reserved_percent']:3.0f}%"
              f" | external frag {r['external_fragmentation_percent']:3.0f}%"
              f" | blocked by fragmentation: {r['requests_blocked_by_fragmentation']} requests")
    (RESULTS / "exp_b_pool_replay.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "timeline"} for r in results], indent=2))

    # Figure 1: memory over time, one panel per policy
    fig, axs = new_fig(1, 2, w=5.5)
    for ax, r in zip(axs[0], results):
        tl = r["timeline"]
        ts = [x["t"] for x in tl]
        ax.fill_between(ts, [x["reserved"] for x in tl], color=SERIES[0], alpha=0.25, label="reserved")
        ax.plot(ts, [x["used"] for x in tl], color=SERIES[2], label="actually used")
        ax.axhline(POOL_SLOTS, color="#666666", linestyle="--", linewidth=1, label="pool size")
        ax.set_title(f"{r['policy']}: {r['used_of_reserved_percent']:.0f}% of reserved is used")
        ax.set_xlabel("seconds")
        ax.set_ylim(0, POOL_SLOTS * 1.1)
    axs[0][0].set_ylabel("KV cache slots")
    axs[0][1].legend(loc="upper right")
    print("saved", save(fig, RESULTS / "exp_b_memory_timeline.png"))

    # Figure 2: how many requests run at once, and how many wait
    fig, axs = new_fig(1, 2, w=5.5)
    for i, r in enumerate(results):
        ts = [x["t"] for x in r["timeline"]]
        axs[0][0].plot(ts, [x["running"] for x in r["timeline"]], color=SERIES[i], label=r["policy"])
        axs[0][1].plot(ts, [x["waiting"] for x in r["timeline"]], color=SERIES[i], label=r["policy"])
    axs[0][0].set_title("Requests running at the same time")
    axs[0][1].set_title("Requests waiting for memory")
    for ax in axs[0]:
        ax.set_xlabel("seconds")
        ax.legend(loc="upper right")
    print("saved", save(fig, RESULTS / "exp_b_running_waiting.png"))

    # Figure 3: what the pool looked like when fragmentation blocked a request
    snap = results[0]["worst_snapshot"]
    if snap:
        fig, axs = new_fig(h=2.9, w=9)
        ax = axs[0][0]
        ax.broken_barh(snap["blocks"], (0, 1), facecolors=SERIES[0], edgecolor="white", linewidth=1)
        ax.broken_barh(snap["holes"], (0, 1), facecolors="#e7e7e7", edgecolor="white", linewidth=1)
        ax.set_xlim(0, POOL_SLOTS)
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlabel("pool slot (blue = reserved by a running request, grey = free)")
        ax.set_title(f"t={snap['t']:.1f}s: {snap['free']:,} slots free in total, but split into gaps.\n"
                     f"The next request needs {snap['needed']:,} in one piece; the largest gap is "
                     f"{max(h[1] for h in snap['holes']):,}.")
        print("saved", save(fig, RESULTS / "exp_b_fragmentation_snapshot.png"))


if __name__ == "__main__":
    main()
