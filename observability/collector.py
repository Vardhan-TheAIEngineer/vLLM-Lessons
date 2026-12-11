"""MetricsCollector: the one place every lesson reports what happened.

Two kinds of data:

1. Request lifecycle events (per request):
       arrival ──queue──▶ scheduled ──prefill──▶ first token ──decode──▶ ... ──▶ finish
   From these timestamps we derive the user-facing latency metrics:
       queue time   = scheduled - arrival
       TTFT         = first_token - arrival      (Time To First Token: "how long until text appears")
       ITL          = gap between consecutive tokens  (Inter-Token Latency: "how smooth is streaming")
       E2E latency  = finish - arrival

2. Engine steps (one per forward pass): phase, batch size, tokens processed, latency, and
   whatever extra fields a lesson cares about (KV usage, padding, queue lengths...). Extra
   fields are free-form on purpose so later lessons can add them without changing this file.

Everything is appended to a JSONL file as it happens (one JSON object per line), so a crash
still leaves data behind and a live dashboard can tail the file. `summary()` turns it into
headline numbers; `close()` writes `<run>_summary.json` next to it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from observability import system


@dataclass
class RequestTrace:
    req_id: int
    prompt_tokens: int = 0
    arrival: float | None = None
    scheduled: float | None = None
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None


def _pct(values, qs=(50, 95, 99)) -> dict:
    if len(values) == 0:
        return {f"p{q}": None for q in qs} | {"mean": None}
    arr = np.asarray(values, dtype=float)
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs} | {"mean": float(arr.mean())}


class MetricsCollector:
    def __init__(self, run_name: str, out_dir: str | Path, meta: dict | None = None):
        self.run_name = run_name
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / f"{run_name}.jsonl"
        # buffering=1 means "write every line to disk immediately", so the Streamlit app
        # can read the file while a run is still going.
        self._f = open(self.path, "w", encoding="utf-8", buffering=1)
        self.t0 = time.perf_counter()  # all timestamps are seconds relative to this
        self.requests: dict[int, RequestTrace] = {}
        self.steps: list[dict] = []
        self.meta = meta or {}
        self._write({"type": "meta", "run": run_name, **self.meta})

    # ---- time & io -------------------------------------------------------------------
    def now(self) -> float:
        return time.perf_counter() - self.t0

    def _write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec) + "\n")

    # ---- request lifecycle -------------------------------------------------------------
    def on_arrival(self, req_id: int, prompt_tokens: int, t: float | None = None) -> None:
        t = self.now() if t is None else t
        self.requests[req_id] = RequestTrace(req_id, prompt_tokens, arrival=t)
        self._write({"type": "arrival", "req": req_id, "t": t, "prompt_tokens": prompt_tokens})

    def on_scheduled(self, req_id: int, t: float | None = None) -> None:
        t = self.now() if t is None else t
        self.requests[req_id].scheduled = t
        self._write({"type": "scheduled", "req": req_id, "t": t})

    def on_token(self, req_id: int, t: float | None = None) -> None:
        t = self.now() if t is None else t
        self.requests[req_id].token_times.append(t)
        self._write({"type": "token", "req": req_id, "t": t})

    def on_finish(self, req_id: int, t: float | None = None) -> None:
        t = self.now() if t is None else t
        self.requests[req_id].finish = t
        self._write({"type": "finish", "req": req_id, "t": t})

    # ---- engine steps ------------------------------------------------------------------
    def on_step(self, phase: str, latency_s: float, batch_size: int, num_tokens: int, **extra) -> None:
        """One forward pass. num_tokens = tokens actually pushed through the model this step."""
        rec = {"type": "step", "t": self.now(), "step": len(self.steps), "phase": phase,
               "latency_s": latency_s, "batch_size": batch_size, "num_tokens": num_tokens, **extra}
        self.steps.append(rec)
        self._write(rec)

    def on_system(self) -> dict:
        rec = {"type": "system", "t": self.now(), **system.snapshot()}
        self._write(rec)
        return rec

    # ---- summary -----------------------------------------------------------------------
    def summary(self) -> dict:
        reqs = [r for r in self.requests.values() if r.finish is not None]
        ttft = [r.token_times[0] - r.arrival for r in reqs if r.token_times]
        queue = [r.scheduled - r.arrival for r in reqs if r.scheduled is not None]
        e2e = [r.finish - r.arrival for r in reqs]
        itl = [b - a for r in reqs for a, b in zip(r.token_times, r.token_times[1:])]
        gen_tokens = sum(len(r.token_times) for r in reqs)
        prompt_tokens = sum(r.prompt_tokens for r in reqs)

        wall = (max(r.finish for r in reqs) - min(r.arrival for r in reqs)) if reqs else 0.0
        by_phase: dict[str, dict] = {}
        for s in self.steps:
            p = by_phase.setdefault(s["phase"], {"steps": 0, "time_s": 0.0, "tokens": 0})
            p["steps"] += 1
            p["time_s"] += s["latency_s"]
            p["tokens"] += s["num_tokens"]
        for p in by_phase.values():
            p["tokens_per_s"] = p["tokens"] / p["time_s"] if p["time_s"] else None

        return {
            "run": self.run_name, **self.meta,
            "num_requests": len(reqs),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": gen_tokens,
            "wall_time_s": wall,
            "output_tokens_per_s": gen_tokens / wall if wall else None,
            "requests_per_s": len(reqs) / wall if wall else None,
            # tokens the model actually computed over vs tokens that were *needed* (prompt + generated).
            # A ratio > 1 means redundant work.
            "tokens_processed": sum(s["num_tokens"] for s in self.steps),
            "queue_time_s": _pct(queue),
            "ttft_s": _pct(ttft),
            "itl_s": _pct(itl),
            "e2e_s": _pct(e2e),
            "phases": by_phase,
        }

    def close(self) -> dict:
        s = self.summary()
        self._write({"type": "summary", **s})
        self._f.close()
        with open(self.out_dir / f"{self.run_name}_summary.json", "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        return s


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
