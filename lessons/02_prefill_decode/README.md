# Lesson 2: Prefill vs decode

> **Main idea:** generating text has two phases that stress the GPU in opposite ways.
> **Prefill** reads the whole prompt in one pass: lots of math, so it's *compute-bound*.
> **Decode** produces one token per pass: very little math, but all 1.19 GB of weights must still be
> read from GPU memory, so it's *memory-bound*. On our box it's even worse: *overhead-bound*, because Python can't keep the GPU busy.

## Run it

```bash
cd ~/mini-vllm && export PATH=$HOME/.local/bin:$PATH
bash lessons/02_prefill_decode/run.sh        # test + experiments A, B, C (~2 min)

# the playground UI (then on the laptop: ssh -L 8501:localhost:8501 kk_user@<gpu-ip>, open http://localhost:8501)
uv run streamlit run ui/app.py
```

| File | What it does |
|---|---|
| `generate_with_phases.py` | Lesson 1's loop, now labeling each step `prefill` or `decode` |
| `exp_a_forward_cost.py` | Time one forward pass for 1 … 2,048 tokens: wall time vs GPU busy time |
| `exp_b_matmul.py` | Time one matrix multiply for 1 … 8,192 tokens: memory-bound vs compute-bound |
| `exp_c_phases.py` | Measure prefill and decode speed separately in real generation |
| `test_lesson02.py` | Output still equals HF `generate()`, and phases are labeled correctly |
| `../../ui/app.py` | Streamlit app: type a prompt, watch tokens and metrics live; browse saved runs |

## 1. The problem from Lesson 1

- One forward pass cost **~35 ms whether it processed 1 token or 400**. Why doesn't more work take more time?
- Time to first token (TTFT) was about equal to the time per later token (ITL) at every prompt length (2,048-token prompt: 204 ms vs 223 ms). Reading a prompt and writing one new token looked like the same job.

## 2. The concept

### Two phases

```
prompt: "The key idea behind ... is"   (P tokens)

PREFILL  (once)       model reads all P prompt tokens in ONE forward pass
                      → produces the 1st new token          → this time is TTFT
DECODE   (repeated)   model produces ONE more token per forward pass
                      → 2nd, 3rd, 4th ... token              → each step's time is ITL
```

Prefill has **P tokens of work** available at once. Decode has only **1 new token** of real work per step.
(In our engine decode still re-reads everything, because there's no cache yet. That's Lesson 3.)

### Three possible speed limits

Every forward pass must do two things: **read the weights** from GPU memory and **do the math**.
And before either can happen, **Python must tell the GPU what to do**: a forward pass is hundreds of small kernels, each launched by Python.

| Limit | What's slow | When it happens |
|---|---|---|
| **Overhead-bound** | Python launching kernels; the GPU waits idle | Small work per kernel and a slow CPU (our 2-core host) |
| **Memory-bound** | Reading weights from GPU memory (T4: 320 GB/s spec) | Few tokens per pass: **decode** |
| **Compute-bound** | The math itself (T4: 65 TFLOP/s fp16 spec) | Many tokens per pass: **long prefill** |

Why few tokens means memory-bound: a weight matrix `W[4096, 4096]` (32 MB) must be read **once per pass,
no matter how many tokens** use it. With 1 token you read 32 MB to do only 33 MFLOP of math. With 1,000 tokens you read the
same 32 MB and do 1,000x more math. So **more tokens per pass = more useful work for each byte read**.

```
time ▲
     │                                    ╱  compute-bound: time grows with tokens
     │                                  ╱
     │                                ╱
     │ ──────────────────────────────╱   memory-bound: time flat (reading weights dominates)
     │
     └──────────────────────────────────────▶ tokens per forward pass
                         ▲
                 "ridge point": where math time = memory time
```

## 3. Implementation walkthrough

- `generate_with_phases.py`: the same loop as Lesson 1, written as a Python **generator** that `yield`s one
  event per token: `{"token_id", "phase", "latency_s", "tokens_in"}`. `phase` is `"prefill"` for step 0, else `"decode"`.
  Both the experiments and the Streamlit app consume this stream.
- `exp_a_forward_cost.py`: times the whole model with two clocks:
  - **wall time**: `time.perf_counter()` around 10 forward passes (with `torch.cuda.synchronize()`)
  - **GPU busy time**: `torch.profiler` adds up how long every GPU kernel actually ran

  The gap between the two is time the GPU spent **idle, waiting for Python**.
- `exp_b_matmul.py`: times `x[N, 4096] @ W[4096, 4096]` with **CUDA events** (timers that run on the GPU,
  so Python overhead is excluded), then converts the time to GB/s read and TFLOP/s computed.
- `exp_c_phases.py`: runs real generation and splits it into the two phases:
  - prefill speed = `prompt_len / TTFT`
  - decode speed = `1 / ITL`

## 4. Results

Tesla T4, fp16, Qwen3-0.6B (1.19 GB of weights), 2-core Xeon host.

### A. One forward pass: wall time vs GPU busy time

![forward cost](results/exp_a_forward_cost.png)

| tokens in one pass | wall time | GPU busy | GPU idle |
|---:|---:|---:|---:|
| 1 | 33.2 ms | 11.7 ms | **65%** |
| 16 | 43.6 ms | 15.4 ms | 65% |
| 256 | 45.3 ms | 19.6 ms | 57% |
| 512 | 46.9 ms | 40.0 ms | 15% |
| 1,024 | 94.1 ms | 89.4 ms | 5% |
| 2,048 | 203.3 ms | 206.4 ms | ~0% |

(At 2,048, busy is slightly above wall because the profiler run adds a little overhead of its own; treat it as about 0% idle.)

What this says:
- **Up to 256 tokens, the GPU is idle about 60% of the time.** It finishes each kernel and waits for Python to launch the next.
  That's why Lesson 1's latency was flat at ~35 ms: **we were overhead-bound**.
- Even the GPU's own work barely grows from 1 to 256 tokens (11.7 → 19.6 ms). Processing 256x more tokens costs
  only 1.7x more GPU time. That's the **memory-bound** regime: the cost is reading the weights, not the math.
  Reading 1.19 GB at the ~240 GB/s we measure in Experiment B takes ~5 ms. The rest of the 11.7 ms is the fixed cost of
  hundreds of tiny kernels.
- From ~512 tokens, time doubles when tokens double: **compute-bound**. Per-token cost settles at ~0.09 ms.

### B. One matrix multiply: where memory-bound turns into compute-bound

![matmul](results/exp_b_matmul.png)

| N tokens | time | memory used | math used |
|---:|---:|---:|---:|
| 1 | 0.159 ms | 211 GB/s (66% of spec) | 0.2 TFLOP/s (0.3%) |
| 64 | 0.144 ms | **241 GB/s (75%)** | 14.9 TFLOP/s (23%) |
| 128 | 0.217 ms | 165 GB/s | 19.8 TFLOP/s |
| 256 | 0.349 ms | 108 GB/s | **24.6 TFLOP/s (38%)** |
| 8,192 | 12.4 ms | 14 GB/s | 22.1 TFLOP/s (34%) |

- **N = 1 to 64: time is flat (~0.15 ms).** The GPU is reading the 32 MB weight as fast as it can. 64 tokens cost the
  same as 1, so the extra 63 tokens are **free**.
- **N ≥ 256: time grows with N.** Memory use falls, and math stays at ~22–26 TFLOP/s. That's compute-bound.
- **The crossover (ridge point) is around N ≈ 100–200 tokens.** Quick check: for this matmul, the math done per byte read
  is about N FLOP/byte. Our measured limits are ~26 TFLOP/s ÷ ~240 GB/s ≈ 108 FLOP/byte, so the ridge is at N ≈ 108. That matches.
- We reach only ~35–40% of the 65 TFLOP/s on the spec sheet. That figure is a best-case number. The T4 is a 70 W card, and
  it most likely lowers its clock speed under sustained heavy math. We didn't measure the clocks, so treat this as a likely cause.
  Measured numbers beat spec sheets.

### C. Prefill vs decode in real generation (64 new tokens)

![phases](results/exp_c_phases.png)

| prompt | TTFT (prefill) | prefill speed | time per new token (decode) | decode speed |
|---:|---:|---:|---:|---:|
| 16 | 36.7 ms | 436 tok/s | 36.2 ms | 27.6 tok/s |
| 256 | 41.8 ms | 6,119 tok/s | 38.0 ms | 26.3 tok/s |
| 1,024 | 87.3 ms | 11,727 tok/s | 101.0 ms | 9.9 tok/s |
| 2,048 | 203.3 ms | 10,074 tok/s | 216.3 ms | **4.6 tok/s** |

- **Prefill is efficient.** With 1,024+ prompt tokens it processes ~10–12k tokens/s, the GPU's full compute speed from Experiment A.
- **Decode is terrible.** At a 2,048-token prompt, each new token takes 216 ms, as long as the entire prefill, to produce **one** token.
  That's a **~2,200x gap** between prefill tokens/s and decode tokens/s.
- What decode *should* cost: one new token's worth of work. Experiment A says a 1-token pass costs **33 ms** of wall time (11.7 ms of GPU work),
  no matter how long the sequence is. Our decode at 2,048 tokens is **6.5x slower than that**, purely because it recomputes the past.

### The Streamlit playground

`ui/app.py` uses the same engine. Type a prompt, generate, and watch the per-token latency bars (blue = prefill, orange = decode)
grow as the text gets longer. That's Lesson 1's quadratic cost, live. Every playground run is saved to `ui/runs/*.jsonl`.
The **Saved runs** tab opens those files or any lesson's `results/*.jsonl` and shows a summary, step latencies and a
request timeline (queued → prefill → decode). The timeline will matter once we serve many requests in Phase 3.
The very first request after starting the app has a slower TTFT (~350 ms in testing): that's one-time GPU warm-up, not the model.

## 5. Remaining drawbacks → Lesson 3

1. **Decode recomputes the entire past every step**, so it costs as much as a full prefill (216 ms vs a possible ~33 ms at 2,048 tokens).
   The fix is to **save the per-token intermediate results (the keys and values in attention)** from earlier steps and reuse them.
   That's the **KV cache**, next lesson.
2. Even with a cache, a 1-token decode step is **memory-bound** (Experiment B: 64 tokens cost the same as 1)
   and, on this box, **overhead-bound** (Experiment A: GPU idle 65%). That's the key to Phase 3: **serve many requests at once**
   and their decode steps share the same weight reads almost for free (*batching*).
3. Python launch overhead (33 ms wall vs 11.7 ms GPU) is what CUDA graphs fix (optional Lesson 18).
