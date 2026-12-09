# Lesson 1: Single-request generation, no cache

> **Main idea:** an LLM produces one token per forward pass. The naive loop feeds the *whole*
> sequence through the model every step, so the work per token grows with the sequence and the
> total work grows quadratically.

## Run it

```bash
cd ~/mini-vllm && export PATH=$HOME/.local/bin:$PATH
bash lessons/01_single_request/run.sh            # tests + full benchmark (~5 min on a T4)
bash lessons/01_single_request/run.sh --quick    # 30 s smoke test
uv run python lessons/01_single_request/run_lesson.py --replot   # rebuild plots from results/ only
```

| File | What it is |
|---|---|
| `naive_generate.py` | The generation loop: about 30 lines of logic, heavily commented |
| `run_lesson.py` | Experiments A/B/C below, plots, `results/lesson01_report.json` |
| `test_lesson01.py` | Our output == HF `generate()` (greedy, fp32) on 4 prompts; sampling sanity checks |
| `results/` | Raw per-step JSONL, per-run summaries, report, plots (committed, so you can diff future runs) |

## 1. The problem

None yet. This is the baseline. We start from the simplest thing that works and measure it.

## 2. The concept

An LLM is a function: *tokens[0..n-1] → probability of each possible token n*.
Generating text is calling that function in a loop:

```
"The key idea ... is"  ──tokenizer──▶  [785, 1376, 4522, ..., 374]       (12 tokens)

step 0:  model([785 ... 374])                 → logits[12 x 151936] → keep last row → sample " to"
step 1:  model([785 ... 374, 311])            → logits[13 x 151936] → keep last row → sample " extract"
step 2:  model([785 ... 374, 311, 8649])      → logits[14 x 151936] → ...
  ...
step i:  model(all 12 + i tokens)             ← everything for the first 12+i-1 tokens is
                                                 recomputed, bit for bit the same as last step
```

Three pieces:
1. **Tokenizer:** text ↔ integer ids (Qwen3 has 151,936 of them).
2. **Forward pass:** 28 transformer layers turn ids into one row of *logits* (scores) per position.
3. **Sampling:** turn the last row of logits into one token (greedy = argmax; or temperature/top-k/top-p; see `common/sampling.py`).

Two sources of waste are built into this loop:
- **Recomputing the past.** Inside each layer, every position computes the same intermediate values (attention's keys and values, which Lesson 3 is about) as it did last step.
- **Computing logits nobody reads.** The last layer multiplies *every* position by a 1024 × 151,936 matrix, but we keep only the last row. At 2,000 tokens that's a 2,000 × 151,936 tensor: **at least 608 MB** in fp16, created and thrown away every step.

## 3. Implementation walkthrough

`naive_generate.py`, per step:
1. `x = torch.tensor([tokens])`: the entire sequence, shape `[1, seq_len]`.
2. `model(x, use_cache=False).logits`: HF's Qwen3 forward. `use_cache=False` forbids HF from keeping
   anything between calls (HF *has* a cache; we switch it off to see the cost of not having one).
3. `sample(logits[:, -1, :])`, then `.item()`. `.item()` copies to the CPU, which forces Python to wait for the GPU.
4. Append, repeat. Stop at EOS unless `ignore_eos` (benchmarks force a fixed length).

**Timing on a GPU:** `model(x)` returns as soon as Python has *queued* the CUDA kernels.
We record that moment separately (`launch_s`) from when the result is actually ready
(`latency_s`). That split turned out to be the most interesting number in this lesson.

**Observability:** every step calls `MetricsCollector.on_step/on_token` (`observability/collector.py`),
which appends JSON lines to `results/*.jsonl`. TTFT, inter-token latency (ITL) percentiles and throughput are derived from those timestamps.

**Correctness:** `test_lesson01.py` checks that our loop produces exactly the same tokens as HF's
`model.generate()` under greedy decoding (fp32). **6/6 passed.**

## 4. Results

Hardware: Tesla T4 (15 GB, compute capability 7.5), fp16, torch 2.14.1+cu130, 2-core Xeon host. Qwen3-0.6B = 596M params = 1.19 GB of weights.

### A. Latency per token grows with the sequence

12-token prompt, 2,000 generated tokens:

![step latency](results/A_step_latency_vs_seq_len.png)

| | value |
|---|---|
| step latency, first 64 steps (median) | **35.4 ms** |
| step latency, last 64 steps (median) | **202.1 ms** (5.7x slower) |
| total time for 2,000 tokens | **205.7 s** (9.7 tok/s on average) |
| peak GPU memory | 2,486 MB (weights 1,190 MB + logits + activations) |

Three regimes are visible:
- **Up to ~450 tokens it's flat at ~35 ms, and 33.8 ms of that is Python launching kernels** (orange line).
  The GPU finishes each kernel faster than Python can queue the next one, so it sits waiting. On this box, short forward passes are **limited by the CPU's kernel-launch overhead**, not by the GPU. (A forward pass is several hundred small kernels: 28 layers × (norms, projections, rotary embeddings, attention, MLP...).)
- **Beyond ~450 tokens, latency grows linearly.** The GPU now has enough work per kernel that it, not Python, is the bottleneck.
- **Orange spikes**, where launch time equals the full step: the most likely cause is PyTorch's caching memory allocator having to request a larger block from CUDA (the logits tensor grows by 300 KB every step). A fresh CUDA allocation can block the CPU until the GPU catches up. We haven't profiled this, so treat it as a hypothesis.

![GPU work vs user speed](results/A_gpu_work_vs_user_speed.png)

Left: tokens the GPU processes per second climbs until ~450 tokens, then plateaus at **~10–11k tokens/s**.
That's the GPU running at full speed. Right: what the *user* sees falls from **29 to 5 tokens/s**.
**The GPU stays busy, but almost all of that work is recomputation, so the user gets slower and slower output.**

### B. Prompt length sweep (256 new tokens each)

![prompt sweep](results/B_prompt_sweep.png)

| prompt | TTFT | ITL p50 | ITL p99 | output tok/s | tokens processed | tokens needed |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 36.5 ms | 36.9 ms | 38.7 ms | 27.1 | 36,736 | 272 |
| 256 | 36.8 ms | 39.5 ms | 45.5 ms | 24.9 | 98,176 | 512 |
| 1,024 | 92.9 ms | 108.0 ms | 119.7 ms | 9.3 | 294,784 | 1,280 |
| 2,048 | 203.7 ms | 223.5 ms | 262.3 ms | 4.4 | 556,928 | 2,304 |

**Notice: TTFT ≈ ITL in every row.** In this engine, producing the first token (reading the prompt) and
producing the 200th token are the *same operation* on almost the same input. A longer prompt doesn't only
delay the first token; it slows down every token after it as well.

### C. Redundant work

![cumulative work](results/C_cumulative_work.png)

Generating 2,000 tokens pushed **2,023,000 token-positions** through all 28 layers, when only
**2,012** positions are new. That's **1,005x** redundant work. Generating N tokens costs
~N²/2 position-computations instead of N.

## 5. Remaining drawbacks → Lesson 2

1. Every step redoes the whole sequence. We need the model to *remember* the past instead of recomputing it.
2. Before building that, we need to understand *what kind of work* a forward pass is. Two observations need explaining:
   - One forward pass costs **the same 35 ms for 1 token or 400 tokens**. Why doesn't more work take more time?
   - **Reading the prompt** and **generating a token** are different jobs (many tokens at once vs one new token), but this engine can't tell them apart. Lesson 2 splits them into **prefill** and **decode**, measures each separately, and introduces the compute-bound vs memory-bound picture that explains the flat region.
