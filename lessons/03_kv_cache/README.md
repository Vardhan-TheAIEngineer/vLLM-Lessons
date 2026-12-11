# Lesson 3: The KV cache

> **Main idea:** inside attention, every token produces a **key** and a **value** vector. They depend only on
> that token and the tokens before it, so they never change. Compute them once, store them, and reuse them.
> Then each new token costs **one token's worth of work** instead of the whole sequence's.

## Run it

```bash
cd ~/mini-vllm && export PATH=$HOME/.local/bin:$PATH
bash lessons/03_kv_cache/run.sh          # 3 tests + 2 experiments (~3 min)
uv run streamlit run ui/app.py           # playground now has a "Use KV cache" toggle
```

| File | What it does |
|---|---|
| `qwen3_with_cache.py` | **The lesson.** Our own attention with a KV cache, plus the `KVCache` class (~100 lines, mostly comments) |
| `generate.py` | `generate_naive` and `generate_with_cache` side by side: spot the difference |
| `exp_a_growth.py` | 1,024 new tokens: time per token, naive vs cached |
| `exp_b_prompt_sweep.py` | Prompts of 16 to 2,048 tokens: TTFT, decode speed, peak memory, KV cache size |
| `test_lesson03.py` | Our logits == HF's logits; cached tokens == naive tokens == HF `generate()` |

## 1. The problem from Lesson 2

- Decode with a 2,048-token prompt took **216 ms per token (4.6 tok/s)**, because every step re-ran the whole sequence.
- A forward pass of **1 token** costs ~33 ms, so decode *should* be about that, no matter how long the text is.

## 2. The concept

### What attention computes

In each of the 28 layers, attention turns every token into three vectors:

| vector | intuition | depends on |
|---|---|---|
| **q** (query) | "what am I looking for?" | this token |
| **k** (key) | "what do I contain?" | this token (and, through the earlier layers, the tokens before it) |
| **v** (value) | "what do I pass on if you pick me?" | same as k |

The new token's query is compared with the **keys of all tokens so far**, and the output is a weighted mix of their **values**.

Tokens only look *backwards* (that's the causal mask), so a token's k and v **never change once computed**: adding
token 500 doesn't change token 3's key. Lesson 1 recomputed all of them at every step anyway.

### The cache

```
                 slot:  0    1    2   ...  n-1    n    n+1  ...  max_len-1
cache.k[layer] =     [ k0 | k1 | k2 | ... | kn-1 |    |    | ... |          ]
cache.v[layer] =     [ v0 | v1 | v2 | ... | vn-1 |    |    | ... |          ]
                                                 ^ cache.length = n

prefill   : run the P prompt tokens, write slots 0..P-1           (same work as before)
decode    : run ONLY the 1 new token:
              1. compute its q, k, v
              2. WRITE k, v into slot n
              3. READ slots 0..n, attend, produce the next token
```

Per step, the model now processes **1 token instead of n**. What's left that grows with n is only the
attention read over the cache, which is tiny next to the weight matrices at these lengths.

### What it costs: memory

Every stored token keeps a k and a v vector in **every layer**:

```
bytes per token = 2 (k and v) × 28 layers × 8 kv-heads × 128 dims × 2 bytes (fp16)
                = 114,688 bytes ≈ 112 KB per token
```

The cache trades **memory for compute**: 2,112 tokens cost 231 MB of GPU memory and save ~500,000 token-computations.

## 3. Implementation walkthrough

We still use HF's **weights and simple layers** (Linear, RMSNorm, MLP), but we write the forward pass ourselves
(`forward()` in `qwen3_with_cache.py`), because we need control over attention:

```python
h = embed(input_ids)                         # only the NEW tokens: P during prefill, 1 during decode
for layer in layers:
    h = h + attention(norm1(h), ..., cache)  # ← our code
    h = h + mlp(norm2(h))                    # ← HF's module
logits = lm_head(norm(h[:, -1:]))            # ← only the last position (Lesson 1 computed all of them)
```

Inside `attention()`:
1. Project the new tokens to q, k, v. Qwen3 has 16 query heads but only 8 key/value heads (*grouped-query attention*,
   GQA: two query heads share one kv head, which halves the cache size).
2. Apply rotary position embeddings (RoPE): rotate q and k by an angle based on each token's position. That's why we
   pass `positions = cache.length ... cache.length + T`. The new token must know it sits at position n, not 0.
3. **Write** the new k, v into `cache.k[layer, n:n+T]`, then **read** `cache.k[layer, :n+T]`.
4. `scaled_dot_product_attention`. Prefill uses a causal mask (token i can't see later tokens). Decode needs none: the single
   new token is allowed to see everything before it.

The `KVCache` reserves `prompt_len + max_new_tokens` slots up front, in one contiguous block per request.
That's simple, but wasteful, which is the subject of Lesson 4.

**Tests (3/3 pass):** our prefill logits match HF's within 1e-3 (fp32), and greedy tokens are identical across
cached, naive and HF `generate()`. A cache must change only the speed, never the output.

## 4. Results

Tesla T4, fp16, Qwen3-0.6B.

### A. Time per token as the text grows (12-token prompt, 1,024 new tokens)

![growth](results/exp_a_growth.png)

| | naive | KV cache |
|---|---:|---:|
| first 64 steps (median) | 35.8 ms | 30.2 ms |
| last 64 steps (median) | **95.8 ms** | **30.4 ms** |
| total time | 58.1 s | **31.1 s (1.87x faster)** |
| tokens pushed through the model | 536,064 | **1,035** (= 12 + 1,023) |

- With the cache, the line is **flat**: token 1,000 costs the same as token 10.
- The 1.87x total speedup **grows with length**. At 2,048 tokens it's 7x per token (see B). The redundant work
  falls from 518x to **zero**: every token goes through the model exactly once.
- Even the first steps are faster (35.8 → 30.2 ms), because we no longer build a full [seq_len × 151,936] logits matrix.

### B. Prompt-length sweep (64 new tokens)

![sweep](results/exp_b_prompt_sweep.png)

| prompt | method | TTFT | decode | decode speed | peak GPU memory | KV cache |
|---:|---|---:|---:|---:|---:|---:|
| 16 | naive | 63.1 ms* | 36.8 ms | 27.1 tok/s | 1,168 MB | – |
| 16 | **cache** | 31.5 ms | 30.7 ms | **32.6 tok/s** | 1,154 MB | 9 MB |
| 256 | naive | 39.1 ms | 37.9 ms | 26.4 tok/s | 1,238 MB | – |
| 256 | **cache** | 34.1 ms | 30.9 ms | **32.4 tok/s** | 1,188 MB | 35 MB |
| 1,024 | naive | 87.9 ms | 101.5 ms | 9.8 tok/s | 1,463 MB | – |
| 1,024 | **cache** | 87.1 ms | 31.0 ms | **32.2 tok/s** | 1,294 MB | 119 MB |
| 2,048 | naive | 196.6 ms | 218.1 ms | 4.6 tok/s | 1,761 MB | – |
| 2,048 | **cache** | 193.0 ms | 31.0 ms | **32.2 tok/s (7.0x)** | 1,434 MB | 231 MB |

\* The first naive run pays a one-time GPU warm-up for HF's code path (only our cached path was warmed up). Ignore it.

What to notice:
- **Decode speed no longer depends on the prompt length:** 32.2–32.6 tok/s from 16 to 2,048 tokens.
- **TTFT doesn't change** (196.6 vs 193.0 ms at 2,048). Prefill must still read the whole prompt once; the cache can only save work *after* that.
- **Peak memory is *lower* with the cache**, despite holding 231 MB of keys and values. Naive built a full logits matrix,
  2,112 × 151,936 values (~640 MB in fp16), at every step. Computing logits only for the last token saves more than the cache costs.
- **The cache grows with every token:** 112 KB × tokens. One 2K-token request = 231 MB. Fine for one request, but a server
  holding hundreds of requests at once needs gigabytes, and how we reserve that memory becomes the main problem.

### Still not free: ~31 ms per decode step

Lesson 2 measured the GPU's actual work for a 1-token pass at ~12 ms. The rest of the ~31 ms is **Python launching
hundreds of small kernels** while the GPU waits (our host has only 2 slow CPU cores). The cache removed the
*redundant math*; it can't remove *overhead*. Two lessons attack that later: **batching** (Phase 3) makes each launch do
work for many requests, and **CUDA graphs** (optional Lesson 18) replays all the launches in one go.

## 5. Remaining drawbacks → Lesson 4

`KVCache(model, max_len=prompt_len + max_new_tokens)` **reserves memory for the worst case, up front**:

- A request with `max_new_tokens=1024` that stops after 20 tokens (it hit an end-of-sequence token) still holds 1,024 slots, ~112 MB, for its whole life.
- Every request needs **one contiguous block**. With many requests starting and finishing, free memory breaks into gaps
  that may be too small for the next request, even when the total free memory would be enough.

Lesson 4 measures this waste: **reserved vs actually used** KV memory, and internal vs external fragmentation, under a realistic workload.
