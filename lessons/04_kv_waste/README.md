# Lesson 4: Wasted KV cache

> **Main idea:** the KV cache's *size* isn't the main problem. *How we reserve it* is.
> Reserving `prompt + max_tokens` slots up front, as one contiguous block per request, wastes most of the memory
> in two ways: **internal waste** (reserved but never used) and **external fragmentation** (free, but in gaps too small to use).
> Wasted memory means fewer requests can run at once.

## Run it

```bash
cd ~/mini-vllm && export PATH=$HOME/.local/bin:$PATH
bash lessons/04_kv_waste/run.sh     # tests + Experiment A (GPU, ~4 min) + Experiment B (CPU, ~1 s)
uv run streamlit run ui/app.py      # playground now shows "KV reserved / used / wasted" after each run
```

| File | What it does |
|---|---|
| `exp_a_real_requests.py` | 30 real chat questions, each stops by itself at end-of-sequence. Reserved vs used KV slots |
| `contiguous_pool.py` | **The lesson.** A ~40-line allocator: one strip of slots, each request needs one contiguous block, freed blocks merge |
| `exp_b_pool_replay.py` | Replays the real answer lengths as 150 requests sharing a 1.75 GB pool: reserve-max vs reserve-exact |
| `test_lesson04.py` | Allocator tests, including one where 80 slots are free but a request for 50 can't start |
| `qwen3_with_cache.py` | Same as Lesson 3 (copied so this lesson runs on its own) |

## 1. The problem from Lesson 3

Lesson 3's cache did this for every request:

```python
cache = KVCache(model, max_len=len(prompt_ids) + max_new_tokens)   # reserve the worst case, up front
```

At 112 KB per slot, a request with a 20-token prompt and `max_tokens=768` reserves **86 MB** the moment it starts,
whether it ends up writing 10 tokens or 768. With one request that's fine. A server runs many at once from one fixed GPU memory budget.

## 2. The concept

```
One shared pool of KV memory (each cell = one token slot):

   ┌─────────── request A reserved 787 ───────────┐┌─ B reserved 790 ─┐
   │■■■■■■□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□││■■■■■■■■■■■■■■□□□□│ free gap │ C ... │ free gap │
     ▲ used    ▲ reserved but never written                                    ▲ free, but maybe too small
       INTERNAL WASTE (inside a reservation)                                    EXTERNAL FRAGMENTATION (between them)
```

- **Internal waste:** we must reserve for the *maximum* answer length, because nobody knows the real length until the model
  emits its end-of-sequence token. Most answers are much shorter.
- **External fragmentation:** requests finish in random order and leave **gaps** of random sizes. A new request needs
  *one gap big enough for its whole reservation*. Total free memory can be large while every single gap is too small.
- **Even a perfect guess wastes:** if we magically knew the exact final length, we'd still reserve all of it at the start
  and fill it one token at a time. Halfway through, half of it is empty.

## 3. Implementation walkthrough

**Experiment A** (`exp_a_real_requests.py`) formats each question with the chat template (thinking mode off), generates
greedily with Lesson 3's KV cache until the model emits an end-of-sequence token (max 768), and records
`reserved = prompt + 768` vs `used = prompt + generated`.

**`ContiguousPool`** (`contiguous_pool.py`) keeps a sorted list of free gaps, `(start, length)`:
- `allocate(n)`: **first fit**, the first gap with `length >= n`. Take `n` slots from its front.
- `free(start, n)`: put the slots back and merge with neighbouring gaps.

**Experiment B** (`exp_b_pool_replay.py`): our engine still runs one request at a time (batching is Phase 3), so we
**replay** Experiment A's *real* numbers (prompt length, answer length, measured 31 ms/token) as if a server ran them together:
- **Pool:** 16,384 slots = 1.75 GB.
- **Arrivals:** 150 requests, randomly timed at about 3 per second (a Poisson process).
- **Limits:** each client asks for `max_tokens` = 256, 512, 1,024 or 2,048. A request's answer is `min(real length, max_tokens)`.
- **Queue:** first come, first served. If the request at the front doesn't fit, it waits, and so does everyone behind it.
- **Two policies:**
  - **`reserve_max`:** reserve `prompt + max_tokens` (what Lesson 3 does).
  - **`exact`:** reserve `prompt + real length`. Impossible in reality; it's the best case, for comparison.

It's a *memory* simulation: it assumes each request keeps the one-at-a-time speed from Experiment A.

## 4. Results

### A. 30 real requests: reserved vs used

![reserved vs used](results/exp_a_real_requests.png)

| | |
|---|---:|
| KV cache reserved (30 requests) | **2,593 MB** |
| KV cache actually used | **796 MB** |
| **Internal waste** | **69%** |
| Answer length | 9 to 768 tokens (avg 220) |
| Answers under 100 tokens | 16 of 30 |
| Requests that hit the 768 limit | 1 |

Short factual questions waste the most: "What is the capital of France?" used **29 of 787** slots (96% wasted).
Only the long essays (World War I, the Japan travel guide) came close to the limit. Answer length varies by **85x**, so any
fixed reservation is either far too big for most requests or too small for some.

### B. Many requests sharing a 1.75 GB pool

![memory timeline](results/exp_b_memory_timeline.png)
![running and waiting](results/exp_b_running_waiting.png)

| | reserve_max (Lesson 3) | exact (impossible best case) |
|---|---:|---:|
| reserved memory that's actually used | **21%** | 53% |
| average requests running at once | 10.5 | 12.3 |
| average wait before starting | **4.4 s** | 0.03 s |
| p95 wait before starting | **10.9 s** | 0.05 s |
| time to finish all 150 requests | 84.3 s | 72.1 s |
| external fragmentation (while requests wait) | **59%** | 0% |
| requests blocked although enough memory was free | **36 of 150** | 0 |

- With `reserve_max`, the pool looks **full** (blue area near the top) while only ~21% of it holds real keys and values
  (green line). Requests queue for up to 11 s **waiting for memory that's mostly empty**. That wait shows up directly
  in time-to-first-token.
- **36 requests were blocked by fragmentation:** enough slots were free in total, just not in one piece. On average,
  **59% of the free memory sat in gaps too small** for the next request.
- Even `exact` uses only 53% of what it reserves, because it reserves the final size at the start and fills it gradually.
  The only way past that is to **stop reserving ahead and hand out memory as tokens are actually produced**.

### What fragmentation looks like

![fragmentation snapshot](results/exp_b_fragmentation_snapshot.png)

At t = 31.1 s, **6,679 slots are free** (more than 3 requests' worth), but they're split into gaps.
The next request needs 2,065 in one piece and the largest gap is 1,614, so it waits, and everyone behind it waits too.

## 5. Remaining drawbacks → Lesson 5

Both problems come from one rule: **each request's KV cache must be a single contiguous block, sized up front.**

What if we:
1. Cut the pool into small fixed-size **blocks** (say 16 tokens each),
2. Give a request a new block **only when its current one is full** (no guessing the answer length), and
3. Let a request's blocks sit **anywhere** in the pool, and keep a small table that says which blocks belong to it, in order?

Then internal waste is at most 15 slots per request (the unfilled part of its last block), and external fragmentation
disappears: any free block is as good as any other. That's the idea behind **PagedAttention**, the same trick operating systems
use for virtual memory. Lesson 5.
