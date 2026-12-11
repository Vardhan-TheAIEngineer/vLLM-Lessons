# mini-vllm

A mini vLLM-style inference engine built from scratch, one lesson at a time.
Reference architecture: [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (read for reference, not copied).

## Status

Hardware: **Tesla T4** (15 GB, compute capability 7.5, fp16; no flash-attn 2 support) on a 2-core Xeon host,
torch 2.14.1+cu130, Triton 3.8. Model: Qwen3-0.6B.

## Layout

Each lesson is a self-contained folder you can re-run and re-validate at any time:

```
lessons/NN_name/
  README.md        concept, diagrams, walkthrough, results with numbers, drawbacks -> next lesson
  *.py             the code for this lesson (a frozen snapshot: later lessons never edit it)
  test_*.py        sanity tests (e.g. output == HF generate)
  run.sh           tests + benchmark;  --quick for a smoke test
  results/         raw JSONL metrics, summaries, report JSON, plots (committed, so re-runs can be diffed)
common/            model loading, sampling, workloads, plotting (kept backward compatible)
observability/     MetricsCollector (JSONL) + system stats; live dashboard from Lesson 2
engine/            the evolving engine: current best version of everything
scripts/           test_all.sh (re-validate every lesson), sync_gpu.ps1 (laptop <-> GPU box)
```

```bash
bash lessons/01_single_request/run.sh   # run one lesson
bash scripts/test_all.sh                # re-validate all lessons' tests
uv run streamlit run ui/app.py          # playground: type prompts, see live metrics, browse saved runs
                                        # view from laptop: ssh -L 8501:localhost:8501 kk_user@<gpu-ip> -> http://localhost:8501
```

## Setup

```bash
uv sync        # creates .venv from uv.lock (exact pinned versions)
```

`pyproject.toml` points torch at the **cu130** wheel index (NVIDIA driver 580). On a different machine, change the
`[[tool.uv.index]]` URL to match `nvidia-smi`'s CUDA version, then:

```bash
uv lock --upgrade-package torch && uv sync
uv export --no-hashes --format requirements-txt -o requirements.txt
```

## Reference: CPU laptop numbers (not a lesson result)

Intel laptop CPU, 4 torch threads, Qwen3-0.6B fp32, one full forward pass with no cache:

| seq len | 16 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| ms | 364 | 615 | 979 | 1391 | 3221 | 8265 |

## Roadmap

- [x] [01 Single request generation (no cache)](lessons/01_single_request/README.md): each token re-processes the whole sequence; 35 → 202 ms/token over 2,000 tokens, 1,005x redundant work
- [x] [02 Prefill vs decode](lessons/02_prefill_decode/README.md): prefill runs at ~10k tok/s (compute-bound), decode at 4.6 tok/s; a 1-token pass is memory/overhead-bound (GPU idle 65%)
- [x] [03 KV cache](lessons/03_kv_cache/README.md): store each token's keys/values once; decode flat at ~31 ms/token at any length (7x faster at 2K tokens), costs 112 KB of GPU memory per token
- [x] [04 Wasted KV cache](lessons/04_kv_waste/README.md): reserving prompt+max_tokens up front wastes 69% (internal); in a shared pool only 21% of reserved memory is used, 36/150 requests blocked by fragmentation
- [ ] 05 PagedAttention idea
- [ ] 06 Block & BlockManager
- [ ] 07 Slot mapping
- [ ] 08 Paged (flash) attention
- [ ] 09 Sizing the KV cache from GPU memory
- [ ] 10 Why batch
- [ ] 11 Static batching and its problems
- [ ] 12 Packed / varlen batching
- [ ] 13 Continuous batching
- [ ] 14 The scheduler
- [ ] 15 Preemption
- [ ] 16 Where the speedup comes from
- [ ] 17 Prefix caching
- [ ] 18 Advanced (optional): CUDA graphs, TP, torch.compile, chunked prefill, speculative decoding
