# mini-vllm

A mini vLLM-style inference engine built from scratch, one lesson at a time.
Reference architecture: [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (read for reference, not copied).

## Status

Scaffold only: `common/` (device/timing, model loading, sampling, workloads, plotting) and
`observability/` (JSONL `MetricsCollector` + system snapshots). Lessons start on the GPU box.

## Setup

```bash
uv sync        # creates .venv from uv.lock (exact pinned versions)
```

`pyproject.toml` currently points torch at the **CPU** wheel index (it was scaffolded on a
CPU-only laptop). On a CUDA machine, change the `[[tool.uv.index]]` URL to match the driver's CUDA
version (e.g. `https://download.pytorch.org/whl/cu128`), then:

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

- [ ] 01 Single request generation (no cache)
- [ ] 02 Prefill vs decode
- [ ] 03 KV cache
- [ ] 04 Wasted KV cache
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
