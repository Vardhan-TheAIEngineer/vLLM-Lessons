#!/usr/bin/env bash
# Lesson 4: tests, then the two experiments. Results go to lessons/04_kv_waste/results/
set -e
cd "$(dirname "$0")"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error

uv run pytest -q test_lesson04.py
echo; echo "=== Experiment A: 30 real requests, reserved vs used KV cache (GPU, ~4 min)"
uv run python exp_a_real_requests.py
echo; echo "=== Experiment B: replay them through a shared contiguous pool (CPU, instant)"
uv run python exp_b_pool_replay.py
