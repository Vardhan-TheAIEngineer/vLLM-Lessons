#!/usr/bin/env bash
# Lesson 3: tests, then the two experiments. Results go to lessons/03_kv_cache/results/
set -e
cd "$(dirname "$0")"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error

uv run pytest -q test_lesson03.py
echo; echo "=== Experiment A: time per token as the text grows, naive vs KV cache"
uv run python exp_a_growth.py
echo; echo "=== Experiment B: prompt-length sweep, naive vs KV cache"
uv run python exp_b_prompt_sweep.py
