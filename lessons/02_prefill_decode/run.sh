#!/usr/bin/env bash
# Lesson 2: test, then the three experiments. Results go to lessons/02_prefill_decode/results/
set -e
cd "$(dirname "$0")"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error

uv run pytest -q test_lesson02.py
echo; echo "=== Experiment A: cost of one forward pass vs number of tokens"
uv run python exp_a_forward_cost.py
echo; echo "=== Experiment B: one matrix multiply, memory-bound vs compute-bound"
uv run python exp_b_matmul.py
echo; echo "=== Experiment C: prefill vs decode in the generation loop"
uv run python exp_c_phases.py
