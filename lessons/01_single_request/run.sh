#!/usr/bin/env bash
# Lesson 1: run sanity tests, then the benchmark. Results land in ./results/
# Usage: bash lessons/01_single_request/run.sh [--quick]
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
uv run pytest -q lessons/01_single_request/test_lesson01.py
uv run python lessons/01_single_request/run_lesson.py "$@"
