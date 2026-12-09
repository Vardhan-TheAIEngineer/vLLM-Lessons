#!/usr/bin/env bash
# Re-validate every completed lesson: runs each lesson's sanity tests (not the benchmarks).
# Use after changing common/ or observability/ to make sure old lessons still work.
# Usage: bash scripts/test_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
for t in lessons/*/test_*.py engine/test_*.py; do
  echo "=== $t"
  uv run pytest -q "$t"
done
