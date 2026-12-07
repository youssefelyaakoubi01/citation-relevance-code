#!/usr/bin/env bash
# Phase 9, every step in sequence; each step stops the chain if it fails. The first step measures the duration and
# stops the chain when the worst case exceeds ga.max_hours. Search steps read the validation split only; the last
# step trains the retained configurations at the retained depth and scores val and test.
set -euo pipefail
cd "$(dirname "$0")/.."
for step in estimate enumerate evolve random finalists retrain; do
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') étape ${step}"
  uv run python -m citation_relevance.ga.search "${step}"
done
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') chaîne terminée"
