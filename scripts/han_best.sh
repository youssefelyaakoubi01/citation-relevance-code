#!/usr/bin/env bash
# Closure of phase 9: complete the best HAN (han.best) to every seed, then regenerate the report of the phase.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') étape best"
uv run python -m citation_relevance.models.han best
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') rapport"
uv run python -m citation_relevance.eval.report_genetic
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') terminé"
