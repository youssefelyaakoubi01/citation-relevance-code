#!/usr/bin/env bash
# Phase 8b, every step in sequence; each step stops the chain if it fails. The conditional steps decide by
# themselves, from han/diagnostics.json, whether they train anything (validation only).
set -euo pipefail
cd "$(dirname "$0")/.."
for step in diag-stats diag-nearest-build diag-zero diag-loops diag-hp diag-second diag-nearest; do
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') étape ${step}"
  uv run python -m citation_relevance.models.han "${step}"
done
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') chaîne terminée"
