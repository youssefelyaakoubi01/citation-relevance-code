#!/usr/bin/env bash
# Phase 8, every GPU step in sequence; each step stops the chain if it fails.
set -euo pipefail
cd "$(dirname "$0")/.."
for step in search depths complete pp; do
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') étape ${step}"
  uv run python -m citation_relevance.models.han "${step}"
done
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') chaîne terminée"
