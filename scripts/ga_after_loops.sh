#!/usr/bin/env bash
# Phase 9 without anyone watching: wait for the full HAN with self-loops (make han-loops-bg) to end, then run the
# genetic algorithm chain and the report. Stops if the first step failed. The chain reads han/reference.json for the
# reference HAN; the self-loops are a gene of the genetic algorithm, not a setting taken from that step.
set -euo pipefail
cd "$(dirname "$0")/.."
until [ -f logs/han_loops.status ]; do sleep 30; done
status="$(cat logs/han_loops.status)"
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') han_loops terminé, code ${status}"
[ "${status}" = "0" ] || { echo "han_loops a échoué : chaîne non lancée"; exit 1; }
scripts/ga_all.sh
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') rapport"
uv run python -m citation_relevance.eval.report_genetic
