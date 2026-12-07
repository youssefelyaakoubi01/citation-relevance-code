#!/usr/bin/env bash
# Phase 11, control 5 (asked after the first controls had been read): the retained GAT with a classifier that reads the
# cited work alone, one sampled subgraph per edge to classify, seeded from the cited work, from which the citing
# article is removed at every hop. Same hyper-parameters, seeds 0 to 2; trained seeds are kept. Then the report.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') $*"; }
gat() { uv run python -m citation_relevance.models.gat "$@"; }

step "contrôle 5 : travail cité seul, l'article citant retiré de son sous-graphe (3 graines)"
gat control --extra cited_nociting
step "contrôle 5 : part des arêtes dont le citant avait été échantillonné"
gat control-reach --extra cited_nociting
step "rapport"
uv run python -m citation_relevance.eval.report_controls
step "terminé"
