#!/usr/bin/env bash
# Phase 11: the control experiments asked by the cold review of the article, then their report.
# Same data, same seeds, hyper-parameters of the retained models; no search, no selection.
# Order: every control on its first three seeds, a first report, then the last two seeds of the GAT without the
# structure counts and the final report. A run that stopped can be launched again: trained seeds are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') $*"; }
gat() { uv run python -m citation_relevance.models.gat "$@"; }

step "contrôle 1 : Embedding MLP sans les comptages de structure (5 graines)"
uv run python -m citation_relevance.models.mlp train --only mlp_embeddings_6
step "contrôle 2 : GAT sans les comptages de structure (graines 0 à 2)"
gat control --extra nocounts --seeds 3
step "contrôle 3 : classifieur lisant le seul travail cité (3 graines)"
gat control --extra cited
step "contrôle 3 : classifieur lisant le seul article citant (3 graines)"
gat control --extra citing
step "contrôle 3 : travail cité seul, sans l'arête à classer (3 graines)"
gat control --extra cited_noedge
step "contrôle 3 : part des arêtes dont le cité reçoit le message de son citant"
gat control-reach
step "rapport intermédiaire (tous les contrôles à 3 graines)"
uv run python -m citation_relevance.eval.report_controls
step "contrôle 2 : graines 3 et 4"
gat control --extra nocounts
step "contrôle 5 : travail cité seul, l'article citant retiré de son sous-graphe (3 graines)"
gat control --extra cited_nociting
step "contrôle 5 : part des arêtes dont le citant avait été échantillonné"
gat control-reach --extra cited_nociting
step "rapport"
uv run python -m citation_relevance.eval.report_controls
step "terminé"
