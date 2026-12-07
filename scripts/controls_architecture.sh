#!/usr/bin/env bash
# Phase 11, control 6 (asked after the coherence review of the article, the test split having been read): the
# decomposition at equal architecture. The network with zero hops without the structure counts (five seeds), and the
# network with zero hops completed to the same seeds (its earlier seeds are kept as they are). Same code and same
# hyper-parameters as the retained GAT; no search, no selection. Then the report.
# The score files of every other model must stay as they were: their checksums are compared before and after.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') $*"; }
scores="data/processed/pilot_scores"
before="logs/controls_architecture_before.sha256"

# Scores of the seeds that the completed model already has, as one checksum (rows sorted, so that only values count)
earlier_seeds() {
    uv run python - "$scores/gat_0.parquet" <<'EOF'
import hashlib
import sys

import pyarrow.parquet as pq

frame = pq.read_table(sys.argv[1]).to_pandas()
frame = frame[frame.seed <= 2].sort_values(["seed", "split", "edge_row"])
digest = hashlib.sha256()
for name in ("seed", "split", "edge_row", "score"):
    digest.update(frame[name].to_numpy().tobytes() if name != "split" else "".join(frame[name]).encode())
print(digest.hexdigest(), len(frame))
EOF
}

step "contrôle 6 : annoncé 15 minutes attendues, 30 au pire, rapport compris"
step "sommes de contrôle des fichiers de scores avant le lancement"
sha256sum "$scores"/*.parquet "$scores"/*.json > "$before"
kept_before="$(earlier_seeds)"
echo "graines 0 à 2 de gat_0 : $kept_before"

step "contrôle 6 : zéro saut sans les comptages (5 graines), puis zéro saut complété à 5 graines"
uv run python -m citation_relevance.models.gat control-architecture

step "les fichiers de scores des autres modèles sont inchangés"
grep -v -e "/gat_0\.parquet$" -e "/gat_0\.json$" "$before" | sha256sum --check --quiet
kept_after="$(earlier_seeds)"
echo "graines 0 à 2 de gat_0 : $kept_after"
[ "$kept_before" = "$kept_after" ] || { echo "les graines 0 à 2 de gat_0 ont changé" >&2; exit 1; }

step "rapport"
uv run python -m citation_relevance.eval.report_controls
step "terminé"
