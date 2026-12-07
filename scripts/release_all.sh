#!/usr/bin/env bash
# Phase R14: the whole deployment of the release, without watching. Clean export of the code and of the data, its
# checks (forbidden paths, secrets, tests and linter inside the export), the archives, then the Zenodo draft: token,
# creation of the draft (or the recorded one), metadata, reserved DOI, upload of the archives.
# Nothing is published: the publish action is not in the code, and the author publishes the draft by hand.
# The chain stops at the first step that fails; no file is sent unless every check of the export has passed.
# It can be run again: the recorded draft is taken again and a file already there with the same checksum stays.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S UTC') $*"; }

step "jeton Zenodo"
uv run python -m citation_relevance.release.zenodo token

step "export propre : copie, chemins interdits, secrets, manifeste"
uv run python -m citation_relevance.release.export build

step "tests et ruff dans le dossier exporté"
uv run python -m citation_relevance.release.export check

step "archives"
uv run python -m citation_relevance.release.export archive

step "brouillon Zenodo : création ou reprise, métadonnées, DOI réservé"
uv run python -m citation_relevance.release.zenodo draft

step "chargement des archives dans le brouillon (jamais publié)"
uv run python -m citation_relevance.release.zenodo upload

step "terminé : le brouillon attend la relecture de l'auteur"
