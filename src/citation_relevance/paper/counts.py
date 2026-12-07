"""Citing papers of each split -> ``<scores_dir>/paper/data_counts.json``.

    uv run python -m citation_relevance.paper.counts        (make paper-counts, detached)

Two numbers of citing papers exist for a split: those with at least one labelled edge (the papers the bootstrap
draws) and those with at least one edge in the main set (the papers that are evaluated). The summaries of the
phases only hold the first one, and the second one for the test split; Section 3 of the article gives both for
every split. Nothing is trained or resampled: three columns of the feature file are read.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.features.edge_features import MAIN_SET
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("paper.counts")

SPLITS = ("train", "val", "test")
FEATURE_FILE = "edge_features.parquet"


def citing_papers(edges: pd.DataFrame) -> dict[str, dict[str, int]]:
    """By split: citing papers with a labelled edge, and with an edge of the main set. ``edges`` has one row per
    labelled edge and the columns ``citing_id``, ``split`` and ``in_main_set``."""
    out = {}
    for split in SPLITS:
        rows = edges[edges["split"] == split]
        labelled = rows["citing_id"].nunique()
        kept = rows.loc[rows[MAIN_SET].astype(bool), "citing_id"].nunique()
        out[split] = {"labelled": int(labelled), "main_set": int(kept), "without_main_set_edge": int(labelled - kept)}
    return out


def counts(cfg: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / cfg["features"]["out_dir"] / FEATURE_FILE
    edges = pq.read_table(path, columns=["citing_id", "split", MAIN_SET]).to_pandas()
    found = citing_papers(edges)
    for split, values in found.items():
        logger.info("%s: %d citing papers with a labelled edge, %d with an edge of the main set", split,
                    values["labelled"], values["main_set"])
    return {"generated": now(), "source": str(path.relative_to(ROOT)), "edges": len(edges), "citing_papers": found}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    path = ROOT / cfg["evaluation"]["scores_dir"] / cfg["paper"]["counts"]["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, counts(cfg))
    logger.info("written: %s", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
