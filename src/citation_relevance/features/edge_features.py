"""Features of every labeled edge, and their normalization fitted on the train split.

One row per edge of ``edges_labeled``:

==============================  ==================================================================
``cosine_similarity``           cosine between the SPECTER2 embeddings of the citing and cited papers
``year_gap``                    publication year of the citing paper minus that of the cited one
``cited_citation_percentile``   citation percentile rank of the cited paper within its publication year
``topic_jaccard``               Jaccard index of the topic sets of the two papers
``shares_author``               at least one author in common
``same_source``                 same source (journal, conference, repository)
``bibliographic_coupling``      number of references shared by the citing and the cited paper
``co_citation``                 number of papers that cite both the citing and the cited paper
``n_references_citing``         number of other references of the article that cite the cited paper
``cocitation_with_references``  number of third papers that cite the cited paper and at least one
                                other reference of the article
``cited_in_degree``             number of other papers that cite the cited paper (eleventh feature,
                                added in phase 6 as a diagnostic)
==============================  ==================================================================

The structural features and ``cited_in_degree`` only use the edges of the observed graph that are visible at the split
of the citing article: train edges for a train article, train and val edges for a val article, every
edge for a test article. References set aside in phase 3 are not in the observed graph at all, and
injected negatives are in it like real references: the presence of an edge says nothing of its label.
No feature uses the raw ``cited_by_count``.

``in_main_set`` marks the edges that are supervised and evaluated from phase 6 on (``main_set``):

* a real reference is in it when its cited paper has at least one other visible citer
  (``cited_in_degree`` > 0);
* an injected negative is in it when its cited paper has at least one other visible citer **and** the
  cited paper of the reference it replaces (``held_out_references``) had one too, in the same view.

A negative and the reference it replaces are a matched pair: when the filter drops one, it drops the
other, so the matching of phase 3 (citation rank, year) still holds inside the main set. The rule
removes a sampling artifact of the pilot: a cited work is in the tables only because a corpus article
cites it, so "no other citer" would otherwise give away a real reference. ``in_main_set`` is never a
feature: it only selects the supervised edges, and the controls of phase 3 check that it creates no
clue of the label. Edges outside the main set stay in the graph, unlabeled, and still get a score.

Normalization: ``log1p`` for the counts and the year gap, then mean and standard deviation fitted on
the train rows only; booleans stay 0/1.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

from citation_relevance.data.extract import write_json_atomic
from citation_relevance.data.labels import NO_YEAR, Papers, class_edges, load_papers, shares_author
from citation_relevance.features.embeddings import load_embeddings
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("edge_features")

TEXT = ["cosine_similarity"]
STRUCTURE = ["bibliographic_coupling", "co_citation", "n_references_citing", "cocitation_with_references"]
METADATA = ["year_gap", "cited_citation_percentile", "topic_jaccard", "shares_author", "same_source"]
FEATURES = [*TEXT, *METADATA, *STRUCTURE]                # the ten features of phase 4
EXTRA_FEATURES = ["cited_in_degree"]                     # added in phase 6
FEATURES_11 = [*FEATURES, *EXTRA_FEATURES]
LOG_FEATURES = ["year_gap", *STRUCTURE, *EXTRA_FEATURES]
BOOLEAN_FEATURES = ["shares_author", "same_source"]
KEYS = ["citing_id", "cited_id", "label", "neg_type", "thematic_category", "split"]
MAIN_SET = "in_main_set"
MAIN_SET_RULE = "pair"     # a negative is kept or dropped with the reference it replaces; saved with every score file
CHUNK = 100_000


# ====================================================================== graph snapshots
def snapshots(citing: np.ndarray, cited: np.ndarray, visible_from: np.ndarray, splits: list[str],
              n: int) -> dict[str, sparse.csr_matrix]:
    """Adjacency (citing rows, cited columns) of the edges visible at each split; splits are cumulative."""
    out, visible = {}, np.zeros(len(citing), dtype=bool)
    for split in splits:
        visible |= visible_from == split
        out[split] = sparse.csr_matrix((np.ones(int(visible.sum()), dtype=np.int32), (citing[visible], cited[visible])),
                                       shape=(n, n))
    return out


def rowwise_dot(x: sparse.csr_matrix, rows_x: np.ndarray, y: sparse.csr_matrix, rows_y: np.ndarray) -> np.ndarray:
    """``x[rows_x[i]] . y[rows_y[i]]`` for every i, in chunks."""
    out = np.zeros(len(rows_x), dtype=np.int64)
    for start in range(0, len(rows_x), CHUNK):
        part = slice(start, start + CHUNK)
        out[part] = np.asarray(x[rows_x[part]].multiply(y[rows_y[part]]).sum(axis=1)).ravel()
    return out


def cocitation_with_references(adjacency: sparse.csr_matrix, reverse: sparse.csr_matrix, a: np.ndarray,
                               c: np.ndarray) -> np.ndarray:
    """For each edge (a, c): papers other than a that cite c and at least one other reference of a."""
    out = np.zeros(len(a), dtype=np.int64)
    marked = np.zeros(adjacency.shape[0], dtype=bool)
    order = np.argsort(a, kind="stable")
    bounds = np.flatnonzero(np.diff(a[order], prepend=-1, append=-1))
    for b in range(len(bounds) - 1):
        rows = order[bounds[b]:bounds[b + 1]]
        article = int(a[rows[0]])
        references = adjacency.indices[adjacency.indptr[article]:adjacency.indptr[article + 1]]
        if len(references) < 2:
            continue
        citers = np.concatenate([reverse.indices[reverse.indptr[r]:reverse.indptr[r + 1]] for r in references])
        papers, n_cited = np.unique(citers, return_counts=True)
        # a paper that cites c and one other reference of the article cites at least two of its references
        several = papers[(n_cited >= 2) & (papers != article)]
        marked[several] = True
        for row in rows:
            cited = int(c[row])
            out[row] = int(marked[reverse.indices[reverse.indptr[cited]:reverse.indptr[cited + 1]]].sum())
        marked[several] = False
    return out


def cited_in_degree(adjacency: sparse.csr_matrix, reverse: sparse.csr_matrix, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Papers other than ``a`` that cite ``c``: the in-degree of ``c``, minus the edge a -> c when it is in the graph."""
    own = np.concatenate([np.asarray(adjacency[a[i:i + CHUNK], c[i:i + CHUNK]]).ravel() for i in range(0, len(a), CHUNK)]) \
        if len(a) else np.zeros(0)
    return np.diff(reverse.indptr)[c] - (own > 0)


def main_set(p: Papers, labeled: pd.DataFrame, held_out: pd.DataFrame, views: dict[str, sparse.csr_matrix],
             in_degree: np.ndarray) -> np.ndarray:
    """Which labeled edges are supervised and evaluated (see the module docstring).

    ``in_degree`` is ``cited_in_degree`` of every labeled edge. For a negative, the reference it replaces is
    looked up in ``held_out`` (``citing_id``, ``replaced_by``); that reference is not in the graph, so the
    in-degree of its cited paper in the view of the article is its number of other visible citers.
    """
    pairs = held_out[["citing_id", "replaced_by", "cited_id"]].rename(columns={"cited_id": "replaced_id",
                                                                               "replaced_by": "cited_id"})
    merged = labeled[["citing_id", "cited_id", "label", "split"]].reset_index(drop=True).merge(
        pairs, on=["citing_id", "cited_id"], how="left", validate="many_to_one")
    negative = (merged.label == 0).to_numpy()
    if merged.replaced_id[negative].isna().any():
        raise SystemExit("un négatif injecté n'a pas de référence remplacée dans held_out_references")
    replaced_cited = np.ones(len(merged), dtype=bool)
    for split, adjacency in views.items():
        rows = np.flatnonzero(negative & (merged.split == split).to_numpy())
        if len(rows):
            a, r = p.index_of(merged.citing_id.iloc[rows]), p.index_of(merged.replaced_id.iloc[rows])
            replaced_cited[rows] = cited_in_degree(adjacency, adjacency.T.tocsr(), a, r) > 0
    return (np.asarray(in_degree) > 0) & replaced_cited


def main_set_summary(features: pd.DataFrame) -> dict[str, dict]:
    """Per split and thematic category: what the main set keeps, and which condition drops the negatives."""
    out: dict[str, dict] = {}
    cited = features.cited_in_degree > 0
    for (split, category), part in features.groupby(["split", "thematic_category"]):
        positive, has_citer, kept = part.label == 1, cited[part.index], part[MAIN_SET]
        out.setdefault(split, {})[category] = {
            "positives": int(positive.sum()), "positives_kept": int((positive & kept).sum()),
            "negatives": int((~positive).sum()), "negatives_kept": int((~positive & kept).sum()),
            "negatives_dropped_own_cited_without_other_citer": int((~positive & ~has_citer).sum()),
            "negatives_dropped_replaced_cited_without_other_citer": int((~positive & has_citer & ~kept).sum())}
    return out


def structural_features(adjacency: sparse.csr_matrix, a: np.ndarray, c: np.ndarray) -> pd.DataFrame:
    """The structural features of the edges (a, c) on one snapshot of the graph, and ``cited_in_degree``."""
    reverse = adjacency.T.tocsr()
    return pd.DataFrame({
        "cited_in_degree": cited_in_degree(adjacency, reverse, a, c),
        "bibliographic_coupling": rowwise_dot(adjacency, a, adjacency, c),
        "co_citation": rowwise_dot(reverse, a, reverse, c),
        "n_references_citing": rowwise_dot(adjacency, a, reverse, c),
        "cocitation_with_references": cocitation_with_references(adjacency, reverse, a, c),
    })


# ====================================================================== other features
def cosine_similarity(vectors: np.ndarray, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    out = np.zeros(len(a), dtype=np.float64)
    for start in range(0, len(a), CHUNK):
        x = np.asarray(vectors[a[start:start + CHUNK]], dtype=np.float64)
        y = np.asarray(vectors[c[start:start + CHUNK]], dtype=np.float64)
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        out[start:start + CHUNK] = np.divide((x * y).sum(axis=1), norms, out=np.zeros(len(x)), where=norms > 0)
    return out


def topic_matrix(tables: Path, p: Papers) -> sparse.csr_matrix:
    """Papers x topics indicator matrix from ``has_topic`` (every topic of a paper, not only the primary one)."""
    has_topic = pq.read_table(tables / "has_topic.parquet", columns=["paper_id", "topic_id"]).to_pandas().drop_duplicates()
    rows, cols = p.index_of(has_topic.paper_id), pd.factorize(has_topic.topic_id)[0]
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(p.ids), int(cols.max()) + 1))


def topic_jaccard(topics: sparse.csr_matrix, a: np.ndarray, c: np.ndarray) -> np.ndarray:
    size = np.diff(topics.indptr)
    shared = rowwise_dot(topics, a, topics, c)
    union = size[a] + size[c] - shared
    return np.divide(shared, union, out=np.zeros(len(a)), where=union > 0)


def compute_features(p: Papers, labeled: pd.DataFrame, graph: pd.DataFrame, vectors: np.ndarray,
                     topics: sparse.csr_matrix, splits: list[str], held_out: pd.DataFrame) -> pd.DataFrame:
    """Raw features of the labeled edges, and ``in_main_set``. ``labeled``, ``graph`` and ``held_out`` hold paper
    identifiers; ``held_out`` only serves the main set, never a feature."""
    a, c = p.index_of(labeled.citing_id), p.index_of(labeled.cited_id)
    out = labeled[KEYS].reset_index(drop=True).copy()
    out["cosine_similarity"] = cosine_similarity(vectors, a, c)
    out["year_gap"] = np.where((p.year[a] == NO_YEAR) | (p.year[c] == NO_YEAR), np.nan, p.year[a] - p.year[c])
    out["cited_citation_percentile"] = p.percentile[c]
    out["topic_jaccard"] = topic_jaccard(topics, a, c)
    out["shares_author"] = shares_author(p, a, c)
    out["same_source"] = (p.source[a] >= 0) & (p.source[a] == p.source[c])

    views = snapshots(p.index_of(graph.citing_id), p.index_of(graph.cited_id), graph.visible_from.to_numpy(), splits,
                      len(p.ids))
    columns = [*STRUCTURE, *EXTRA_FEATURES]
    structure = pd.DataFrame(0, index=out.index, columns=columns, dtype=np.int64)
    for split in splits:   # the edges of a split only see the graph visible at that split
        rows = np.flatnonzero((labeled.split == split).to_numpy())
        if len(rows):
            structure.iloc[rows] = structural_features(views[split], a[rows], c[rows])[columns].to_numpy()
        logger.info("structure %s : %d arêtes, graphe visible de %d arêtes", split, len(rows), views[split].nnz)
    out = pd.concat([out, structure], axis=1)
    out[MAIN_SET] = main_set(p, labeled, held_out, views, out["cited_in_degree"].to_numpy())
    return out


# ====================================================================== normalization
def fit_scaler(features: pd.DataFrame) -> dict[str, dict]:
    """Transform, mean and standard deviation of every feature, from the train rows only."""
    train = features[features.split == "train"]
    scaler = {}
    for name in FEATURES_11:
        if name in BOOLEAN_FEATURES:
            scaler[name] = {"transform": "none", "mean": 0.0, "std": 1.0}
            continue
        values = train[name].astype(float)
        values = np.log1p(values) if name in LOG_FEATURES else values
        std = float(values.std(ddof=0))
        scaler[name] = {"transform": "log1p" if name in LOG_FEATURES else "none", "mean": float(values.mean()),
                        "std": std if std > 0 else 1.0}
    return scaler


def apply_scaler(features: pd.DataFrame, scaler: dict[str, dict]) -> pd.DataFrame:
    out = features[[*KEYS, MAIN_SET]].copy()
    for name in FEATURES_11:
        values = features[name].astype(float)
        if scaler[name]["transform"] == "log1p":
            values = np.log1p(values)
        out[name] = (values - scaler[name]["mean"]) / scaler[name]["std"]
    return out


# ====================================================================== run
def build_features(tables: Path, labels: Path, embeddings: Path, out_dir: Path, labels_cfg: dict) -> pd.DataFrame:
    p = load_papers(tables, class_edges(labels_cfg))
    ids, vectors = load_embeddings(embeddings)
    if not np.array_equal(ids, p.ids.astype(str)):
        raise SystemExit("l'ordre des embeddings ne correspond pas aux articles des tables")
    labeled = pq.read_table(labels / "edges_labeled.parquet").to_pandas()
    graph = pq.read_table(labels / "graph_edges.parquet").to_pandas()
    held_out = pq.read_table(labels / "held_out_references.parquet").to_pandas()
    features = compute_features(p, labeled, graph, vectors, topic_matrix(tables, p), list(labels_cfg["splits"]), held_out)
    scaler = fit_scaler(features)

    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, frame in (("edge_features", features), ("edge_features_normalized", apply_scaler(features, scaler))):
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), tmp / f"{name}.parquet", compression="zstd")
    write_json_atomic(tmp / "scaler.json", {"fitted_on": "train", "n_train": int((features.split == "train").sum()),
                                            "features": scaler})
    write_json_atomic(tmp / "main_set_summary.json", main_set_summary(features))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return features


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg_all = load_config()
    cfg = cfg_all["features"]
    out_dir = (ROOT / cfg["out_dir"]).resolve()
    if (ROOT / "data" / "processed").resolve() not in out_dir.parents:
        raise SystemExit("features.out_dir doit être un sous-dossier de data/processed (il est remplacé à chaque run)")
    features = build_features(ROOT / cfg["tables_dir"], ROOT / cfg["labels_dir"], ROOT / cfg["embeddings_dir"], out_dir,
                              cfg_all["labels"])
    print(features[FEATURES_11].describe().T[["mean", "50%", "max"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
