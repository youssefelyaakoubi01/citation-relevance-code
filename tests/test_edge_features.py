"""Tests of the edge features: definitions on known graphs, edge visibility, train-only normalization."""

import copy
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy import sparse
from synthetic import make_tables

from citation_relevance.data.labels import build_labels, class_edges, load_papers
from citation_relevance.features.edge_features import (
    BOOLEAN_FEATURES,
    EXTRA_FEATURES,
    FEATURES,
    FEATURES_11,
    LOG_FEATURES,
    STRUCTURE,
    apply_scaler,
    compute_features,
    cosine_similarity,
    fit_scaler,
    main_set_summary,
    snapshots,
    structural_features,
    topic_jaccard,
    topic_matrix,
)
from citation_relevance.utils.config import ROOT, load_config

CFG = load_config()
SPLITS = list(CFG["labels"]["splits"])


# ====================================================================== definitions on a hand-made graph
def hand_graph():
    """Article 0 cites 1, 2, 3. Paper 1 cites 2. Paper 4 cites 1 and 2. Paper 5 cites 3 and 0. Paper 6 cites 0 and 1."""
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (4, 1), (4, 2), (5, 3), (5, 0), (6, 0), (6, 1)]
    citing, cited = (np.array(x) for x in zip(*edges, strict=True))
    return snapshots(citing, cited, np.full(len(edges), "train", dtype=object), ["train"], 7)["train"]


def test_structural_features_on_a_graph_with_known_answers():
    out = structural_features(hand_graph(), np.array([0, 0, 0]), np.array([1, 2, 3]))
    # (0, 1): they share reference 2 | 6 cites both | no other reference of 0 cites 1 | 4 cites 1 and reference 2
    # (0, 2): 2 cites nothing      | nobody cites both | reference 1 cites 2      | 4 cites 2 and reference 1
    # (0, 3): 3 cites nothing      | 5 cites both      | no reference cites 3     | 5 cites 3 but no other reference
    assert out.bibliographic_coupling.tolist() == [1, 0, 0]
    assert out.co_citation.tolist() == [1, 0, 1]
    assert out.n_references_citing.tolist() == [0, 1, 0]
    assert out.cocitation_with_references.tolist() == [1, 1, 0]
    # papers other than 0 that cite the cited one: 1 is cited by 4 and 6; 2 by 1 and 4; 3 by 5
    assert out.cited_in_degree.tolist() == [2, 2, 1]
    # a pair that is not an edge of the graph loses nothing: 4 is cited by nobody, 2 by 0, 1 and 4
    assert structural_features(hand_graph(), np.array([5, 5]), np.array([4, 2])).cited_in_degree.tolist() == [0, 3]


def test_cocitation_with_references_does_not_count_the_article_itself():
    # 0 cites 1 and 2, and nothing else cites them: the only paper citing 1 and another reference of 0 is 0 itself
    adjacency = snapshots(np.array([0, 0]), np.array([1, 2]), np.array(["train", "train"], dtype=object), ["train"], 3)
    assert structural_features(adjacency["train"], np.array([0, 0]), np.array([1, 2])).cocitation_with_references.tolist() == [0, 0]


def test_cosine_and_topic_jaccard():
    vectors = np.array([[1, 0], [2, 0], [0, 3], [0, 0], [1, 1]], dtype=np.float32)
    out = cosine_similarity(vectors, np.array([0, 0, 0, 0]), np.array([1, 2, 3, 4]))
    assert np.allclose(out, [1, 0, 0, 2 ** -0.5])                       # a zero vector gives 0, not NaN
    topics = sparse.csr_matrix(np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]]))
    assert np.allclose(topic_jaccard(topics, np.array([0, 0, 0, 3]), np.array([1, 2, 3, 3])), [1, 0.25, 0, 0])


# ====================================================================== a synthetic pipeline
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("features")
    make_tables(root / "tables")
    cfg = copy.deepcopy(CFG["labels"])
    build_labels(root / "tables", root / "processed" / "labels", cfg)
    p = load_papers(root / "tables", class_edges(cfg))
    labeled = pq.read_table(root / "processed" / "labels" / "edges_labeled.parquet").to_pandas()
    graph = pq.read_table(root / "processed" / "labels" / "graph_edges.parquet").to_pandas()
    held = pq.read_table(root / "processed" / "labels" / "held_out_references.parquet").to_pandas()
    vectors = np.random.default_rng(0).normal(size=(len(p.ids), 16)).astype(np.float32)
    topics = topic_matrix(root / "tables", p)
    features = compute_features(p, labeled, graph, vectors, topics, SPLITS, held)
    return {"p": p, "labeled": labeled, "graph": graph, "held": held, "vectors": vectors, "topics": topics,
            "features": features}


def test_one_row_per_labeled_edge_and_no_raw_citation_count(world):
    features, labeled = world["features"], world["labeled"]
    assert len(features) == len(labeled)
    assert (features[["citing_id", "cited_id"]].to_numpy() == labeled[["citing_id", "cited_id"]].to_numpy()).all()
    assert set(FEATURES_11) <= set(features.columns) and FEATURES_11 == [*FEATURES, *EXTRA_FEATURES]
    assert len(FEATURES) == 10 and (features.cited_in_degree >= 0).all()
    assert features.in_main_set.dtype == bool and "in_main_set" not in FEATURES_11         # never a feature
    assert not [c for c in features.columns if "cited_by_count" in c]
    assert features[FEATURES].notna().all().all()
    assert (features[STRUCTURE] >= 0).all().all() and features.cosine_similarity.between(-1, 1).all()
    assert features.topic_jaccard.between(0, 1).all()
    assert (features.cited_citation_percentile > 0).all() and (features.cited_citation_percentile <= 1).all()
    assert (features.year_gap >= 0).all()


def test_structural_features_match_a_set_based_recomputation(world):
    """The definitions written with plain sets, on the graph visible at the split of each article."""
    features, graph = world["features"], world["graph"]
    order = {s: i for i, s in enumerate(SPLITS)}
    level = graph.visible_from.map(order).to_numpy()
    sample = features.sample(400, random_state=0)
    for split, rows in sample.groupby("split"):
        visible = graph[level <= order[split]]
        refs = visible.groupby("citing_id").cited_id.apply(set).to_dict()
        citers = visible.groupby("cited_id").citing_id.apply(set).to_dict()
        for row in rows.itertuples():
            a, c = row.citing_id, row.cited_id
            mine, its_citers = refs.get(a, set()), citers.get(c, set())
            assert row.bibliographic_coupling == len(mine & refs.get(c, set()))
            assert row.co_citation == len(citers.get(a, set()) & its_citers)
            assert row.n_references_citing == len((mine - {c}) & its_citers)
            third = {x for x in its_citers if x != a and (refs.get(x, set()) & (mine - {c}))}
            assert row.cocitation_with_references == len(third)
            assert row.cited_in_degree == len(its_citers - {a})


def test_a_train_edge_does_not_see_edges_that_appear_later(world):
    """Removing every edge visible only from val or test leaves the features of the train edges unchanged."""
    p, labeled, graph, features = (world[k] for k in ("p", "labeled", "graph", "features"))
    for split, kept in (("train", ["train"]), ("val", ["train", "val"])):
        restricted = graph[graph.visible_from.isin(kept)]
        again = compute_features(p, labeled, restricted, world["vectors"], world["topics"], SPLITS, world["held"])
        rows = (labeled.split == split).to_numpy()
        assert rows.sum() > 0
        columns = [*STRUCTURE, *EXTRA_FEATURES]
        assert (again.loc[rows, columns].to_numpy() == features.loc[rows, columns].to_numpy()).all(), split
    # and the later edges do matter for the test articles: visibility is not a no-op
    only_train = compute_features(p, labeled, graph[graph.visible_from == "train"], world["vectors"], world["topics"],
                                  SPLITS, world["held"])
    test_rows = (labeled.split == "test").to_numpy()
    assert (only_train.loc[test_rows, STRUCTURE].to_numpy() != features.loc[test_rows, STRUCTURE].to_numpy()).any()


def test_held_out_references_take_no_part_in_the_structure(world):
    """Putting the references set aside back into the graph would change the features: they are really absent."""
    p, labeled, graph, held, features = (world[k] for k in ("p", "labeled", "graph", "held", "features"))
    leaked = pd.concat([graph, held[["citing_id", "cited_id"]].assign(role="supervisee", visible_from=held.split)])
    with_leak = compute_features(p, labeled, leaked, world["vectors"], world["topics"], SPLITS, world["held"])
    assert (with_leak[STRUCTURE].to_numpy() != features[STRUCTURE].to_numpy()).any()
    pairs = set(zip(graph.citing_id, graph.cited_id, strict=True))
    assert not pairs & set(zip(held.citing_id, held.cited_id, strict=True))


# ====================================================================== normalization
def test_scaler_is_fitted_on_the_train_rows_only(world):
    features = world["features"]
    scaler = fit_scaler(features)
    assert set(scaler) == set(FEATURES_11) and scaler["cited_in_degree"]["transform"] == "log1p"
    changed = features.copy()
    other = (changed.split != "train").to_numpy()
    changed.loc[other, [f for f in FEATURES_11 if f not in BOOLEAN_FEATURES]] *= 100    # val and test are ignored
    assert fit_scaler(changed) == scaler
    assert fit_scaler(features[features.split == "train"]) == scaler

    normalized = apply_scaler(features, scaler)
    train = normalized[normalized.split == "train"]
    for name in FEATURES_11:
        if name in BOOLEAN_FEATURES:
            assert set(normalized[name].unique()) <= {0.0, 1.0} and scaler[name]["transform"] == "none"
        else:
            assert abs(train[name].mean()) < 1e-9 and abs(train[name].std(ddof=0) - 1) < 1e-9, name
            assert scaler[name]["transform"] == ("log1p" if name in LOG_FEATURES else "none")
    name = "bibliographic_coupling"
    expected = (np.log1p(features[name]) - scaler[name]["mean"]) / scaler[name]["std"]
    assert np.allclose(normalized[name], expected)
    assert (normalized.in_main_set == features.in_main_set).all()
    assert (normalized[["citing_id", "cited_id", "label", "split"]].to_numpy()
            == features[["citing_id", "cited_id", "label", "split"]].to_numpy()).all()


# ====================================================================== the real files
OUT = ROOT / CFG["features"]["out_dir"]
real = pytest.mark.skipif(not (OUT / "edge_features.parquet").exists(), reason="features not built on this machine")


@real
def test_real_features_cover_every_labeled_edge():
    features = pq.read_table(OUT / "edge_features.parquet").to_pandas()
    normalized = pq.read_table(OUT / "edge_features_normalized.parquet").to_pandas()
    labeled = pq.read_table(ROOT / CFG["features"]["labels_dir"] / "edges_labeled.parquet",
                            columns=["citing_id", "cited_id", "label", "split"]).to_pandas()
    assert (features[["citing_id", "cited_id", "label", "split"]].to_numpy() == labeled.to_numpy()).all()
    assert len(normalized) == len(features) and features[FEATURES_11].notna().all().all()
    assert not [c for c in features.columns if "cited_by_count" in c]
    saved = json.loads((OUT / "scaler.json").read_text())
    assert saved["fitted_on"] == "train" and saved["features"] == fit_scaler(features)
    train = normalized[normalized.split == "train"]
    continuous = [f for f in FEATURES_11 if f not in BOOLEAN_FEATURES]
    assert train[continuous].mean().abs().max() < 1e-6 and (train[continuous].std(ddof=0) - 1).abs().max() < 1e-6


def test_main_set_keeps_or_drops_a_negative_with_the_reference_it_replaces(world):
    """Plain-set recomputation: a positive needs another visible citer of its cited paper; a negative needs it
    too, and the cited paper of the reference it replaces must have one in the same view."""
    features, graph, held = world["features"], world["graph"], world["held"]
    order = {s: i for i, s in enumerate(SPLITS)}
    level = graph.visible_from.map(order).to_numpy()
    replaced = {(row.citing_id, row.replaced_by): row.cited_id for row in held.itertuples()}
    seen = {"positive_kept": 0, "positive_dropped": 0, "negative_kept": 0, "dropped_own": 0, "dropped_pair": 0}
    for split, rows in features.groupby("split"):
        citers = graph[level <= order[split]].groupby("cited_id").citing_id.apply(set).to_dict()
        others = lambda a, c: len(citers.get(c, set()) - {a})                   # noqa: B023
        for row in rows.itertuples():
            own = others(row.citing_id, row.cited_id) > 0
            if row.label == 1:
                assert row.in_main_set == own
                seen["positive_kept" if own else "positive_dropped"] += 1
            else:
                pair = others(row.citing_id, replaced[(row.citing_id, row.cited_id)]) > 0
                assert row.in_main_set == (own and pair)
                seen["negative_kept" if own and pair else "dropped_own" if not own else "dropped_pair"] += 1
    assert all(seen.values()), seen                                             # every case occurs in the synthetic world
    positives = features[features.label == 1]
    assert (positives.in_main_set == (positives.cited_in_degree > 0)).all()
    summary = main_set_summary(features)
    total = lambda key: sum(part[key] for by_category in summary.values() for part in by_category.values())
    known = features.thematic_category.notna()
    assert total("negatives_kept") == int(((features.label == 0) & features.in_main_set & known).sum())
    assert total("negatives_dropped_replaced_cited_without_other_citer") == seen["dropped_pair"] - int(
        ((features.label == 0) & ~known & (features.cited_in_degree > 0) & ~features.in_main_set).sum())


def test_main_set_needs_the_replaced_reference_of_every_negative(world):
    with pytest.raises(SystemExit, match="référence remplacée"):
        compute_features(world["p"], world["labeled"], world["graph"], world["vectors"], world["topics"], SPLITS,
                         world["held"].iloc[1:])
