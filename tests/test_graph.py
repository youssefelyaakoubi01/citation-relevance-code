"""Tests of the PyG graphs: visibility of every edge, no label outside the supervised store, mini-batches."""

import copy
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from synthetic import make_tables

from citation_relevance.data.labels import CATEGORIES, NEG_TYPES, build_labels, class_edges, load_papers
from citation_relevance.features.edge_features import (
    FEATURES_11,
    apply_scaler,
    compute_features,
    fit_scaler,
    topic_matrix,
)
from citation_relevance.graph.build import (
    CITED_BY,
    CITES,
    LEVELS,
    METAPATHS,
    RELATIONS,
    VIEWS,
    build_graph,
    cap_per_target,
    homogeneous_graph,
    load_metapaths,
    load_store,
    message_passing_graph,
    metapath_graph,
    paper_graph,
    sample_metapath,
    supervised_edges,
    to_directed_homogeneous,
)
from citation_relevance.graph.loaders import batch_edges, link_loader, neighbor_settings
from citation_relevance.utils.config import ROOT, load_config

CFG = load_config()
GRAPH_CFG = {**CFG["graph"], "metapath_cap": 5}
LOADER_CFG = {"batch_size": 8, "references": [-1, 2], "citations": [3, 2], "metapath": [5, 2], "metadata": [3, 2]}


def pairs(index, n):
    index = index.numpy() if isinstance(index, torch.Tensor) else index
    return index[0].astype(np.int64) * n + index[1]


def build_world(root, labels_dir=None):
    """Tables, labels, fake embeddings, features and the graph of the synthetic world."""
    tables, processed = root / "tables", root / "processed"
    if not tables.exists():
        make_tables(tables)
    labels = labels_dir or processed / "labels"
    if not labels.exists():
        build_labels(tables, labels, copy.deepcopy(CFG["labels"]))
    p = load_papers(tables, class_edges(CFG["labels"]))
    labeled = pq.read_table(labels / "edges_labeled.parquet").to_pandas()
    graph = pq.read_table(labels / "graph_edges.parquet").to_pandas()
    vectors = np.random.default_rng(0).normal(size=(len(p.ids), 16)).astype(np.float32)
    held_out = pq.read_table(labels / "held_out_references.parquet").to_pandas()
    features = compute_features(p, labeled, graph, vectors, topic_matrix(tables, p), list(VIEWS), held_out)
    features_dir = labels.parent / f"features_{labels.name}"
    features_dir.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pandas(apply_scaler(features, fit_scaler(features)), preserve_index=False),
                   features_dir / "edge_features_normalized.parquet")
    out = labels.parent / f"graph_{labels.name}"
    summary = build_graph(tables, labels, features_dir, out, GRAPH_CFG, CFG["labels"])
    return {"p": p, "tables": tables, "labels": labels, "features_dir": features_dir, "out": out, "summary": summary,
            "store": load_store(out), "ids": np.load(out / "node_ids.npz"), "x": torch.from_numpy(vectors),
            "labeled": labeled, "graph": graph,
            "held": pq.read_table(labels / "held_out_references.parquet").to_pandas(),
            "metapaths": {view: load_metapaths(out, view) for view in VIEWS}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("graph"))


def held_out_pairs(world):
    p, held = world["p"], world["held"]
    n = len(p.ids)
    return p.index_of(held.citing_id).astype(np.int64) * n + p.index_of(held.cited_id), n


# ====================================================================== visibility
def test_no_held_out_reference_in_any_view(world):
    store, (held, n) = world["store"], held_out_pairs(world)
    assert len(held) > 0
    for view in VIEWS:
        cites = paper_graph(store, view)
        assert not np.isin(pairs(cites[CITES].edge_index, n), held).any(), view
        assert not np.isin(pairs(cites[CITED_BY].edge_index.flip(0), n), held).any(), view
        hetero = message_passing_graph(store, view)
        assert not np.isin(pairs(hetero[CITES].edge_index, n), held).any(), view
        han = metapath_graph(store, world["metapaths"][view], view)
        assert not np.isin(pairs(han[CITES].edge_index, n), held).any(), view
        # in the homogeneous graph an edge is a citation or its inverse, told apart by its attribute:
        # a held-out citation a -> b must not be there, even if b happens to cite a
        homogeneous = homogeneous_graph(store, view)
        citation = homogeneous.edge_attr[:, 0] == 1
        assert not np.isin(pairs(homogeneous.edge_index[:, citation], n), held).any(), view
        assert not np.isin(pairs(homogeneous.edge_index[:, ~citation].flip(0), n), held).any(), view


def test_cites_levels_follow_graph_edges_and_metadata_levels_follow_the_paper_year(world):
    store, p, graph = world["store"], world["p"], world["graph"]
    n = len(p.ids)
    expected = pd.Series(graph.visible_from.map(LEVELS).to_numpy(),
                         index=p.index_of(graph.citing_id).astype(np.int64) * n + p.index_of(graph.cited_id))
    cites = store["edges"]["cites"]
    assert (expected.loc[pairs(cites["index"], n)].to_numpy() == cites["level"].numpy()).all()
    assert len(cites["level"]) == len(graph)
    level = store["paper_level"]
    years = torch.from_numpy(p.year)
    assert (level[(years != -1) & (years <= 2022)] == 0).all() and (level[years == 2023] == 1).all()
    assert (level[(years >= 2024) | (years == -1)] == 2).all()     # an undated paper is only visible at test
    for name in ("written_by", "published_in", "has_topic", "paper_institution"):
        edge = store["edges"][name]
        assert (edge["level"] == level[edge["index"][0]]).all(), name


def test_a_train_view_holds_no_edge_visible_only_from_val_or_test(world):
    store = world["store"]
    for view in VIEWS:
        data = message_passing_graph(store, view)
        for name, (src, relation, dst, inverse) in RELATIONS.items():
            edge = store["edges"][name]
            visible = edge["index"][:, edge["level"] <= LEVELS[view]]
            assert torch.equal(data[src, relation, dst].edge_index, visible), (view, name)
            assert torch.equal(data[dst, inverse, src].edge_index, visible.flip(0)), (view, name)   # the inverse
            assert (edge["level"][edge["level"] <= LEVELS[view]] <= LEVELS[view]).all()
    train = message_passing_graph(store, "train")
    level = store["paper_level"]
    for edge_type in train.edge_types:   # in the train view, every paper of an edge was published by 2022
        index = train[edge_type].edge_index
        for end, kind in ((0, edge_type[0]), (1, edge_type[2])):
            if kind == "paper" and edge_type not in (CITES, CITED_BY):
                assert (level[index[end]] == 0).all(), edge_type
    assert (level[train[CITES].edge_index[0]] == 0).all()           # the citing paper of a train edge


def test_views_are_nested(world):
    store, n = world["store"], len(world["p"].ids)
    sizes = []
    for name in RELATIONS:
        previous = None
        for view in VIEWS:
            edge = store["edges"][name]
            current = set(pairs(edge["index"][:, edge["level"] <= LEVELS[view]], max(n, 10**6)).tolist())
            assert previous is None or previous <= current, (name, view)
            previous = current
        sizes.append(len(previous))
    assert sizes[0] == len(world["graph"])


def test_author_and_paper_institution_edges_come_from_affiliated_with(world):
    store, ids = world["store"], world["ids"]
    triples = pq.read_table(world["tables"] / "affiliated_with.parquet").to_pandas()
    named = lambda name, a, b: set(zip(ids[a][store["edges"][name]["index"][0]], ids[b][store["edges"][name]["index"][1]],
                                       strict=True))
    assert named("author_institution", "author", "institution") == set(zip(triples.author_id, triples.institution_id,
                                                                           strict=True))
    assert named("paper_institution", "paper", "institution") == set(zip(triples.paper_id, triples.institution_id,
                                                                         strict=True))
    # an author-institution pair is visible from the first paper that carries it
    level = pd.Series(store["paper_level"].numpy(), index=ids["paper"])
    first = triples.assign(level=triples.paper_id.map(level)).groupby(["author_id", "institution_id"])["level"].min()
    edge = store["edges"]["author_institution"]
    got = pd.Series(edge["level"].numpy(), index=pd.MultiIndex.from_arrays([ids["author"][edge["index"][0]],
                                                                            ids["institution"][edge["index"][1]]]))
    assert (got.sort_index() == first.sort_index()).all()


# ====================================================================== labels stay in the supervised store
def test_supervised_edges_are_those_of_edges_labeled(world):
    store, labeled, ids = world["store"], world["labeled"], world["ids"]
    sup = store["supervised"]
    assert (ids["paper"][sup["index"][0]] == labeled.citing_id.to_numpy()).all()
    assert (ids["paper"][sup["index"][1]] == labeled.cited_id.to_numpy()).all()
    assert (sup["label"].numpy() == labeled.label.to_numpy()).all()
    assert (np.array(VIEWS)[sup["split"].numpy()] == labeled.split.to_numpy()).all()
    kinds = np.array([*NEG_TYPES, None], dtype=object)[sup["neg_type"].numpy()]
    assert (pd.Series(kinds).fillna("-") == labeled.neg_type.fillna("-").reset_index(drop=True)).all()
    categories = np.array([*CATEGORIES, None], dtype=object)[sup["category"].numpy()]
    assert (pd.Series(categories).fillna("-") == labeled.thematic_category.fillna("-").reset_index(drop=True)).all()
    normalized = pq.read_table(world["features_dir"] / "edge_features_normalized.parquet").to_pandas()
    assert (sup["in_main_set"].numpy() == normalized.in_main_set.to_numpy()).all()
    assert store["feature_names"] == FEATURES_11
    assert np.allclose(sup["attr"].numpy(), normalized[FEATURES_11].to_numpy(dtype=np.float32))
    for split in VIEWS:
        part = supervised_edges(store, split)
        rows = (labeled.split == split).to_numpy()
        assert len(part["label"]) == rows.sum() and (part["label"].numpy() == labeled.label[rows].to_numpy()).all()
        assert torch.equal(part["index"], sup["index"][:, part["rows"]])
        assert torch.equal(part["in_main_set"], sup["in_main_set"][part["rows"]])
    # every supervised edge is also a visible, unlabeled `cites` edge of its own view
    n = len(ids["paper"])
    for split in VIEWS:
        assert np.isin(pairs(supervised_edges(store, split)["index"], n),
                       pairs(paper_graph(store, split)[CITES].edge_index, n)).all()


def test_no_label_in_the_message_passing_graphs(world):
    store, x = world["store"], world["x"]
    allowed = {"paper": {"x", "num_nodes"}, "author": {"num_nodes"}, "source": {"num_nodes", "type"},
               "institution": {"num_nodes", "type", "country"}, "topic": {"num_nodes", "field", "subfield"}}
    for view in VIEWS:
        graphs = [message_passing_graph(store, view, x), paper_graph(store, view, x),
                  metapath_graph(store, world["metapaths"][view], view, x)]
        for data in graphs:
            for kind in data.node_types:
                assert set(data[kind].keys()) <= allowed[kind], (kind, data[kind].keys())
            for edge_type in data.edge_types:
                assert set(data[edge_type].keys()) == {"edge_index"}, edge_type
        homogeneous = homogeneous_graph(store, view, x)
        assert set(homogeneous.keys()) == {"x", "edge_index", "edge_attr", "num_nodes"}
    assert torch.equal(message_passing_graph(store, "test", x)["paper"].x, x)


def test_permuting_the_labels_changes_nothing_but_the_labels(world, tmp_path):
    """Rebuild everything from a copy whose labels are shuffled: nodes, views and metapaths are identical."""
    shuffled = tmp_path / "labels_shuffled"
    shutil.copytree(world["labels"], shuffled)
    labeled = pq.read_table(shuffled / "edges_labeled.parquet").to_pandas()
    labeled["label"] = np.random.default_rng(1).permutation(labeled.label.to_numpy())
    pq.write_table(pa.Table.from_pandas(labeled, preserve_index=False), shuffled / "edges_labeled.parquet")
    # the main set pairs every negative with the reference it replaces: give the shuffled negatives one
    negatives = labeled[labeled.label == 0]
    held = pd.DataFrame({"citing_id": negatives.citing_id, "cited_id": negatives.cited_id, "replaced_by": negatives.cited_id})
    pq.write_table(pa.Table.from_pandas(held, preserve_index=False), shuffled / "held_out_references.parquet")
    other = build_world(world["tables"].parent, labels_dir=shuffled)
    a, b = world["store"], other["store"]
    assert not torch.equal(a["supervised"]["label"], b["supervised"]["label"])
    for name in RELATIONS:
        assert torch.equal(a["edges"][name]["index"], b["edges"][name]["index"]), name
        assert torch.equal(a["edges"][name]["level"], b["edges"][name]["level"]), name
    assert torch.equal(a["paper_level"], b["paper_level"]) and a["num_nodes"] == b["num_nodes"]
    for kind, attrs in a["node_attr"].items():
        for attr, values in attrs.items():
            assert torch.equal(values, b["node_attr"][kind][attr])
    for view in VIEWS:
        for name in METAPATHS:
            assert torch.equal(world["metapaths"][view][name], other["metapaths"][view][name]), (view, name)


# ====================================================================== metapaths
def test_metapath_neighbours_are_capped_real_and_visible(world):
    store, cap = world["store"], GRAPH_CFG["metapath_cap"]
    level = store["paper_level"].numpy()
    for view in VIEWS:
        for name, relation in METAPATHS.items():
            neighbour, target = world["metapaths"][view][name].numpy()
            assert np.bincount(target).max() <= cap and (neighbour != target).all()
            assert len(np.unique(target.astype(np.int64) * len(level) + neighbour)) == len(target)   # no repeat
            assert (level[neighbour] <= LEVELS[view]).all() and (level[target] <= LEVELS[view]).all()
            papers, entities = store["edges"][relation]["index"].numpy()
            members = pd.Series(entities, index=papers).groupby(level=0).apply(set)
            sample = np.random.default_rng(0).choice(len(target), min(300, len(target)), replace=False)
            for i in sample:   # the two papers really share an author, a source or a topic
                assert members[target[i]] & members[neighbour[i]], (view, name)
            stats = world["summary"]["metapaths"][view][name]
            assert stats["edges_capped"] == len(target) <= stats["paths_uncapped"]


def test_metapath_sampling_is_seeded():
    rng = np.random.default_rng(0)
    papers, entities = np.arange(400).repeat(2), rng.integers(0, 12, size=800)
    visible = np.ones(400, dtype=bool)
    first, stats = sample_metapath(papers, entities, visible, 5, np.random.default_rng([0, 1, 2]))
    again, _ = sample_metapath(papers, entities, visible, 5, np.random.default_rng([0, 1, 2]))
    other, _ = sample_metapath(papers, entities, visible, 5, np.random.default_rng([1, 1, 2]))
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert np.bincount(first[1].numpy()).max() == 5 and stats["papers_at_cap"] > 300
    # hiding papers removes them from both ends
    hidden, _ = sample_metapath(papers, entities, np.arange(400) < 200, 5, np.random.default_rng([0, 1, 2]))
    assert int(hidden.max()) < 200


def test_small_neighbourhoods_are_kept_whole():
    # entity 0 holds papers 0, 1, 2; entity 1 holds papers 2, 3; paper 4 is alone in entity 2
    papers, entities = np.array([0, 1, 2, 2, 3, 4]), np.array([0, 0, 0, 1, 1, 2])
    index, stats = sample_metapath(papers, entities, np.ones(5, dtype=bool), 10, np.random.default_rng(0))
    got = sorted(zip(index[1].tolist(), index[0].tolist(), strict=True))     # (paper, neighbour)
    assert got == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 3), (3, 2)]
    assert stats["paths_uncapped"] == 8 and stats["papers_with_neighbours"] == 4
    target, neighbour = cap_per_target(np.array([0, 0, 0, 0, 1]), np.array([5, 6, 6, 7, 5]), 2, np.random.default_rng(0), 10)
    assert np.bincount(target).tolist() == [2, 1] and set(neighbour[target == 0]) <= {5, 6, 7}


# ====================================================================== homogeneous graph
def test_homogeneous_graph_has_every_citation_both_ways_with_its_direction(world):
    store, x = world["store"], world["x"]
    for view in VIEWS:
        data = homogeneous_graph(store, view, x)
        cites = paper_graph(store, view)[CITES].edge_index
        e = cites.shape[1]
        assert data.edge_index.shape[1] == 2 * e and data.edge_attr.shape == (2 * e, 2)
        assert torch.equal(data.edge_index[:, :e], cites) and torch.equal(data.edge_index[:, e:], cites.flip(0))
        assert (data.edge_attr[:e] == torch.tensor([1.0, 0.0])).all()       # "cites"
        assert (data.edge_attr[e:] == torch.tensor([0.0, 1.0])).all()       # "is cited by"
        assert torch.equal(data.x, x)


# ====================================================================== mini-batches
def global_edges(batch, edge_type):
    n_id = batch["paper"].n_id
    return n_id[batch[edge_type].edge_index]


def test_a_mini_batch_returns_the_right_edges_and_labels(world):
    store, x = world["store"], world["x"]
    sup = supervised_edges(store, "train")
    loader = link_loader(paper_graph(store, "train", x), sup, LOADER_CFG, shuffle=True, seed=0)
    seen = []
    for batch in loader:
        edges = batch_edges(batch, sup)
        n_id = batch["paper"].n_id
        rows = batch[CITES].input_id
        assert torch.equal(n_id[edges["index"]], sup["index"][:, rows])        # same endpoints
        assert torch.equal(edges["label"], sup["label"][rows]) and torch.equal(edges["attr"], sup["attr"][rows])
        assert torch.equal(batch["paper"].x, x[n_id])
        seen.append(rows)
    assert sorted(torch.cat(seen).tolist()) == list(range(len(sup["label"])))    # every edge once per epoch


def test_a_train_mini_batch_only_passes_messages_along_train_edges(world):
    store, x, n = world["store"], world["x"], len(world["p"].ids)
    sup = supervised_edges(store, "train")
    graph = metapath_graph(store, world["metapaths"]["train"], "train", x)
    allowed = {t: set(pairs(graph[t].edge_index, n).tolist()) for t in graph.edge_types}
    later = store["edges"]["cites"]
    later = set(pairs(later["index"][:, later["level"] > 0], n).tolist())
    level = store["paper_level"]
    for i, batch in enumerate(link_loader(graph, sup, LOADER_CFG, shuffle=True, seed=0)):
        for edge_type in batch.edge_types:
            got = set(pairs(global_edges(batch, edge_type), n).tolist())
            assert got <= allowed[edge_type], edge_type
            if edge_type == CITES:
                assert not got & later
            if edge_type[1] in METAPATHS:
                assert (level[global_edges(batch, edge_type)] == 0).all()
        if i == 5:
            break


def test_every_citing_article_of_a_mini_batch_has_all_its_visible_references(world):
    store, x = world["store"], world["x"]
    for split in VIEWS:
        sup = supervised_edges(store, split)
        graph = paper_graph(store, split, x)
        references = pd.Series(graph[CITES].edge_index[1].numpy()).groupby(graph[CITES].edge_index[0].numpy()).apply(set)
        settings = neighbor_settings(graph, LOADER_CFG)
        assert settings[CITED_BY][0] == -1 and settings[CITES][0] == LOADER_CFG["citations"][0]
        for i, batch in enumerate(link_loader(graph, sup, LOADER_CFG, shuffle=True, seed=0)):
            n_id = batch["paper"].n_id
            src, dst = global_edges(batch, CITED_BY)          # reference -> citing paper
            got = pd.Series(src.numpy()).groupby(dst.numpy()).apply(set)
            for local in torch.unique(batch[CITES].edge_label_index[0]).tolist():
                citing = int(n_id[local])
                assert got[citing] == references[citing], (split, citing)     # all of them, none sampled away
            # incoming citations are sampled: at most the first-hop plus the second-hop allowance per paper
            incoming = torch.bincount(batch[CITES].edge_index[1], minlength=len(n_id))
            assert int(incoming.max()) <= sum(LOADER_CFG["citations"])
            if i == 4:
                break


def test_batch_as_homogeneous_graph_keeps_the_direction(world):
    store, x = world["store"], world["x"]
    sup = supervised_edges(store, "train")
    batch = next(iter(link_loader(paper_graph(store, "train", x), sup, LOADER_CFG, shuffle=False, seed=0)))
    data = to_directed_homogeneous(batch)
    forward = batch[CITES].edge_index.shape[1]
    assert data.edge_attr[:forward, 0].all() and data.edge_attr[forward:, 1].all()
    assert data.edge_index.shape[1] == forward + batch[CITED_BY].edge_index.shape[1] and data.x.shape[0] == data.num_nodes


# ====================================================================== the real graph
REAL = ROOT / CFG["graph"]["out_dir"]
real = pytest.mark.skipif(not (REAL / "graph.pt").exists(), reason="graph not built on this machine")


@real
def test_real_graph_respects_visibility_and_matches_the_labels():
    store = load_store(REAL)
    ids = np.load(REAL / "node_ids.npz")["paper"]
    n = len(ids)
    position = pd.Index(ids)
    labels_dir = ROOT / CFG["features"]["labels_dir"]
    held = pq.read_table(labels_dir / "held_out_references.parquet", columns=["citing_id", "cited_id"]).to_pandas()
    held = position.get_indexer(held.citing_id).astype(np.int64) * n + position.get_indexer(held.cited_id)
    cites = store["edges"]["cites"]
    assert not np.isin(pairs(cites["index"], n), held).any()
    graph = pq.read_table(labels_dir / "graph_edges.parquet", columns=["visible_from"]).to_pandas()
    assert len(cites["level"]) == len(graph)
    assert np.bincount(cites["level"].numpy()).tolist() == graph.visible_from.map(LEVELS).value_counts().sort_index().tolist()

    labeled = pq.read_table(labels_dir / "edges_labeled.parquet", columns=["citing_id", "cited_id", "label", "split"]).to_pandas()
    sup = store["supervised"]
    assert (ids[sup["index"][0]] == labeled.citing_id.to_numpy()).all() and (ids[sup["index"][1]] == labeled.cited_id.to_numpy()).all()
    assert (sup["label"].numpy() == labeled.label.to_numpy()).all()
    assert (np.array(VIEWS)[sup["split"].numpy()] == labeled.split.to_numpy()).all()
    assert sup["attr"].shape == (len(labeled), len(FEATURES_11)) and torch.isfinite(sup["attr"]).all()

    level, cap = store["paper_level"], CFG["graph"]["metapath_cap"]
    for name in ("written_by", "published_in", "has_topic", "paper_institution"):
        assert (store["edges"][name]["level"] == level[store["edges"][name]["index"][0]]).all()
    train = load_metapaths(REAL, "train")
    for name in METAPATHS:
        neighbour, target = train[name]
        assert (level[neighbour] == 0).all() and (level[target] == 0).all()
        assert int(torch.bincount(target).max()) <= cap
    summary = json.loads((REAL / "graph_summary.json").read_text())
    assert summary["nodes"]["paper"] == n and summary["edges"]["cites"]["test"] == len(graph)
