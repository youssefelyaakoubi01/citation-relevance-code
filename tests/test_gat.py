"""Tests of the GAT edge classifier on the synthetic world: supervision, depth zero, extra edges, attention."""

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch
from test_graph import build_world
from torch_geometric.data import HeteroData

from citation_relevance.eval.metrics import EvalSet
from citation_relevance.features.edge_features import EXTRA_FEATURES, FEATURES_11, STRUCTURE
from citation_relevance.graph.build import (
    CITED_BY,
    CITES,
    LEVELS,
    paper_graph,
    supervised_edges,
    visible_edges,
)
from citation_relevance.graph.loaders import ViewCitations, add_citations, link_loader, node_loader, restrict
from citation_relevance.models.common import ModelData
from citation_relevance.models.gat import (
    ATTENTION,
    CONTROLS,
    Batch,
    EdgeGAT,
    GraphData,
    accumulate,
    architecture_models,
    attention_separation,
    build_gat,
    cited_batches,
    citing_reaches_cited,
    control_seeds,
    depth_choice,
    direct_messages,
    gatv2_decision,
    largest,
    load_attention,
    model_name,
    reference_attention,
    save_attention,
    search,
    train,
    without_citing,
    without_direct_messages,
)

CPU = torch.device("cpu")
LOADER = {"batch_size": 64, "references": [-1, 3, 2], "citations": [4, 3, 2], "metapath": [5, 2], "metadata": [3, 2]}
HP = {"hidden": 16, "heads": 2, "dropout": 0.0, "lr": 5e-3, "weight_decay": 0.0, "classifier_width": 16}
SPACE = {"hidden": [8, 16], "heads": [2, 4], "dropout": [0.0], "lr": [1e-3, 5e-3], "weight_decay": [0.0], "classifier_width": [16]}


def make_bundle(store, x, eval_splits=("val", "test"), plant=True):
    """The synthetic graph with a signal planted in the first edge feature, and random categories for the metrics."""
    store = copy.copy(store)
    sup = dict(store["supervised"])
    if plant:
        attr = sup["attr"].clone()
        attr[:, 0] = 2.0 * sup["label"].float() + torch.randn(len(attr), generator=torch.Generator().manual_seed(0))
        sup["attr"] = attr
    store["supervised"] = sup
    split, rng = sup["split"].numpy(), np.random.default_rng(0)
    rows = {name: np.flatnonzero(split == LEVELS[name]) for name in ("train", *eval_splits)}
    sets = {}
    for name in eval_splits:
        article, uniques = pd.factorize(sup["index"][0].numpy()[rows[name]])
        sets[name] = EvalSet(rows=rows[name], y=1 - sup["label"].numpy()[rows[name]].astype(np.int64),
                             category=rng.integers(0, 3, size=len(rows[name])), article=article, n_articles=len(uniques))
    data = ModelData(x=sup["attr"].numpy(), y=(1 - sup["label"].numpy()).astype(np.float32), index=sup["index"].numpy(),
                     rows=rows, sets=sets, feature_names=list(store["feature_names"]), main=sup["in_main_set"].numpy().astype(bool))
    return GraphData.from_parts(store, data, x, LOADER, eval_splits)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("gat"))


@pytest.fixture(scope="module")
def bundle(world):
    return make_bundle(world["store"], world["x"])


def run(bundle, hops=1, seed=0, extra="none", epochs=4, eval_splits=("val", "test"), **kwargs):
    return train(HP, hops, seed, bundle, CPU, epochs, 2, 64, eval_splits=eval_splits, extra=extra, **kwargs)


# ====================================================================== model and training
def test_names_and_model_sizes():
    assert [model_name(0), model_name(2), model_name(2, "references"), model_name(3, "induced")] == \
        ["gat_0", "gat_2", "gat_2_references", "gat_3_induced"]
    assert model_name(1, conv="gatv2") == "gatv2_1" and model_name(3, "references", "gatv2") == "gatv2_3_references"
    assert type(EdgeGAT(16, 11, 1, 16, 2, 0.0, 8).convs[0]).__name__ == "GATConv"
    assert type(EdgeGAT(16, 11, 1, 16, 2, 0.0, 8, conv="gatv2").convs[0]).__name__ == "GATv2Conv"
    assert len(EdgeGAT(16, 11, 0, 16, 2, 0.0, 8).convs) == 0 and len(EdgeGAT(16, 11, 3, 16, 4, 0.0, 8).convs) == 3
    with pytest.raises(ValueError, match="multiple"):
        EdgeGAT(16, 11, 1, 10, 4, 0.0, 8)
    space = {"hidden": [64, 128], "heads": [2, 8], "dropout": [0.0, 0.4], "lr": [1e-4, 1e-3], "weight_decay": [0.0],
             "classifier_width": [128, 256]}
    assert largest(space)["hidden"] == 128 and largest(space)["heads"] == 8 and largest(space)["classifier_width"] == 256


def test_gat_learns_scores_every_edge_and_is_seeded(bundle):
    data = bundle.data
    scores, info, attention = run(bundle, hops=2)
    chance = float(data.main_sets["val"].y.mean())
    assert info["val_main_metric"] > 2 * chance and info["val_main_metric"] == pytest.approx(max(info["history"]), abs=1e-5)
    for split in ("val", "test"):                                       # every edge, inside and outside the main set
        assert len(scores[split]) == len(data.rows[split]) > len(data.main_sets[split].rows)
        assert np.isfinite(scores[split]).all() and scores[split].min() >= 0 and scores[split].max() <= 1
    irrelevant = data.sets["val"].y == 1
    assert scores["val"][irrelevant].mean() > scores["val"][~irrelevant].mean()            # high score = irrelevant
    assert info["train_edges"] == len(data.fit_rows) and info["epochs_run"] <= 4
    assert set(attention) == {"val", "test"}                           # recorded for the validation edges too
    for split in ("val", "test"):
        assert set(attention[split]) == set(ATTENTION) and len(attention[split]["weight"]) == len(data.rows[split])
    again, _, _ = run(bundle, hops=2)
    other, _, _ = run(bundle, hops=2, seed=1)
    assert np.allclose(scores["val"], again["val"], atol=1e-6) and not np.allclose(scores["val"], other["val"], atol=1e-6)


def test_supervision_stops_at_the_main_set(world, bundle):
    """Flipping the labels of the train edges outside the main set changes nothing."""
    store = copy.copy(world["store"])
    sup = dict(bundle.store["supervised"])
    outside = (sup["split"] == LEVELS["train"]) & ~sup["in_main_set"]
    assert outside.sum() > 0
    label = sup["label"].clone()
    label[outside] = 1 - label[outside]
    sup["label"] = label
    store["supervised"] = sup
    flipped = GraphData.from_parts(store, bundle.data, world["x"], LOADER, ("val", "test"))
    a, _, _ = run(bundle, epochs=2)
    b, _, _ = run(flipped, epochs=2)
    assert np.allclose(a["val"], b["val"], atol=1e-6) and np.allclose(a["test"], b["test"], atol=1e-6)


def test_depth_zero_does_not_read_the_graph(world, bundle):
    """Zero hop: same code, no message passing; removing every citation leaves the scores unchanged."""
    store = copy.copy(world["store"])
    edges = dict(store["edges"])
    edges["cites"] = {"index": edges["cites"]["index"][:, :0], "level": edges["cites"]["level"][:0]}
    store["edges"] = edges
    store["supervised"] = bundle.store["supervised"]
    empty = GraphData.from_parts(store, bundle.data, world["x"], LOADER, ("val", "test"))
    a, info, attention = run(bundle, hops=0, epochs=3)
    b, _, _ = run(empty, hops=0, epochs=3)
    assert np.array_equal(a["val"], b["val"]) and np.array_equal(a["test"], b["test"])
    assert attention is None and info["message_edges_per_batch"] == 0
    assert info["val_main_metric"] > 2 * float(bundle.data.main_sets["val"].y.mean())
    with_graph, _, _ = run(bundle, hops=1, epochs=3)
    assert not np.allclose(a["val"], with_graph["val"], atol=1e-4)


def test_search_never_loads_the_test_split(world):
    only_val = make_bundle(world["store"], world["x"], eval_splits=("val",))
    assert "test" not in only_val.data.rows and "test" not in only_val.data.sets
    for load in (only_val.supervised, only_val.graph, only_val.citations):
        with pytest.raises(RuntimeError, match="test"):
            load("test")
    cfg = {"batch_size": 64, "search": {"hops": 1, "n_trials": 3, "timeout_seconds": 600, "max_epochs": 2, "patience": 1,
                                        "train_fraction": 0.5, "sampler_seed": 0, "pruner_startup_trials": 5, "space": SPACE}}
    result = search(cfg, only_val, CPU, seed=0)
    assert result["trials_run"] == 3 == len(result["trials"]) and set(result["best_params"]) == set(HP)
    assert result["best_val_main_metric"] == max(t["val_main_metric"] for t in result["trials"])
    with pytest.raises(AssertionError, match="test split"):
        search(cfg, make_bundle(world["store"], world["x"]), CPU, seed=0)


def test_depth_is_chosen_on_validation_with_a_preference_for_the_shallower():
    choice = depth_choice({0: [0.70, 0.70, 0.70], 1: [0.60, 0.61, 0.62], 2: [0.65, 0.66, 0.67], 3: [0.655, 0.665, 0.672]})
    assert choice["best_mean_depth"] == 3 and choice["depth"] == 2      # 2 is within the seed deviation of 3; 0 is never chosen
    assert depth_choice({0: [0.5] * 3, 1: [0.60, 0.60, 0.60], 2: [0.65, 0.65, 0.65], 3: [0.70, 0.70, 0.70]})["depth"] == 3
    assert depth_choice({0: [0.5] * 3, 1: [0.70, 0.71, 0.72], 2: [0.65, 0.65, 0.65]})["depth"] == 1


# ====================================================================== extra edges of a mini-batch
def first_batch(world, view, hops=2, batch_size=32):
    store = world["store"]
    edges = supervised_edges(store, view)
    loader = link_loader(paper_graph(store, view), edges, LOADER, shuffle=False, seed=0, batch_size=batch_size, hops=hops)
    return next(iter(loader))


def global_pairs(batch, relation):
    n_id = batch["paper"].n_id.numpy()
    src, dst = batch[relation].edge_index.numpy()
    return list(zip(n_id[src].tolist(), n_id[dst].tolist(), strict=True))


@pytest.mark.parametrize("view", ["train", "val", "test"])
def test_reference_links_are_the_citations_of_the_view_between_references_of_a_same_article(world, view):
    store = world["store"]
    batch = first_batch(world, view)
    before = set(global_pairs(batch, CITES))
    n_id = batch["paper"].n_id.numpy()
    citing = np.unique(n_id[batch[CITES].edge_label_index[0].numpy()])
    visible = set(zip(*visible_edges(store, "cites", view).numpy().tolist(), strict=True))
    references = {a: {v for u, v in visible if u == a} for a in citing.tolist()}
    expected = {(u, v) for refs in references.values() for u in refs for v in refs if (u, v) in visible}
    pairs = ViewCitations(store, view).between_references(citing)
    assert set(zip(*pairs.tolist(), strict=True)) == expected and len(expected) > 0
    add_citations(batch, pairs)
    forward, backward = global_pairs(batch, CITES), global_pairs(batch, CITED_BY)
    assert len(forward) == len(set(forward)) and len(backward) == len(set(backward))        # no repeated edge
    assert set(forward) == before | expected and set(forward) <= visible                    # nothing invisible at the view
    assert expected <= {(v, u) for u, v in backward}


def test_induced_batch_holds_every_visible_citation_between_its_nodes(world):
    store = world["store"]
    batch = first_batch(world, "train", hops=1)
    nodes = set(batch["paper"].n_id.tolist())
    visible = set(zip(*visible_edges(store, "cites", "train").numpy().tolist(), strict=True))
    add_citations(batch, ViewCitations(store, "train").among(batch["paper"].n_id.numpy()), replace=True)
    assert set(global_pairs(batch, CITES)) == {(u, v) for u, v in visible if u in nodes and v in nodes}
    assert {(v, u) for u, v in global_pairs(batch, CITED_BY)} == set(global_pairs(batch, CITES))
    with pytest.raises(ValueError, match="hors du mini-lot"):
        add_citations(batch, np.array([[10**9], [10**9 + 1]]))


def test_variants_train_and_change_the_scores(bundle):
    base, _, _ = run(bundle, hops=2, epochs=2)
    for extra in ("references", "induced"):
        scores, _, attention = run(bundle, hops=2, epochs=2, extra=extra)
        assert np.isfinite(scores["test"]).all() and len(attention["test"]["weight"]) == len(bundle.data.rows["test"])
        assert not np.allclose(scores["val"], base["val"], atol=1e-5), extra


# ====================================================================== controls of phase 11
def small_batch(attr=None):
    """Nodes: 0 and 5 citing; 1, 2, 3 references of 0; 4 cites 0; 5 cites 1 and 0 cites 5. Edges to classify: (0, 1), (5, 1)."""
    forward = torch.tensor([[0, 0, 0, 4, 5, 0], [1, 2, 3, 0, 1, 5]])
    return Batch(n_id=torch.arange(6), edge_index=torch.cat([forward, forward.flip(0)], dim=1),
                 edge_attr=torch.nn.functional.one_hot(torch.tensor([0] * 6 + [1] * 6), 2).float(),
                 index=torch.tensor([[0, 5], [1, 1]]), attr=torch.zeros(2, len(FEATURES_11)) if attr is None else attr,
                 target=torch.zeros(2), position=torch.arange(2), n_forward=6)


def test_control_names_and_classifier_inputs():
    assert [model_name(3, extra) for extra in CONTROLS] == ["gat_3_nocounts", "gat_3_cited", "gat_3_citing", "gat_3_cited_noedge",
                                                            "gat_3_cited_nociting"]
    n = len(FEATURES_11)
    size = lambda extra: build_gat(16, n, 2, HP, extra).classifier[0].in_features
    assert size("none") == size("references") == 4 * HP["hidden"] + n                 # the retained model is unchanged
    assert size("nocounts") == 4 * HP["hidden"] + n - len(STRUCTURE) - len(EXTRA_FEATURES) == 4 * HP["hidden"] + 6
    assert size("cited") == size("citing") == size("cited_noedge") == size("cited_nociting") == HP["hidden"]
    kept = build_gat(16, n, 2, HP, "nocounts").feature_columns
    assert not {FEATURES_11[i] for i in kept} & {*STRUCTURE, *EXTRA_FEATURES} and len(kept) == 6
    with pytest.raises(ValueError, match="caractéristiques"):
        build_gat(16, n - 1, 2, HP, "nocounts")
    with pytest.raises(ValueError, match="lecture"):
        EdgeGAT(16, n, 1, 16, 2, 0.0, 8, readout="both")
    cfg = {"seeds": [0, 1, 2, 3, 4], "controls": {"gat": {"nocounts": 5, "cited": 3}}}
    assert control_seeds(cfg, "nocounts") == [0, 1, 2, 3, 4] and control_seeds(cfg, "nocounts", 3) == [0, 1, 2]
    assert control_seeds(cfg, "cited") == control_seeds(cfg, "cited", 5) == [0, 1, 2]
    # control 6: the two models without message passing of the decomposition at equal architecture
    cfg["controls"]["architecture"] = {"hops": 0, "plain": "nocounts", "seeds": 5}
    assert architecture_models(cfg) == {"counts": "gat_0", "plain": "gat_0_nocounts"}
    assert len(build_gat(16, n, 0, HP, "nocounts").convs) == 0 and build_gat(16, n, 0, HP, "nocounts").classifier[0].in_features == size("nocounts")


def test_a_control_reads_only_what_it_is_given():
    torch.manual_seed(0)
    x, n = torch.randn(6, 16), len(FEATURES_11)
    first, second = small_batch(torch.randn(2, n)), small_batch(torch.randn(2, n))
    for extra in ("cited", "citing", "cited_noedge"):                  # no edge feature reaches the classifier
        model = build_gat(16, n, 2, HP, extra).eval()
        assert torch.equal(model(x, first)[0], model(x, second)[0]), extra
    for extra, same in (("cited", True), ("citing", False)):
        logits = build_gat(16, n, 0, HP, extra).eval()(x, first)[0]      # zero hop: the two edges share their cited paper
        assert bool(torch.isclose(logits[0], logits[1])) is same
    plain = build_gat(16, n, 2, HP, "nocounts").eval()
    counts = [FEATURES_11.index(name) for name in (*STRUCTURE, *EXTRA_FEATURES)]
    changed = first.attr.clone()
    changed[:, counts] += 5.0                                           # the five counts change, the scores do not
    assert torch.equal(plain(x, first)[0], plain(x, small_batch(changed))[0])
    changed[:, 0] += 5.0
    assert not torch.equal(plain(x, first)[0], plain(x, small_batch(changed))[0])
    full = build_gat(16, n, 2, HP).eval()
    assert not torch.equal(full(x, first)[0], full(x, second)[0])


def test_without_direct_messages_drops_the_two_messages_of_each_edge_to_classify_and_nothing_else():
    batch = small_batch()
    assert direct_messages(batch).tolist() == [True, False, False, False, True, False] * 2
    assert citing_reaches_cited(batch).tolist() == [True, True]
    out = without_direct_messages(batch)
    assert out.edge_index.tolist() == [[0, 0, 4, 0, 2, 3, 0, 5], [2, 3, 0, 5, 0, 0, 4, 0]] and out.n_forward == 4
    assert out.edge_attr[:, 0].tolist() == [1.0] * 4 + [0.0] * 4 and citing_reaches_cited(out).tolist() == [False, False]
    assert torch.equal(out.index, batch.index) and torch.equal(out.n_id, batch.n_id)
    # a citation in the other direction between the same two papers is another citation: it stays
    mutual = small_batch()
    mutual.edge_index = torch.cat([torch.tensor([[1], [0]]), mutual.edge_index], dim=1)
    mutual.edge_attr = torch.cat([torch.tensor([[1.0, 0.0]]), mutual.edge_attr])
    mutual.n_forward = 7
    assert without_direct_messages(mutual).edge_index[:, 0].tolist() == [1, 0]


def test_mini_batches_of_the_controls(bundle):
    edges = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    # a loader is seeded when it is built: each one is read before the next is built, so both draw the same neighbours
    plain = list(bundle.provider("train", edges, 2, False, 0, 64, "cited")[0]())
    dropped = list(bundle.provider("train", edges, 2, False, 0, 64, "cited_noedge")[0]())
    reached = []
    for one, two in zip(plain, dropped, strict=True):
        assert torch.equal(one.n_id, two.n_id) and torch.equal(one.index, two.index) and torch.equal(one.attr, two.attr)
        removed = direct_messages(one)
        assert two.n_messages == one.n_messages - int(removed.sum()) and not direct_messages(two).any()
        assert not citing_reaches_cited(two).any()
        # the message cited -> citing is always there (a paper keeps all its references), so one message at least is removed
        assert int(removed[one.n_forward:].sum()) >= len(torch.unique(one.index, dim=1)[0])
        reached.append(citing_reaches_cited(one))
    assert 0 < torch.cat(reached).float().mean() <= 1


def test_controls_train_score_every_edge_and_keep_no_attention(bundle):
    base, _, _ = run(bundle, hops=2, epochs=2)
    again, _, attention = run(bundle, hops=2, epochs=2)
    assert np.array_equal(base["val"], again["val"]) and attention is not None       # the retained model is as before
    for extra in CONTROLS:
        scores, info, attention = run(bundle, hops=2, epochs=2, extra=extra)
        assert attention is None and info["epochs_run"] <= 2, extra
        for split in ("val", "test"):
            assert len(scores[split]) == len(bundle.data.rows[split]) and np.isfinite(scores[split]).all()
        assert not np.allclose(scores["val"], base["val"], atol=1e-5), extra
    # the planted signal is in an edge feature: a model that reads one end of the edge cannot use it
    planted, _, _ = run(bundle, hops=2, epochs=4)
    blind, _, _ = run(bundle, hops=2, epochs=4, extra="cited_noedge")
    data = bundle.data
    assert data.selection_metric(planted["val"]) > data.selection_metric(blind["val"])
    # control 6: without message passing, the control without the counts trains, scores every edge, and differs
    zero, _, none = run(bundle, hops=0, epochs=2)
    plain, info, attention = run(bundle, hops=0, epochs=2, extra="nocounts")
    assert none is None and attention is None and info["message_edges_per_batch"] == 0
    assert len(plain["test"]) == len(data.rows["test"]) and np.isfinite(plain["test"]).all()
    assert not np.allclose(plain["val"], zero["val"], atol=1e-5)


# ---------------------------------------------------------------------- control 5: the citing article removed
def test_without_citing_removes_the_citing_article_from_its_own_subgraph_only():
    # three edges to classify: (10 -> 20), (11 -> 20), (12 -> 21); one sampled subgraph per seed, in the order 1, 0, 2
    batch = HeteroData()
    batch["paper"].n_id = torch.tensor([20, 20, 21, 10, 11, 30, 10, 11, 30, 10])
    batch["paper"].batch = torch.tensor([0, 1, 2, 0, 0, 0, 1, 1, 1, 2])
    batch["paper"].input_id = torch.tensor([1, 0, 2])
    batch["paper"].num_nodes = 10
    batch[CITES].edge_index = torch.tensor([[3, 4, 3, 6, 7, 7, 9], [0, 0, 5, 1, 1, 8, 2]])      # citing -> cited
    batch[CITED_BY].edge_index = torch.tensor([[5, 5, 8], [0, 3, 7]])                           # cited -> citing
    supervised = {"index": torch.tensor([[10, 11, 12], [20, 20, 21]]), "label": torch.tensor([1.0, 0.0, 1.0]),
                  "attr": torch.arange(3.0).repeat(len(FEATURES_11), 1).T.contiguous()}
    out, present = without_citing(batch, supervised)
    # subgraph 0 is the edge (11 -> 20): node 4 goes; subgraph 1 is (10 -> 20): node 6 goes; paper 12 was not sampled
    assert out.edge_index.tolist() == [[3, 3, 7, 7, 9, 5, 5, 8], [0, 5, 1, 8, 2, 0, 3, 7]] and out.n_forward == 5
    assert out.edge_attr[:, 0].tolist() == [1.0] * 5 + [0.0] * 3 and present.tolist() == [True, True, False]
    assert out.index.tolist() == [[0, 1, 2], [0, 1, 2]] and out.position.tolist() == [1, 0, 2]
    assert out.target.tolist() == [1.0, 0.0, 0.0] and out.attr[:, 0].tolist() == [1.0, 0.0, 2.0]
    # paper 10 is the citing article of another edge: in subgraph 0 it stays a neighbour like any other
    assert (out.edge_index == 3).any() and not (out.edge_index == 4).any() and not (out.edge_index == 6).any()
    batch["paper"].n_id[1] = 21                                   # a seed that is not the cited paper of its edge
    with pytest.raises(ValueError, match="graines"):
        without_citing(batch, supervised)


def test_mini_batches_of_control_5_never_let_the_citing_article_reach_the_cited_paper(bundle):
    edges = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    seen, sampled = [], []
    for raw in node_loader(bundle.graph("train"), edges["index"][1], LOADER, shuffle=True, seed=0, batch_size=64, hops=2):
        out, present = without_citing(raw, edges)
        subgraph, n_id = raw["paper"].batch, raw["paper"].n_id
        citing = edges["index"][0][out.position]
        source, target = out.edge_index
        assert torch.equal(subgraph[source], subgraph[target])                       # the subgraphs share no message
        assert not (n_id[source] == citing[subgraph[source]]).any() and not (n_id[target] == citing[subgraph[target]]).any()
        assert torch.equal(n_id[out.index[1]], edges["index"][1][out.position]) and torch.equal(out.index[0], out.index[1])
        seen.append(out.position)
        sampled.append(present)
    assert torch.equal(torch.sort(torch.cat(seen)).values, torch.arange(len(edges["label"])))
    assert 0 < torch.cat(sampled).float().mean() <= 1              # the removal did something
    # cut into sub-batches: the groups cover the same edges, and the weights of a group add up to one
    bundle.loader_cfg = {**LOADER, "disjoint_split": 4}
    try:
        provider, n_batches = cited_batches(bundle.graph("train"), edges, bundle.loader_cfg, 2, True, 0, 64)
        batches = list(provider())
    finally:
        bundle.loader_cfg = LOADER
    assert n_batches == math.ceil(len(edges["label"]) / 64) == sum(batch.last for batch in batches) == sum(batch.first for batch in batches)
    total, size = 0.0, 0
    for batch in batches:
        assert len(batch.position) <= 16 and (total == 0.0) == batch.first
        total, size = total + batch.weight, size + len(batch.position)
        if batch.last:
            assert total == pytest.approx(1.0) and size <= 64
            total, size = 0.0, 0
    whole, _ = cited_batches(bundle.graph("train"), edges, LOADER, 2, True, 0, 64)
    assert all(batch.first and batch.last and batch.weight == 1.0 for batch in whole())
    with pytest.raises(ValueError, match="sous-lots"):
        cited_batches(bundle.graph("train"), edges, {**LOADER, "disjoint_split": 3}, 2, True, 0, 64)


def test_accumulated_sub_batches_give_the_step_of_the_whole_mini_batch():
    torch.manual_seed(0)
    x, n = torch.randn(6, 16), len(FEATURES_11)
    whole = small_batch(torch.randn(2, n))
    whole.index, whole.attr = torch.tensor([[0, 5, 4, 0], [1, 1, 0, 2]]), torch.randn(4, n)
    whole.target, whole.position = torch.tensor([1.0, 0.0, 0.0, 1.0]), torch.arange(4)
    part = lambda rows, **marks: Batch(n_id=whole.n_id, edge_index=whole.edge_index, edge_attr=whole.edge_attr,
                                       index=whole.index[:, rows], attr=whole.attr[rows], target=whole.target[rows],
                                       position=whole.position[rows], n_forward=whole.n_forward, **marks)
    models = [build_gat(16, n, 2, HP) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    for model, batches in zip(models, ([whole], [part([0, 1, 2], first=True, last=False, weight=0.75),
                                                 part([3], first=False, last=True, weight=0.25)]), strict=True):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        for _ in range(2):                                              # two steps: the gradients are reset in between
            for batch in batches:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, batch)[0], batch.target)
                accumulate(optimizer, loss, batch)
    for one, two in zip(models[0].parameters(), models[1].parameters(), strict=True):
        assert torch.allclose(one, two, atol=1e-6)
    assert not torch.allclose(models[0].project.weight, build_gat(16, n, 2, HP).project.weight)


# ====================================================================== attention
def test_reference_attention_picks_the_message_from_the_cited_to_the_citing_paper():
    # nodes: 0 citing; 1, 2, 3 its references; 4 a paper citing 0. Forward edges citing -> cited, then their inverse.
    forward = torch.tensor([[0, 0, 0, 4], [1, 2, 3, 0]])
    batch = Batch(n_id=torch.arange(5), edge_index=torch.cat([forward, forward.flip(0)], dim=1), edge_attr=torch.zeros(8, 2),
                  index=torch.tensor([[0, 0], [2, 3]]), attr=torch.zeros(2, 11), target=torch.zeros(2),
                  position=torch.arange(2), n_forward=4)
    alpha = torch.tensor([.9, .8, .7, .6, .10, .30, .20, .5])            # last four: 1->0, 2->0, 3->0, 0->4
    out = reference_attention(batch, alpha)
    assert torch.allclose(out["weight"], torch.tensor([.30, .20]))        # the messages 2 -> 0 and 3 -> 0
    assert torch.allclose(out["share"], torch.tensor([.30, .20]) / .60)   # among what 0 receives from its references
    assert out["n_references"].tolist() == [3, 3]
    missing = Batch(**{**batch.__dict__, "index": torch.tensor([[4], [1]])})
    with pytest.raises(ValueError, match="message"):
        reference_attention(missing, alpha)


def test_attention_of_the_model_covers_the_whole_reference_list(world, bundle):
    """Every test edge gets a weight; the shares of an article sum to at most 1, and the number of references is the
    number of citations of the article visible at the test view."""
    _, _, attention = run(bundle, hops=1, epochs=1)
    attention = attention["test"]
    index = supervised_edges(bundle.store, "test")["index"].numpy()
    assert (attention["weight"] > 0).all() and (attention["weight"] <= 1).all()
    assert (attention["share"] > 0).all() and (attention["share"] <= 1 + 1e-6).all()
    out_degree = np.bincount(visible_edges(bundle.store, "cites", "test")[0].numpy(), minlength=bundle.store["num_nodes"]["paper"])
    assert np.array_equal(attention["n_references"].astype(int), out_degree[index[0]])
    totals = pd.Series(attention["share"]).groupby(index[0]).sum()
    assert (totals <= 1 + 1e-4).all() and totals.max() > 0.5


def test_restrict_keeps_the_order_of_the_supervised_edges(world):
    edges = supervised_edges(world["store"], "val")
    part = restrict(edges, edges["in_main_set"])
    assert part["in_main_set"].all() and part["index"].shape == (2, int(edges["in_main_set"].sum()))
    assert torch.equal(part["rows"], edges["rows"][edges["in_main_set"]]) and part["attr"].shape[1] == edges["attr"].shape[1]


# ====================================================================== GATv2
def test_gatv2_trains_with_the_same_code_and_gives_aligned_attention(world, bundle):
    scores, info, attention = run(bundle, hops=1, epochs=3, conv="gatv2")
    assert info["val_main_metric"] > 2 * float(bundle.data.main_sets["val"].y.mean())
    base, _, _ = run(bundle, hops=1, epochs=3)
    assert not np.allclose(scores["val"], base["val"], atol=1e-5)          # another layer, other scores
    for split in ("val", "test"):
        weights = attention[split]
        assert len(weights["weight"]) == len(bundle.data.rows[split]) and (weights["weight"] > 0).all()
        assert (weights["share"] > 0).all() and (weights["share"] <= 1 + 1e-6).all()
    index = supervised_edges(bundle.store, "test")["index"].numpy()
    out_degree = np.bincount(visible_edges(bundle.store, "cites", "test")[0].numpy(), minlength=bundle.store["num_nodes"]["paper"])
    assert np.array_equal(attention["test"]["n_references"].astype(int), out_degree[index[0]])


def test_attention_files_keep_both_splits_and_every_seed(tmp_path, monkeypatch, bundle):
    from citation_relevance.models import gat

    monkeypatch.setattr(gat, "ROOT", tmp_path)
    cfg = {"evaluation": {"scores_dir": "scores"}}
    rows = {split: bundle.data.rows[split] for split in ("val", "test")}
    rng = np.random.default_rng(0)
    make = lambda: {split: {name: rng.random(len(rows[split])) + 1 for name in ATTENTION} for split in rows}
    first, second = make(), make()
    save_attention(cfg, "toy", {0: first}, rows, keep_existing=True)
    save_attention(cfg, "toy", {1: second}, rows, keep_existing=True)      # a seed added later
    path = gat.attention_file(cfg, "toy")
    for split, edges in rows.items():
        loaded = load_attention(path, edges, split)
        assert sorted(loaded) == [0, 1]
        assert np.allclose(loaded[0]["weight"], first[split]["weight"]) and np.allclose(loaded[1]["share"], second[split]["share"])
    assert gat.has_validation_attention(cfg, "toy", [0, 1]) and not gat.has_validation_attention(cfg, "toy", [0, 2])
    assert not gat.has_validation_attention(cfg, "absent", [0])


def test_attention_separation_takes_the_better_direction_per_category():
    rng = np.random.default_rng(0)
    n = 3000
    y, category = (rng.random(n) < 0.2).astype(np.int64), rng.integers(0, 3, size=n)
    data = EvalSet(rows=np.arange(n), y=y, category=category, article=rng.integers(0, 50, size=n), n_articles=50)
    relative = rng.normal(size=n) + np.where(category == 0, 1.5, np.where(category == 1, -1.5, 0.0)) * y
    attention = {0: {"weight": np.ones(n), "share": np.exp(relative) / 10, "n_references": np.full(n, 10.0)}}
    out = attention_separation(attention, data, np.ones(n, dtype=bool))
    auc = out["auc_roc_high_is_irrelevant"]
    assert auc["facile"] > 0.8 and auc["dur"] < 0.2 and abs(auc["tres_dur"] - 0.5) < 0.05     # high, low, no signal
    assert out["separation"] == pytest.approx(np.mean([auc["facile"], 1 - auc["dur"], max(auc["tres_dur"], 1 - auc["tres_dur"])]))


def test_gatv2_goes_deeper_on_a_better_validation_metric_or_a_clearly_better_attention():
    rule = lambda gat, v2, sep_gat, sep_v2: gatv2_decision({"gat": gat, "gatv2": v2}, {"gat": sep_gat, "gatv2": sep_v2}, 0.05)
    assert rule(0.75, 0.76, 0.55, 0.55) == {"better_validation_metric": True, "clearly_better_attention": False,
                                            "attention_margin": 0.05, "go_deeper": True}
    assert rule(0.75, 0.74, 0.55, 0.61)["go_deeper"] and rule(0.75, 0.74, 0.55, 0.61)["clearly_better_attention"]
    assert not rule(0.75, 0.74, 0.55, 0.59)["go_deeper"]               # worse metric, attention better by less than the margin
    assert not rule(0.75, 0.75, 0.60, 0.55)["go_deeper"]
