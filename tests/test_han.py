"""Tests of the HAN edge classifier on the synthetic world: metapaths, citation-only variant, attention weights."""

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse
from test_gat import CPU, HP, LOADER, SPACE, make_bundle
from test_graph import build_world

from citation_relevance.graph.build import (
    CITED_BY,
    CITES,
    LEVELS,
    METAPATHS,
    VIEWS,
    build_nearest_metapaths,
    metapaths_file,
    nearest_metapath,
    supervised_edges,
    visible_edges,
)
from citation_relevance.models import han
from citation_relevance.models.gat import ARCHITECTURES, ATTENTION, GraphData, model_name, search, train
from citation_relevance.models.han import (
    CITATIONS,
    RELATION_KEYS,
    RELATIONS,
    DetailedHANConv,
    EdgeHAN,
    JointHANConv,
    beats_tolerance,
    empty_relations,
    gap_threshold,
    han_batches,
    relations_of,
    second_test_needed,
    with_self_loops,
)

NAMES = [RELATION_KEYS[relation] for relation in RELATIONS]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("han"))


def with_metapaths(world, metapaths=None, eval_splits=("val", "test"), store=None):
    bundle = make_bundle(store or world["store"], world["x"], eval_splits=eval_splits)
    bundle._metapaths = dict(metapaths or world["metapaths"])
    return bundle


@pytest.fixture(scope="module")
def bundle(world):
    return with_metapaths(world)


def run(bundle, hops=1, seed=0, extra="none", epochs=3, eval_splits=("val", "test"), **kwargs):
    return train(HP, hops, seed, bundle, CPU, epochs, 2, 64, eval_splits=eval_splits, extra=extra, conv="han", **kwargs)


def first_batch(bundle, split="val", hops=2, extra="none"):
    provider, _ = han_batches(bundle, split, supervised_edges(bundle.store, split), hops, False, 0, 64, extra)
    return next(iter(provider()))


# ====================================================================== names, relations, mini-batches
def test_names_and_relations():
    assert model_name(2, conv="han") == "han_2" and model_name(3, "pp", "han") == "han_3_pp"
    assert ARCHITECTURES["han"].family == "han" and ARCHITECTURES["gat"].family == "gat"
    assert relations_of("pp") == CITATIONS == (CITES, CITED_BY) and len(relations_of("none")) == 5
    assert NAMES == ["cited_by", "references", "pap", "psp", "ptp"]
    assert EdgeHAN(16, 11, 2, 16, 2, 0.0, 8).relations == RELATIONS and EdgeHAN(16, 11, 1, 16, 2, 0.0, 8, CITATIONS).relations == CITATIONS


@pytest.mark.parametrize("view", VIEWS)
def test_a_mini_batch_only_holds_metapath_edges_visible_at_its_view(world, bundle, view):
    batch = first_batch(bundle, view) if view != "train" else first_batch(bundle, "train")
    n_id = batch.n_id.numpy()
    assert set(batch.edges) == set(RELATIONS) and batch.n_messages == sum(e.shape[1] for e in batch.edges.values())
    for name, index in world["metapaths"][view].items():
        allowed = set(zip(*index.numpy().tolist(), strict=True))
        src, dst = batch.edges[("paper", name, "paper")].numpy()
        assert set(zip(n_id[src].tolist(), n_id[dst].tolist(), strict=True)) <= allowed, name
    visible = set(zip(*visible_edges(world["store"], "cites", view).numpy().tolist(), strict=True))
    src, dst = batch.edges[CITES].numpy()
    assert set(zip(n_id[src].tolist(), n_id[dst].tolist(), strict=True)) <= visible
    only = first_batch(bundle, view, extra="pp")
    assert set(only.edges) == set(CITATIONS)


# ====================================================================== the layer and its attention weights
def test_detailed_layer_gives_the_output_and_the_semantic_weights_of_hanconv(bundle):
    torch.manual_seed(0)
    batch = first_batch(bundle)
    conv = DetailedHANConv(16, 16, (["paper"], list(RELATIONS)), heads=4).eval()
    h = torch.randn(len(batch.n_id), 16)
    with torch.no_grad():
        expected, semantic = conv({"paper": h}, batch.edges, return_semantic_attention_weights=True)
        out, detail = conv.detailed(h, batch.edges, CITED_BY)
    assert torch.allclose(out, expected["paper"], atol=1e-6)
    assert torch.allclose(detail["semantic"], semantic["paper"], atol=1e-6) and detail["semantic"].sum() == pytest.approx(1)
    per_node = detail["semantic_per_node"]                              # what each node would get on its own
    assert per_node.shape == (len(RELATIONS), len(batch.n_id)) and torch.allclose(per_node.sum(dim=0), torch.ones(len(batch.n_id)))
    src, dst = batch.edges[CITED_BY]
    totals = torch.zeros(len(batch.n_id)).scatter_add(0, dst, detail["alpha"])
    assert torch.allclose(totals[torch.unique(dst)], torch.ones(len(torch.unique(dst))), atol=1e-5)   # sums to 1 per article
    assert detail["alpha"].shape == (src.shape[0],) and (detail["alpha"] > 0).all()


def test_neighbour_attention_reproduces_the_output_of_a_one_relation_layer(bundle):
    """With one head and one relation, the layer output is relu(sum of alpha * projected neighbour)."""
    torch.manual_seed(1)
    batch = first_batch(bundle)
    conv = DetailedHANConv(16, 16, (["paper"], [CITED_BY]), heads=1).eval()
    h = torch.randn(len(batch.n_id), 16)
    edges = {CITED_BY: batch.edges[CITED_BY]}
    with torch.no_grad():
        out, detail = conv.detailed(h, edges, CITED_BY)
        projected = conv.proj["paper"](h)
        src, dst = edges[CITED_BY]
        rebuilt = torch.zeros_like(projected).index_add(0, dst, detail["alpha"].unsqueeze(1) * projected[src])
    assert torch.allclose(out, torch.relu(rebuilt), atol=1e-5) and detail["semantic"].tolist() == [1.0]


# ====================================================================== training
def test_han_learns_scores_every_edge_and_is_seeded(bundle):
    data = bundle.data
    scores, info, attention = run(bundle, hops=2, epochs=4)
    assert info["val_main_metric"] > 2 * float(data.main_sets["val"].y.mean())
    for split in ("val", "test"):
        assert len(scores[split]) == len(data.rows[split]) > len(data.main_sets[split].rows)
        assert np.isfinite(scores[split]).all() and scores[split].min() >= 0 and scores[split].max() <= 1
        weights = attention[split]
        assert set(weights) == {*ATTENTION, *[f"{end}_{name}" for end in ("citing", "cited") for name in NAMES]}
        for end in ("citing", "cited"):                                  # per-node semantic weights of an end sum to 1
            assert np.allclose(sum(weights[f"{end}_{name}"] for name in NAMES), 1, atol=1e-5)
        layers = info["logs"][split]
        assert list(layers) == ["layer_1", "layer_2"]
        assert all(set(layer) == set(NAMES) and sum(layer.values()) == pytest.approx(1, abs=1e-5) for layer in layers.values())
    assert info["train_edges"] == len(data.fit_rows) and info["message_edges_per_batch"] > 0
    again, _, _ = run(bundle, hops=2, epochs=4)
    other, _, _ = run(bundle, hops=2, epochs=4, seed=1)
    assert np.allclose(scores["val"], again["val"], atol=1e-6) and not np.allclose(scores["val"], other["val"], atol=1e-6)


def test_reference_attention_of_the_han_sums_to_one_over_the_reference_list(bundle):
    _, _, attention = run(bundle, hops=1, epochs=1)
    weights = attention["test"]
    index = supervised_edges(bundle.store, "test")["index"].numpy()
    out_degree = np.bincount(visible_edges(bundle.store, "cites", "test")[0].numpy(), minlength=bundle.store["num_nodes"]["paper"])
    assert np.array_equal(weights["n_references"].astype(int), out_degree[index[0]])
    assert np.allclose(weights["share"], weights["weight"], atol=1e-5)      # the relation only holds the references
    totals = pd.Series(weights["weight"]).groupby(index[0]).sum()
    assert (totals <= 1 + 1e-4).all() and totals.max() > 0.5


def test_supervision_stops_at_the_main_set(world, bundle):
    store = copy.copy(world["store"])
    sup = dict(bundle.store["supervised"])
    outside = (sup["split"] == LEVELS["train"]) & ~sup["in_main_set"]
    label = sup["label"].clone()
    label[outside] = 1 - label[outside]
    sup["label"] = label
    store["supervised"] = sup
    flipped = GraphData.from_parts(store, bundle.data, world["x"], LOADER, ("val", "test"), world["metapaths"])
    a, _, _ = run(bundle, epochs=2)
    b, _, _ = run(flipped, epochs=2)
    assert outside.sum() > 0 and np.allclose(a["val"], b["val"], atol=1e-6) and np.allclose(a["test"], b["test"], atol=1e-6)


def test_citation_only_variant_does_not_read_the_metadata_metapaths(world, bundle):
    """Shuffling the targets of every metadata metapath leaves the citation-only HAN unchanged, not the full HAN."""
    generator = torch.Generator().manual_seed(0)
    scrambled = {view: {name: torch.stack([index[0], index[1][torch.randperm(index.shape[1], generator=generator)]])
                        for name, index in by_name.items()} for view, by_name in world["metapaths"].items()}
    other = with_metapaths(world, scrambled)
    only, info, attention = run(bundle, hops=2, extra="pp")
    only_other, _, _ = run(other, hops=2, extra="pp")
    assert np.array_equal(only["val"], only_other["val"]) and np.array_equal(only["test"], only_other["test"])
    assert set(info["logs"]["test"]["layer_1"]) == {"cited_by", "references"}
    assert {name for name in attention["test"] if name.startswith("citing_")} == {"citing_cited_by", "citing_references"}
    full, _, _ = run(bundle, hops=2)
    full_other, _, _ = run(other, hops=2)
    assert not np.allclose(full["val"], full_other["val"], atol=1e-5)
    assert not np.allclose(full["val"], only["val"], atol=1e-5)


def test_search_never_loads_the_test_split(world):
    only_val = with_metapaths(world, eval_splits=("val",))
    with pytest.raises(RuntimeError, match="test"):
        only_val.metapaths("test")
    cfg = {"batch_size": 64, "search": {"hops": 1, "n_trials": 2, "timeout_seconds": 600, "max_epochs": 2, "patience": 1,
                                        "train_fraction": 0.5, "sampler_seed": 0, "pruner_startup_trials": 5, "space": SPACE}}
    result = search(cfg, only_val, CPU, seed=0, conv="han")
    assert result["trials_run"] == 2 and set(result["best_params"]) == set(HP)
    with pytest.raises(AssertionError, match="test split"):
        search(cfg, with_metapaths(world), CPU, seed=0, conv="han")


# ====================================================================== diagnostics of phase 8b
PP_VARIANTS = ("pp_loops", "pp_gathp", "pp_joint")


def test_diagnostic_names_relations_and_mini_batches(bundle):
    assert [model_name(2, extra, "han") for extra in PP_VARIANTS] == ["han_2_pp_loops", "han_2_pp_gathp", "han_2_pp_joint"]
    assert model_name(1, "nearest", "han") == "han_1_nearest" and model_name(0, "none", "han") == "han_0"
    assert all(relations_of(extra) == CITATIONS for extra in PP_VARIANTS) and relations_of("nearest") == RELATIONS
    base = first_batch(bundle, extra="pp")
    for extra in PP_VARIANTS:                                  # the same mini-batches as the citation-only HAN
        other = first_batch(bundle, extra=extra)
        assert torch.equal(other.n_id, base.n_id) and torch.equal(other.index, base.index)
        assert all(torch.equal(other.edges[relation], base.edges[relation]) for relation in CITATIONS)
    build = ARCHITECTURES["han"].build
    flags = {extra: (model.self_loops, isinstance(model.convs[0], JointHANConv))
             for extra in ("pp", *PP_VARIANTS) for model in [build(16, 11, 1, HP, extra)]}
    assert flags == {"pp": (False, False), "pp_loops": (True, False), "pp_gathp": (False, False), "pp_joint": (True, True)}


def test_depth_zero_han_is_the_projection_and_the_classifier_of_the_gat(bundle):
    """Without any layer the HAN is the same code as ``gat_0``: the two only differ by their hyper-parameters."""
    scores, info, attention = train(HP, 0, 0, bundle, CPU, 3, 2, 64, eval_splits=("val", "test"), conv="han")
    same, _, _ = train(HP, 0, 0, bundle, CPU, 3, 2, 64, eval_splits=("val", "test"), conv="gat")
    assert attention is None and info["message_edges_per_batch"] == 0 and "logs" not in info
    assert np.allclose(scores["val"], same["val"], atol=1e-6) and len(scores["test"]) == len(bundle.data.rows["test"])
    wider, _, _ = train({**HP, "classifier_width": 32}, 0, 0, bundle, CPU, 3, 2, 64, eval_splits=("val", "test"), conv="han")
    assert not np.allclose(scores["val"], wider["val"], atol=1e-6)


def test_a_self_loop_keeps_the_node_in_the_aggregation_of_a_relation(bundle):
    torch.manual_seed(2)
    batch = first_batch(bundle, extra="pp")
    n, given = len(batch.n_id), batch.edges[CITED_BY]
    looped = with_self_loops(given, n)
    assert torch.equal(looped[:, :given.shape[1]], given) and torch.equal(looped[:, given.shape[1]:], torch.arange(n).repeat(2, 1))
    conv = DetailedHANConv(16, 16, (["paper"], [CITED_BY]), heads=1).eval()
    h = torch.randn(n, 16)
    with torch.no_grad():
        plain, _ = conv.detailed(h, {CITED_BY: given}, CITED_BY)
        out, detail = conv.detailed(h, {CITED_BY: looped}, CITED_BY)
        own = torch.relu(conv.proj["paper"](h))
    alone = torch.ones(n, dtype=torch.bool)
    alone[given[1]] = False                                              # nodes that receive nothing through this relation
    assert alone.sum() > 0 and (plain[alone] == 0).all()                 # without the loop: a zero vector
    assert torch.allclose(out[alone], own[alone], atol=1e-6) and (out[alone] != 0).any()
    totals = torch.zeros(n).scatter_add(0, looped[1], detail["alpha"])
    assert torch.allclose(totals, torch.ones(n), atol=1e-5)              # the loop is one of the neighbours of the softmax
    neighbours = torch.zeros(n).scatter_add(0, given[1], detail["alpha"][:given.shape[1]])
    assert (neighbours[~alone] < 1).all() and (neighbours[~alone] > 0).all()


def test_joint_layer_has_one_softmax_over_the_edges_of_both_directions(bundle):
    torch.manual_seed(3)
    batch = first_batch(bundle, extra="pp")
    n = len(batch.n_id)
    edges = {relation: with_self_loops(batch.edges[relation], n) for relation in CITATIONS}
    conv = JointHANConv(16, 16, (["paper"], list(CITATIONS)), heads=1).eval()
    h = torch.randn(n, 16)
    with torch.no_grad():
        out, detail = conv.detailed(h, edges, CITED_BY)
        assert torch.allclose(conv({"paper": h}, edges)["paper"], out, atol=1e-6)
        projected = conv.proj["paper"](h)
        logit = {relation: torch.nn.functional.leaky_relu(
            (projected * conv.lin_src["__".join(relation)][0]).sum(-1)[index[0]]
            + (projected * conv.lin_dst["__".join(relation)][0]).sum(-1)[index[1]], 0.2) for relation, index in edges.items()}
        both = torch.unique(torch.cat([batch.edges[CITES][1], batch.edges[CITED_BY][1]]))[:5]      # nodes with real neighbours
        for node in both.tolist():                                       # rebuilt by hand, node by node
            incoming = [(relation, torch.nonzero(index[1] == node).squeeze(1)) for relation, index in edges.items()]
            weights = torch.softmax(torch.cat([logit[relation][at] for relation, at in incoming]), dim=0)
            sources = torch.cat([edges[relation][0][at] for relation, at in incoming])
            assert torch.allclose(out[node], torch.relu((weights.unsqueeze(1) * projected[sources]).sum(dim=0)), atol=1e-5)
    per_node = detail["semantic_per_node"]                               # share of the attention given to each relation
    assert per_node.shape == (2, n) and torch.allclose(per_node.sum(dim=0), torch.ones(n), atol=1e-5)
    assert detail["semantic"].sum() == pytest.approx(1, abs=1e-5) and detail["alpha"].shape == (edges[CITED_BY].shape[1],)
    assert (torch.zeros(n).scatter_add(0, edges[CITED_BY][1], detail["alpha"]) < 1).all()


@pytest.mark.parametrize("extra", ["pp_loops", "pp_joint"])
def test_loop_variants_train_and_keep_the_attention_on_the_references(bundle, extra):
    scores, info, attention = run(bundle, hops=2, extra=extra, epochs=2)
    plain, plain_info, _ = run(bundle, hops=2, extra="pp", epochs=2)
    assert np.isfinite(scores["val"]).all() and not np.allclose(scores["val"], plain["val"], atol=1e-5)
    assert info["message_edges_per_batch"] == plain_info["message_edges_per_batch"]        # loops are added in the model
    for split in ("val", "test"):
        weights, layers = attention[split], info["logs"][split]
        assert all(set(layer) == {"cited_by", "references"} and sum(layer.values()) == pytest.approx(1, abs=1e-4)
                   for layer in layers.values())
        assert np.allclose(weights["citing_cited_by"] + weights["citing_references"], 1, atol=1e-5)
        index = supervised_edges(bundle.store, split)["index"].numpy()
        out_degree = np.bincount(visible_edges(bundle.store, "cites", split)[0].numpy(), minlength=bundle.store["num_nodes"]["paper"])
        assert np.array_equal(weights["n_references"].astype(int), out_degree[index[0]])    # the loop is not a reference
        assert (weights["weight"] < weights["share"]).all()                                # the loop takes part of the softmax
        assert (pd.Series(weights["share"]).groupby(index[0]).sum() <= 1 + 1e-3).all()   # float32 sums


def test_nearest_metapath_neighbours_are_visible_share_an_entity_and_are_the_nearest(world):
    store, cap = world["store"], 5
    x = torch.nn.functional.normalize(world["x"], dim=1)
    similarity, n, level = (x @ x.T).numpy(), store["num_nodes"]["paper"], store["paper_level"].numpy()
    for view in VIEWS:
        visible = level <= LEVELS[view]
        for name in ("psp", "ptp"):
            papers, entities = store["edges"][METAPATHS[name]]["index"].numpy()
            index, stats = nearest_metapath(papers, entities, visible, x, cap, block_cells=64)      # several blocks per entity
            whole, _ = nearest_metapath(papers, entities, visible, x, cap)
            assert torch.equal(index, whole)
            neighbour, target = index.numpy()
            assert visible[neighbour].all() and visible[target].all() and (neighbour != target).all()
            assert len(np.unique(target.astype(np.int64) * n + neighbour)) == len(target) == stats["edges"]
            keep = visible[papers]
            incidence = sparse.csr_matrix((np.ones(int(keep.sum())), (papers[keep], entities[keep])), shape=(n, int(entities.max()) + 1))
            shared = (incidence @ incidence.T).tolil()
            shared.setdiag(0)
            shared = shared.tocsr()
            shared.eliminate_zeros()
            assert set(np.unique(target).tolist()) == set(np.flatnonzero(np.diff(shared.indptr)).tolist())
            for paper in np.unique(target)[:60].tolist():
                candidates = shared.indices[shared.indptr[paper]:shared.indptr[paper + 1]]
                expected = candidates[np.argsort(-similarity[paper, candidates])][:cap]
                assert set(neighbour[target == paper].tolist()) == set(expected.tolist()), (view, name, paper)


def test_nearest_files_keep_the_other_metapaths_and_feed_the_han(world, tmp_path):
    x = torch.nn.functional.normalize(world["x"], dim=1)
    paths, summary = build_nearest_metapaths(world["store"], world["metapaths"], x, 5, ["psp", "ptp"])
    for view in VIEWS:
        assert torch.equal(paths[view]["pap"], world["metapaths"][view]["pap"])
        for name in ("psp", "ptp"):
            assert not torch.equal(paths[view][name], world["metapaths"][view][name])
            assert summary[view][name]["mean_cosine"] > summary[view][name]["mean_cosine_random"]
    assert metapaths_file(tmp_path, "val").name == "metapaths_val.pt"
    assert metapaths_file(tmp_path, "val", "nearest").name == "metapaths_nearest_val.pt"
    bundle = with_metapaths(world)
    bundle._nearest = paths
    batch, n_id = first_batch(bundle, "val", extra="nearest"), None
    n_id = batch.n_id.numpy()
    for name in ("pap", "psp", "ptp"):
        allowed = set(zip(*paths["val"][name].numpy().tolist(), strict=True))
        src, dst = batch.edges[("paper", name, "paper")].numpy()
        assert len(src) > 0 and set(zip(n_id[src].tolist(), n_id[dst].tolist(), strict=True)) <= allowed, name
    only_val = with_metapaths(world, eval_splits=("val",))
    with pytest.raises(RuntimeError, match="test"):
        only_val.metapaths("test", "nearest")


def test_empty_relations_are_counted_on_the_main_set_in_the_view_of_the_split(world):
    store = world["store"]
    stats = empty_relations(store)
    assert set(stats) == {"train", "val"}
    for split, values in stats.items():
        edges = supervised_edges(store, split)
        citing = edges["index"][0][edges["in_main_set"]].numpy()
        cited_in_view = set(visible_edges(store, "cites", split)[1].numpy().tolist())
        assert values["edges"] == len(citing) > 0 and values["self_citations_in_view"] == 0
        assert values["citing_without_citer"] == pytest.approx(np.mean([c not in cited_in_view for c in citing.tolist()]))
        # an edge to classify is visible in its own view: its citing end has a reference, its cited end a citing paper
        assert values["citing_without_reference"] == 0 and values["cited_without_citer"] == 0


def test_decision_rules_of_the_diagnostics(monkeypatch, tmp_path):
    assert gap_threshold(0.70, 0.80, 0.5) == pytest.approx(0.75)
    assert second_test_needed({"loops": False, "gat_hp": False})
    assert not second_test_needed({"loops": True, "gat_hp": False}) and not second_test_needed({"loops": False, "gat_hp": True})
    assert beats_tolerance([0.74, 0.75, 0.76], [0.72, 0.73, 0.74])["go_deeper"]
    close = beats_tolerance([0.731, 0.727, 0.736], [0.728, 0.730, 0.729])
    assert not close["go_deeper"] and close["tolerance"] == pytest.approx(np.std([0.731, 0.727, 0.736]))
    # the second architecture test only trains when neither of the first two variants reached the threshold
    monkeypatch.setattr(han, "diagnostics_path", lambda cfg_all: tmp_path / "diagnostics.json")
    trained = []
    monkeypatch.setattr(han, "run_gap_variant", lambda cfg_all, key, extra, purpose: (
        trained.append(extra), han.record(cfg_all, key, {"model": extra, "reached": False})))
    with pytest.raises(SystemExit, match="d'abord"):
        han.run_diag_second({})
    for reached in ({"loops": True, "gat_hp": False}, {"loops": False, "gat_hp": True}):
        for key, value in reached.items():
            han.record({}, key, {"reached": value})
        han.run_diag_second({})
        assert trained == [] and han.read_diagnostics({})["second"] == {"run": False, "reached_before": reached}
    for key in ("loops", "gat_hp"):
        han.record({}, key, {"reached": False})
    han.run_diag_second({})
    assert trained == ["pp_joint"] and han.read_diagnostics({})["second"]["run"] is True


# ====================================================================== full HAN with self-loops (phase 9)
def test_full_han_with_self_loops_reads_five_relations_on_the_mini_batches_of_the_full_han(bundle):
    assert model_name(2, "loops", "han") == "han_2_loops" and relations_of("loops") == RELATIONS
    model = ARCHITECTURES["han"].build(16, 11, 2, HP, "loops")
    assert model.self_loops and not isinstance(model.convs[0], JointHANConv) and model.relations == RELATIONS
    base, other = first_batch(bundle), first_batch(bundle, extra="loops")
    assert torch.equal(other.n_id, base.n_id) and torch.equal(other.index, base.index)
    assert all(torch.equal(other.edges[relation], base.edges[relation]) for relation in RELATIONS)
    plain, _, _ = run(bundle, hops=2)
    looped, info, attention = run(bundle, hops=2, extra="loops")
    assert not np.allclose(plain["val"], looped["val"], atol=1e-5)                 # the loops change the model
    assert set(info["logs"]["test"]["layer_2"]) == set(NAMES) and set(ATTENTION) <= set(attention["test"])
    assert np.isfinite(looped["test"]).all() and len(looped["test"]) == len(bundle.data.rows["test"])


def test_reference_choice_needs_more_than_the_tolerance_between_seeds():
    adopted = han.reference_choice([0.745, 0.747, 0.749], [0.731, 0.734, 0.736])
    assert adopted["adopted"] and adopted["difference"] == pytest.approx(0.747 - np.mean([0.731, 0.734, 0.736]))
    kept = han.reference_choice([0.735, 0.731, 0.739], [0.731, 0.734, 0.736])
    assert not kept["adopted"] and kept["tolerance"] == pytest.approx(np.std([0.735, 0.731, 0.739]))


def test_the_best_han_is_a_known_variant_compared_with_the_standard_han_on_both_sets_of_seeds():
    from citation_relevance.utils.config import load_config

    assert load_config()["han"]["best"] in han.VARIANTS
    best = {0: 0.745, 1: 0.747, 2: 0.749, 3: 0.730, 4: 0.729}
    standard = {0: 0.731, 1: 0.734, 2: 0.736, 3: 0.735, 4: 0.734}
    entry = han.best_entry("han_2_x", "han_2", best, standard, [0, 1, 2], [0, 1, 2, 3, 4])
    assert entry["best_model"] == "han_2_x" and entry["standard_model"] == "han_2" and entry["decided_by"] == "user"
    decided, completed = entry["decision"], entry["every_seed"]
    assert decided["seeds"] == [0, 1, 2] and decided["val"] == {"han_2_x": [0.745, 0.747, 0.749], "han_2": [0.731, 0.734, 0.736]}
    assert decided["beyond_tolerance"] and decided["difference"] == pytest.approx(0.747 - np.mean([0.731, 0.734, 0.736]))
    # the two added seeds are counted on every seed only: here they bring the gap back under the tolerance
    assert completed["seeds"] == [0, 1, 2, 3, 4] and not completed["beyond_tolerance"]
    assert completed["tolerance"] == pytest.approx(np.std(list(best.values())))
    assert completed["val_mean"]["han_2"] == pytest.approx(np.mean(list(standard.values())))


def test_a_model_without_the_references_relation_records_no_attention_on_the_references(bundle):
    batch = first_batch(bundle, hops=1)
    model = EdgeHAN(16, 11, 1, 16, 2, 0.0, 8, relations=RELATIONS[2:], self_loops=True).eval()
    with torch.no_grad():
        logits, per_edge = model(bundle.x, batch, attention=True)
    assert logits.shape == batch.target.shape and "weight" not in per_edge
    assert {name for name in per_edge if name.startswith("citing_")} == {f"citing_{name}" for name in METAPATHS}
