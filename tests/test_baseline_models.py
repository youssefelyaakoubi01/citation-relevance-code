"""Tests of the graph-free models on synthetic data: they learn, they select on validation only, they are seeded."""

import numpy as np
import pytest
import torch

from citation_relevance.eval.metrics import EvalSet, main_metric
from citation_relevance.features.edge_features import EXTRA_FEATURES, FEATURES_11, METADATA, STRUCTURE, TEXT
from citation_relevance.models.baselines import fit_boosting, fit_logistic, grid, predict, select
from citation_relevance.models.common import ModelData
from citation_relevance.models.mlp import MLP, SEARCHED, VARIANTS, Inputs, search, train
from citation_relevance.models.mlp import predict as mlp_predict

CPU = torch.device("cpu")
HP = {"layers": 2, "width": 32, "dropout": 0.0, "lr": 3e-3, "weight_decay": 0.0, "batch_size": 256}
SPACE = {"layers": [1, 2], "width": [16, 32], "dropout": [0.0], "lr": [1e-3, 3e-3], "weight_decay": [0.0], "batch_size": [256]}


def make_world(n=6000, n_papers=400, dim=16, seed=0, with_test=True, main_share=1.0):
    """Edges whose label depends on feature 0 and on how close the two embeddings are; three splits.

    With ``main_share`` below 1, only that share of the edges is in the main set."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(np.float32)                       # 1 = irrelevant reference
    x = rng.normal(size=(n, len(FEATURES_11))).astype(np.float32)
    x[:, 0] -= 1.5 * y                                                  # lower similarity for irrelevant references
    # papers belong to clusters; a relevant reference stays in the cluster of the citing article, an irrelevant one leaves it
    n_clusters = 8
    cluster = np.arange(n_papers) % n_clusters
    centres = rng.normal(size=(n_clusters, dim))
    embeddings = (centres[cluster] + 0.3 * rng.normal(size=(n_papers, dim))).astype(np.float32)
    citing = rng.integers(0, n_papers, size=n)
    shift = np.where(y == 1, rng.integers(1, n_clusters, size=n), 0)
    cited = ((cluster[citing] + shift) % n_clusters) + n_clusters * rng.integers(0, n_papers // n_clusters, size=n)
    split = rng.choice(["train", "val", "test"], size=n, p=[0.6, 0.15, 0.25])
    rows = {name: np.flatnonzero(split == name) for name in ("train", "val", "test")}
    sets = {}
    for name in ("val", "test") if with_test else ("val",):
        r = rows[name]
        sets[name] = EvalSet(rows=r, y=y[r].astype(np.int64), category=rng.integers(0, 3, size=len(r)),
                             article=rng.integers(0, 60, size=len(r)), n_articles=60)
    if not with_test:
        x[rows.pop("test")] = np.nan
    main = np.random.default_rng(seed + 100).random(n) < main_share
    data = ModelData(x=x, y=y, index=np.stack([citing, cited]), rows=rows, sets=sets, feature_names=list(FEATURES_11),
                     main=main)
    return data, torch.nn.functional.normalize(torch.from_numpy(embeddings), dim=1)


# ====================================================================== references
def test_logistic_regression_and_boosting_learn_and_score_irrelevance():
    data, _ = make_world()
    columns = list(range(10))
    for fit, params in ((fit_logistic, {"C": 1}), (fit_boosting, {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 50})):
        score = predict(fit(data, columns, params), data, columns, "val")
        assert score.min() >= 0 and score.max() <= 1
        assert main_metric(score, data.sets["val"]) > 0.4 > data.y.mean()          # far above the 15 % of a random score
        assert score[data.sets["val"].y == 1].mean() > score[data.sets["val"].y == 0].mean()   # high score = irrelevant


def test_grid_selection_uses_validation_and_refuses_the_test_split():
    assert grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
    search_data, _ = make_world(with_test=False)
    params, trials = select(fit_logistic, {"C": [0.001, 1]}, search_data, list(range(10)))
    assert len(trials) == 2 and params == max(trials, key=lambda t: t["val_main_metric"])["params"]
    full, _ = make_world(with_test=True)
    with pytest.raises(AssertionError, match="test split"):
        select(fit_logistic, {"C": [1]}, full, list(range(10)))


def test_boosting_changes_with_the_seed_only_when_it_is_random():
    data, _ = make_world()
    columns, params = list(range(11)), {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 30}
    a = predict(fit_boosting(data, columns, params, seed=0), data, columns, "val")
    assert np.array_equal(a, predict(fit_boosting(data, columns, params, seed=0), data, columns, "val"))


# ====================================================================== MLP
def test_inputs_of_every_variant():
    data, embeddings = make_world()
    year = np.zeros(len(data.y), dtype=np.float32)
    edges = torch.arange(5)
    sizes = {v: Inputs(v, data, CPU, embeddings, year)(edges).shape[1] for v in VARIANTS}
    assert sizes == {"mlp_features_10": 10, "mlp_features_11": 11, "mlp_embeddings_10": 4 * 16 + 10,
                     "mlp_embeddings_11": 4 * 16 + 11, "mlp_embeddings_6": 4 * 16 + 6, "mlp_cited_only": 16 + 3,
                     "mlp_citing_only": 16}
    assert all(Inputs(v, data, CPU, embeddings, year).dim == sizes[v] for v in VARIANTS)
    citing, cited = embeddings[data.index[0, :5]], embeddings[data.index[1, :5]]
    pair = Inputs("mlp_embeddings_10", data, CPU, embeddings)(edges)
    assert torch.equal(pair[:, :16], citing) and torch.equal(pair[:, 16:32], cited)
    assert torch.allclose(pair[:, 32:48], (citing - cited).abs()) and torch.allclose(pair[:, 48:64], citing * cited)
    assert torch.equal(pair[:, 64:], torch.from_numpy(data.x[:5, :10]))
    # the control of phase 11: the pair and the six text and metadata features, none of the five counts of the graph
    plain = Inputs("mlp_embeddings_6", data, CPU, embeddings)(edges)
    kept = [data.feature_names.index(name) for name in (*TEXT, *METADATA)]
    assert torch.equal(plain[:, :64], pair[:, :64]) and torch.equal(plain[:, 64:], torch.from_numpy(data.x[:5][:, kept]))
    assert not {*STRUCTURE, *EXTRA_FEATURES} & {data.feature_names[i] for i in kept} and len(kept) == 6
    one_side = Inputs("mlp_cited_only", data, CPU, embeddings, year)(edges)
    assert torch.equal(one_side[:, :16], cited)                     # nothing from the citing article
    assert torch.equal(Inputs("mlp_citing_only", data, CPU, embeddings)(edges), citing)
    assert set(SEARCHED) <= set(VARIANTS) and all(spec["search"] in SEARCHED for spec in VARIANTS.values())


def test_mlp_learns_from_features_and_from_the_pair_of_embeddings():
    data, embeddings = make_world()
    chance = float(data.sets["val"].y.mean())
    _, info = train("mlp_features_10", HP, 0, data, Inputs("mlp_features_10", data, CPU), CPU, max_epochs=8, patience=3)
    assert info["val_main_metric"] > 2 * chance
    noise = ModelData(x=np.random.default_rng(1).normal(size=data.x.shape).astype(np.float32), y=data.y, index=data.index,
                      rows=data.rows, sets=data.sets, feature_names=data.feature_names, main=data.main)
    _, pair = train("mlp_embeddings_10", HP, 0, noise, Inputs("mlp_embeddings_10", noise, CPU, embeddings), CPU, 12, 4)
    _, alone = train("mlp_citing_only", HP, 0, noise, Inputs("mlp_citing_only", noise, CPU, embeddings), CPU, 12, 4)
    assert pair["val_main_metric"] > alone["val_main_metric"] + 0.1        # the signal is in the pair, not in one side


def test_early_stopping_follows_the_main_metric_on_validation():
    data, _ = make_world()
    inputs = Inputs("mlp_features_10", data, CPU)
    scores, info = train("mlp_features_10", HP, 0, data, inputs, CPU, max_epochs=30, patience=2, eval_splits=("val", "test"))
    history = info["history"]
    assert info["val_main_metric"] == pytest.approx(max(history), abs=1e-5) and history[info["best_epoch"] - 1] == max(history)
    assert info["epochs_run"] == len(history) <= 30
    assert info["epochs_run"] == 30 or info["epochs_run"] - info["best_epoch"] == 2      # stopped after 2 epochs without progress
    assert main_metric(scores["val"], data.sets["val"]) == pytest.approx(info["val_main_metric"], abs=1e-6)   # best epoch restored
    assert set(scores) == {"val", "test"} and len(scores["test"]) == len(data.rows["test"])


def test_same_seed_same_scores():
    data, _ = make_world()
    inputs = Inputs("mlp_features_11", data, CPU)
    a, _ = train("mlp_features_11", HP, 3, data, inputs, CPU, 4, 2)
    b, _ = train("mlp_features_11", HP, 3, data, inputs, CPU, 4, 2)
    c, _ = train("mlp_features_11", HP, 4, data, inputs, CPU, 4, 2)
    assert np.array_equal(a["val"], b["val"]) and not np.array_equal(a["val"], c["val"])
    model = MLP(11, 1, 8, 0.0)
    out = mlp_predict(model, inputs, data.rows["val"], CPU)
    assert out.min() >= 0 and out.max() <= 1


def test_search_stays_in_its_budget_and_never_sees_the_test():
    search_data, _ = make_world(with_test=False)
    assert np.isnan(search_data.x).any() and "test" not in search_data.rows          # test features are unusable
    cfg = {"search": {"n_trials": 3, "timeout_seconds": 600, "max_epochs": 3, "patience": 2, "sampler_seed": 0, "space":
                      {**SPACE, "layers": [1, 2], "lr": [1e-3, 3e-3]}}}
    result = search("mlp_features_10", cfg, search_data, Inputs("mlp_features_10", search_data, CPU), CPU, seed=0)
    assert result["trials_run"] == 3 == len(result["trials"]) and result["trials_budget"] == 3
    assert result["best_val_main_metric"] == max(t["val_main_metric"] for t in result["trials"])
    assert set(result["best_params"]) == set(HP) and all(np.isfinite(t["val_main_metric"]) for t in result["trials"])
    full, _ = make_world(with_test=True)
    with pytest.raises(AssertionError, match="test split"):
        search("mlp_features_10", cfg, full, Inputs("mlp_features_10", full, CPU), CPU, seed=0)


# ====================================================================== main set
def test_main_set_views_of_the_data():
    data, _ = make_world(main_share=0.8)
    assert 0.7 < data.main.mean() < 0.9
    assert set(data.fit_rows) == set(data.rows["train"]) & set(np.flatnonzero(data.main))
    for split in ("val", "test"):
        part, mask = data.main_sets[split], data.main[data.rows[split]]
        assert np.array_equal(part.rows, data.rows[split][mask]) and data.main[part.rows].all()
        assert part.n_articles == data.sets[split].n_articles            # same articles: bootstrap draws stay paired
    score = np.random.default_rng(0).random(len(data.rows["val"]))
    mask = data.main[data.rows["val"]]
    assert data.selection_metric(score) == main_metric(score[mask], data.main_sets["val"])
    changed = np.where(mask, score, 1 - score)                             # scores outside the main set do not count
    assert data.selection_metric(changed) == data.selection_metric(score)
    everything, _ = make_world()                                            # by default every edge is in the main set
    assert everything.main.all() and np.array_equal(everything.fit_rows, everything.rows["train"])


def test_models_train_on_the_main_set_only_and_score_every_edge():
    data, _ = make_world(main_share=0.8)
    outside = data.rows["train"][~data.main[data.rows["train"]]]
    poisoned = ModelData(x=data.x.copy(), y=data.y.copy(), index=data.index, rows=data.rows, sets=data.sets,
                         feature_names=data.feature_names, main=data.main)
    poisoned.x[outside] = np.nan                                           # a model that read these edges would break
    poisoned.y[outside] = 1 - poisoned.y[outside]
    columns = list(range(11))
    for fit, params in ((fit_logistic, {"C": 1}), (fit_boosting, {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 30})):
        clean, same = fit(data, columns, params), fit(poisoned, columns, params)
        for split in ("val", "test"):
            score = predict(same, poisoned, columns, split)
            assert len(score) == len(data.rows[split]) and np.isfinite(score).all()      # every edge is scored
            assert np.allclose(score, predict(clean, data, columns, split))
    hp = {**HP, "batch_size": 512}
    a, info = train("mlp_features_11", hp, 0, data, Inputs("mlp_features_11", data, CPU), CPU, 3, 2, eval_splits=("val", "test"))
    b, _ = train("mlp_features_11", hp, 0, poisoned, Inputs("mlp_features_11", poisoned, CPU), CPU, 3, 2,
                 eval_splits=("val", "test"))
    assert np.array_equal(a["val"], b["val"]) and np.array_equal(a["test"], b["test"])
    assert len(a["test"]) == len(data.rows["test"]) and np.isfinite(a["test"]).all()
    assert info["val_main_metric"] == pytest.approx(data.selection_metric(a["val"]), abs=1e-6)   # selected on the main set


def test_saved_scores_cover_every_edge_and_thresholds_come_from_the_main_set(tmp_path, monkeypatch):
    from citation_relevance.eval.metrics import choose_thresholds
    from citation_relevance.eval.scores import load_scores
    from citation_relevance.models import common

    data, _ = make_world(main_share=0.8)
    monkeypatch.setattr(common, "ROOT", tmp_path)
    rng = np.random.default_rng(5)
    scores = {0: {split: rng.random(len(data.rows[split])) for split in ("val", "test")}}
    common.save_model_scores({"evaluation": {"scores_dir": "scores"}}, "toy", scores, data, {"hyperparameters": {}})
    loaded, meta = load_scores(tmp_path / "scores", "toy", data.sets)
    assert all(len(loaded[0][split]) == len(data.rows[split]) for split in ("val", "test"))
    mask = data.main[data.rows["val"]]
    assert meta["thresholds"]["0"] == pytest.approx(choose_thresholds(scores[0]["val"][mask].astype(np.float32),
                                                                      data.main_sets["val"]))
    assert meta["supervised_on"] == "main_set" and meta["supervised_edges"]["train"] == len(data.fit_rows)
    assert meta["main_set_rule"] == "pair"
    assert meta["scored_edges"]["test"] == len(data.rows["test"]) > meta["supervised_edges"]["test"]
