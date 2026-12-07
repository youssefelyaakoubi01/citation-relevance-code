"""Tests of the common evaluation: conventions, per-category metrics, precision at k, paired bootstrap."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from citation_relevance.eval.metrics import (
    CATEGORY_KEYS,
    MAIN,
    EvalSet,
    article_draws,
    average_precision,
    best_f1_threshold,
    bootstrap,
    choose_thresholds,
    compare,
    evaluate,
    f1_at,
    interval,
    main_metric,
    precision_at_k_per_article,
    roc_auc,
)
from citation_relevance.eval.scores import EVAL_SPLITS, load_scores, save_scores


def make_set(n_articles=300, per_article=12, seed=0, signal=1.0):
    """Edges of a split: about 15 % irrelevant, three categories, and a score that carries some signal."""
    rng = np.random.default_rng(seed)
    n = n_articles * per_article
    article = np.repeat(np.arange(n_articles), per_article)
    y = (rng.random(n) < 0.15).astype(np.int64)
    category = rng.integers(0, 3, size=n)
    category[rng.random(n) < 0.02] = -1
    data = EvalSet(rows=np.arange(1000, 1000 + n), y=y, category=category, article=article, n_articles=n_articles)
    score = 1 / (1 + np.exp(-(signal * y + rng.normal(size=n))))
    return data, score


# ====================================================================== conventions
def test_the_class_to_detect_is_the_irrelevant_reference():
    assert CATEGORY_KEYS == ("facile", "dur", "tres_dur") and MAIN == "auc_pr/mean"
    data, score = make_set()
    good = evaluate(score, data)
    bad = evaluate(1 - score, data)          # a model that scores real references higher is worse, not better
    assert good["auc_roc/mean"] > 0.6 and bad["auc_roc/mean"] < 0.4
    assert good["auc_pr/mean"] > bad["auc_pr/mean"]
    assert abs(good["auc_roc/facile"] + bad["auc_roc/facile"] - 1) < 1e-9


def test_ranking_metrics_agree_with_scikit_learn_including_ties_and_weights():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.2).astype(np.int64)
    score = np.round(rng.random(500) + 0.3 * y, 1)                   # many tied scores
    weights = rng.integers(0, 4, size=(3, 500))
    assert np.isclose(average_precision(y, score)[0], average_precision_score(y, score))
    assert np.isclose(roc_auc(y, score)[0], roc_auc_score(y, score))
    for i in range(3):
        assert np.isclose(average_precision(y, score, weights)[i], average_precision_score(y, score, sample_weight=weights[i]))
        assert np.isclose(roc_auc(y, score, weights)[i], roc_auc_score(y, score, sample_weight=weights[i]))
        assert np.isclose(f1_at(y, score, 0.6, weights)[i], f1_score(y, score >= 0.6, sample_weight=weights[i]))


def test_a_type_is_only_compared_with_the_positives_of_its_category():
    data, score = make_set()
    metrics = evaluate(score, data)
    for c, name in enumerate(CATEGORY_KEYS):
        inside = data.category == c
        assert np.isclose(metrics[f"auc_pr/{name}"], average_precision_score(data.y[inside], score[inside]))
        assert np.isclose(metrics[f"auc_roc/{name}"], roc_auc_score(data.y[inside], score[inside]))
    assert np.isclose(metrics["auc_pr/mean"], np.mean([metrics[f"auc_pr/{name}"] for name in CATEGORY_KEYS]))
    assert np.isclose(main_metric(score, data), metrics[MAIN])
    # scores of the edges without a category change nothing
    altered = score.copy()
    altered[data.category == -1] = 1.0
    assert evaluate(altered, data) == metrics
    # making one category perfect leaves the other two untouched
    perfect = score.copy()
    perfect[data.category == 0] = data.y[data.category == 0]
    after = evaluate(perfect, data)
    assert after["auc_pr/facile"] == 1.0 and after["auc_pr/dur"] == metrics["auc_pr/dur"]


# ====================================================================== F1 threshold and precision at k
def test_f1_threshold_comes_from_validation_and_ignores_the_test_scores():
    val, val_score = make_set(seed=1)
    test, test_score = make_set(seed=2)
    thresholds = choose_thresholds(val_score, val)
    assert set(thresholds) == set(CATEGORY_KEYS)
    for c, name in enumerate(CATEGORY_KEYS):                          # no other threshold does better on validation
        idx = val.subset(c)
        best = f1_at(val.y[idx], val_score[idx], thresholds[name])[0]
        assert all(f1_at(val.y[idx], val_score[idx], t)[0] <= best + 1e-12 for t in np.linspace(0.05, 0.95, 37))
        assert np.isclose(best_f1_threshold(val.y[idx], val_score[idx]), thresholds[name])
    metrics = evaluate(test_score, test, thresholds)
    idx = test.subset(0)
    assert np.isclose(metrics["f1/facile"], f1_score(test.y[idx], test_score[idx] >= thresholds["facile"]))
    assert "f1/mean" in metrics and "f1/mean" not in evaluate(test_score, test)   # no threshold, no F1


def test_precision_at_k_is_computed_article_by_article():
    #          article 0: 2 irrelevant of 4      article 1: 1 of 3        article 2: none
    article = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0])
    score = np.array([.9, .8, .1, .2, .3, .7, .1, .5, .4])
    out = precision_at_k_per_article(y, score, article, 3)
    # article 0: its 2 most suspect are edges 0 and 1, one of them is irrelevant; article 1: its top 1 is the irrelevant one
    assert out[0] == 0.5 and out[1] == 1.0 and np.isnan(out[2])
    assert np.nanmean(out) == 0.75                    # averaged over the articles that have an irrelevant reference
    data, big_score = make_set()
    inside = data.subset(0)
    expected = precision_at_k_per_article(data.y[inside], big_score[inside], data.article[inside], data.n_articles)
    assert np.isclose(evaluate(big_score, data)["precision_at_k/facile"], np.nanmean(expected))
    # with every score tied, the seeded draw decides, and the expectation is the share of irrelevant references
    tied = [precision_at_k_per_article(y, np.zeros(9), article, 3, seed=s)[0] for s in range(200)]
    assert set(tied) <= {0.0, 0.5, 1.0} and 0.4 < np.mean(tied) < 0.6
    assert precision_at_k_per_article(y, np.zeros(9), article, 3, seed=5)[0] == precision_at_k_per_article(y, np.zeros(9), article, 3, seed=5)[0]


# ====================================================================== bootstrap
def test_bootstrap_draws_are_seeded_and_resample_whole_articles():
    draws = article_draws(50, 200, seed=0)
    assert draws.shape == (200, 50) and (draws.sum(axis=1) == 50).all()         # 50 articles drawn with replacement
    assert np.array_equal(draws, article_draws(50, 200, seed=0)) and not np.array_equal(draws, article_draws(50, 200, seed=1))
    assert draws.max() >= 3 and (draws == 0).any()


def test_bootstrap_matches_a_plain_resampling_of_articles():
    data, score = make_set(n_articles=80, per_article=10)
    thresholds = choose_thresholds(score, data)
    draws = article_draws(data.n_articles, 5, seed=3)
    samples = bootstrap([score], data, [thresholds], draws)
    for b in range(5):                                # rebuild the resampled data set explicitly and evaluate it
        picked = np.repeat(np.arange(data.n_articles), draws[b])
        edges = np.concatenate([np.flatnonzero(data.article == a) for a in picked])
        resampled = EvalSet(rows=data.rows[edges], y=data.y[edges], category=data.category[edges],
                            article=np.repeat(np.arange(len(picked)), [np.sum(data.article == a) for a in picked]),
                            n_articles=len(picked))
        direct = evaluate(score[edges], resampled, thresholds)
        for key in ("auc_pr/facile", "auc_roc/dur", "f1/tres_dur", "auc_pr/mean"):
            assert np.isclose(samples[key][b], direct[key]), (key, b)


def test_interval_contains_the_estimate_and_averages_over_seeds():
    data, score = make_set()
    other = make_set(seed=7)[1] * 0 + make_set(seed=0, signal=1.0)[1][::-1].copy()
    thresholds = choose_thresholds(score, data)
    draws = article_draws(data.n_articles, 300, seed=0)
    samples = bootstrap([score], data, [thresholds], draws)
    point = evaluate(score, data, thresholds)
    for key in (MAIN, "auc_roc/mean", "f1/mean", "precision_at_k/mean", "auc_pr/dur"):
        low, high = interval(samples[key])
        assert low < point[key] < high, key
        assert high - low < 0.25
    two = bootstrap([score, other], data, [thresholds, thresholds], draws)
    alone = bootstrap([other], data, [thresholds], draws)
    assert np.allclose(two[MAIN], (samples[MAIN] + alone[MAIN]) / 2)       # per draw, the mean over the seeds


def test_comparison_is_paired_on_the_same_draws():
    data, weak = make_set(signal=0.5)
    strong = make_set(signal=2.0)[1]
    thresholds = {name: 0.5 for name in CATEGORY_KEYS}
    draws = article_draws(data.n_articles, 300, seed=0)
    a, b = bootstrap([strong], data, [thresholds], draws), bootstrap([weak], data, [thresholds], draws)
    same = compare(a[MAIN], a[MAIN])
    assert same == {"difference": 0.0, "low": 0.0, "high": 0.0, "excludes_zero": False}
    better = compare(a[MAIN], b[MAIN])
    assert better["low"] > 0 and better["excludes_zero"] and better["low"] < better["difference"] < better["high"]
    assert compare(b[MAIN], a[MAIN])["high"] < 0
    # pairing: the interval of the difference is narrower than what independent draws would give
    unpaired = bootstrap([weak], data, [thresholds], article_draws(data.n_articles, 300, seed=9))
    nearly_same = weak + 1e-3 * (np.arange(len(weak)) % 2)
    c = bootstrap([nearly_same], data, [thresholds], draws)
    assert (compare(c[MAIN], b[MAIN])["high"] - compare(c[MAIN], b[MAIN])["low"]) < 0.3 * (
        compare(c[MAIN], unpaired[MAIN])["high"] - compare(c[MAIN], unpaired[MAIN])["low"])


# ====================================================================== common score format
def test_scores_round_trip_and_incomplete_files_are_refused(tmp_path):
    val, val_score = make_set(n_articles=20, seed=1)
    test, test_score = make_set(n_articles=30, seed=2)
    test.rows = test.rows + 10_000
    sets = {"val": val, "test": test}
    scores = {seed: {"val": val_score + seed * 0.01, "test": test_score - seed * 0.01} for seed in (0, 1, 2)}
    save_scores(tmp_path, "model_x", scores, sets, {"hyperparameters": {"c": 1}, "thresholds": {}})
    loaded, meta = load_scores(tmp_path, "model_x", sets)
    assert sorted(loaded) == [0, 1, 2] and meta["model"] == "model_x" and meta["hyperparameters"] == {"c": 1}
    for seed in loaded:
        for split in EVAL_SPLITS:
            assert np.allclose(loaded[seed][split], scores[seed][split], atol=1e-6)
    with pytest.raises(ValueError, match="doivent couvrir"):
        save_scores(tmp_path, "no_test", {0: {"val": val_score}}, sets, {})
    with pytest.raises(ValueError, match="incomplets ou non finis"):
        save_scores(tmp_path, "short", {0: {"val": val_score[:-1], "test": test_score}}, sets, {})
    nan = test_score.copy()
    nan[3] = np.nan
    with pytest.raises(ValueError, match="incomplets ou non finis"):
        save_scores(tmp_path, "nan", {0: {"val": val_score, "test": nan}}, sets, {})
    bigger = EvalSet(rows=np.r_[test.rows, 99_999], y=np.r_[test.y, 0], category=np.r_[test.category, 0],
                     article=np.r_[test.article, 0], n_articles=test.n_articles)
    with pytest.raises(ValueError, match="il manque des arêtes"):
        load_scores(tmp_path, "model_x", {"val": val, "test": bigger})


# ====================================================================== per-model evaluation used by the reports
def test_model_evaluation_reads_saved_scores_and_uses_validation_thresholds(tmp_path):
    from citation_relevance.eval.report_baselines import evaluate_model

    val, val_score = make_set(n_articles=60, seed=1)
    test, test_score = make_set(n_articles=80, seed=2)
    sets = {"val": val, "test": test}
    rng = np.random.default_rng(0)
    scores = {seed: {"val": np.clip(val_score + 0.02 * rng.normal(size=len(val_score)), 0, 1),
                     "test": np.clip(test_score + 0.02 * rng.normal(size=len(test_score)), 0, 1)} for seed in (0, 1, 2)}
    thresholds = {str(seed): choose_thresholds(scores[seed]["val"], val) for seed in scores}
    save_scores(tmp_path, "model_x", scores, sets, {"thresholds": thresholds, "hyperparameters": {}})
    draws = article_draws(test.n_articles, 50, seed=0)
    result = evaluate_model(tmp_path, "model_x", sets, draws)
    assert result["seeds"] == [0, 1, 2]
    per_seed = [evaluate(scores[s]["test"].astype(np.float32).astype(np.float64), test, thresholds[str(s)]) for s in scores]
    assert np.isclose(result["summary"]["test"][MAIN]["mean"], np.mean([m[MAIN] for m in per_seed]), atol=1e-6)
    assert np.isclose(result["summary"]["test"]["f1/dur"]["std"], np.std([m["f1/dur"] for m in per_seed]), atol=1e-6)
    low, high = interval(result["samples"][MAIN])
    assert low < result["summary"]["test"][MAIN]["mean"] < high and len(result["samples"][MAIN]) == 50
    single = {0: scores[0]}
    save_scores(tmp_path, "one_seed", single, sets, {"thresholds": {"0": thresholds["0"]}, "hyperparameters": {}})
    assert evaluate_model(tmp_path, "one_seed", sets, draws)["summary"]["test"][MAIN]["std"] is None


def test_restricting_an_evaluation_set_keeps_the_bootstrap_paired():
    data, score = make_set(n_articles=80, per_article=10)
    mask = np.random.default_rng(4).random(len(score)) < 0.7
    part = data.restrict(mask)
    assert part.n_articles == data.n_articles and len(part.rows) == mask.sum()
    assert np.array_equal(part.rows, data.rows[mask]) and np.array_equal(part.article, data.article[mask])
    thresholds = choose_thresholds(score, data)
    draws = article_draws(data.n_articles, 40, seed=0)                  # the same draws serve both evaluations
    full, sub = bootstrap([score], data, [thresholds], draws), bootstrap([score[mask]], part, [thresholds], draws)
    assert not np.allclose(full[MAIN], sub[MAIN])
    for b in (0, 7):                                                     # a draw on the subset = the subset of that draw
        weights = draws[b][part.article]
        idx = part.subset(1)
        expected = average_precision(part.y[idx], score[mask][idx], weights[idx])[0]
        assert np.isclose(sub["auc_pr/dur"][b], expected)


def test_parallel_bootstrap_is_identical_to_the_single_process_one():
    data, score = make_set(n_articles=150, per_article=12)
    other = score + np.random.default_rng(9).normal(scale=0.3, size=len(score))
    thresholds = [choose_thresholds(score, data), choose_thresholds(other, data)]
    draws = article_draws(data.n_articles, 250, seed=0)                 # 250 draws: three chunks, the last one shorter
    serial = bootstrap([score, other], data, thresholds, draws)
    parallel = bootstrap([score, other], data, thresholds, draws, workers=4)
    assert serial.keys() == parallel.keys()
    for key in serial:
        assert np.array_equal(serial[key], parallel[key]), key          # bit for bit, not approximately
