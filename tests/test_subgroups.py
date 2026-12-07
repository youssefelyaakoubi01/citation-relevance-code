"""Tests of the subgroup analyses of phase 10: threshold per category, metrics inside the subgroup, paired gaps,
scores of the real references of a group, and the report built from saved scores."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from citation_relevance.eval.metrics import (
    CATEGORY_KEYS,
    MAIN,
    EvalSet,
    article_draws,
    bootstrap,
    choose_thresholds,
    compare,
    evaluate,
    interval,
)
from citation_relevance.eval.report_subgroups import ANALYSES, ROLES, WHOLE, analyse, render
from citation_relevance.eval.scores import save_scores
from citation_relevance.eval.subgroups import (
    ALL,
    FLAGS,
    SHARED_AUTHOR,
    analyse_group,
    counts,
    eligible,
    evaluate_subgroup,
    flagged_share,
    load_flags,
    score_distribution,
    score_gap,
)
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE

QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def make_set(n_articles=600, per_article=20, seed=0, signal=1.0, first_row=0):
    """Edges of a split: about 15 % irrelevant, three categories, and a score that carries some signal."""
    rng = np.random.default_rng(seed)
    n = n_articles * per_article
    y = (rng.random(n) < 0.15).astype(np.int64)
    data = EvalSet(rows=np.arange(first_row, first_row + n), y=y, category=rng.integers(0, 3, size=n),
                   article=np.repeat(np.arange(n_articles), per_article), n_articles=n_articles)
    return data, 1 / (1 + np.exp(-(signal * y + rng.normal(size=n))))


def plain_sampler(data_thresholds, draws):
    """Bootstrap without the cache of the reports."""
    return lambda model, by_seed, part, kept: bootstrap(by_seed, part, [data_thresholds] * len(by_seed), draws,
                                                        categories=None if kept == CATEGORY_KEYS else kept)


def with_negatives(data, mask, category, n_negatives):
    """``mask`` changed so that the subgroup holds exactly ``n_negatives`` negatives of one category."""
    out = mask.copy()
    negatives = np.flatnonzero((data.category == category) & (data.y == 1))
    out[negatives] = False
    out[negatives[:n_negatives]] = True
    return out


# ====================================================================== the threshold, per thematic category
def test_a_category_under_the_threshold_has_counts_and_scores_but_no_metric_and_no_interval():
    data, score = make_set()
    other = np.clip(score + np.random.default_rng(1).normal(scale=0.2, size=len(score)), 0, 1)
    draws = article_draws(data.n_articles, 40, seed=0)
    thresholds = choose_thresholds(score, data)
    base = np.random.default_rng(2).random(len(score)) < 0.5
    blocks = {}
    for n_negatives in (99, 100):
        mask = with_negatives(data, base, category=1, n_negatives=n_negatives)
        blocks[n_negatives] = analyse_group(data.restrict(mask), {"a": [score[mask]], "b": [other[mask]]}, [("a", "b")],
                                            plain_sampler(thresholds, draws), 100, QUANTILES, 0.95)
    under, enough = blocks[99], blocks[100]
    assert under["counts"]["categories"]["dur"]["negatives"] == 99 and under["eligible"] == ["facile", "tres_dur"]
    assert not under["complete"] and enough["complete"] and enough["eligible"] == list(CATEGORY_KEYS)
    for model in ("a", "b"):                                    # nothing about the small category, and no main metric
        assert set(under["models"][model]) == {f"{m}/{name}" for m in ("auc_pr", "auc_roc") for name in ("facile", "tres_dur")}
        assert MAIN in enough["models"][model] and "auc_roc/mean" in enough["models"][model]
    assert set(under["gaps"]["a_minus_b"]) == set(under["models"]["a"]) and set(under["chance"]) == {"auc_pr/facile", "auc_pr/tres_dur"}
    # what replaces the metric: sizes and the distribution of the scores of every model
    assert set(under["distributions"]) == {"dur"} and enough["distributions"] == {}
    small = under["distributions"]["dur"]["a"]
    assert small["negatives"]["n"] == 99 and small["references"]["n"] == under["counts"]["categories"]["dur"]["references"]
    assert set(small["negatives"]) == {"n", "mean", "quantiles"}                       # no interval, no metric
    assert small["negatives"]["quantiles"]["0.25"] <= small["negatives"]["quantiles"]["0.5"] <= small["negatives"]["quantiles"]["0.75"]


def test_the_threshold_applies_to_real_references_as_well_as_to_negatives():
    size = {"categories": {"facile": {"references": 99, "negatives": 500}, "dur": {"references": 100, "negatives": 100},
                           "tres_dur": {"references": 5000, "negatives": 99}}}
    assert eligible(size, 100) == ("dur",) and eligible(size, 99) == CATEGORY_KEYS and eligible(size, 501) == ()


def test_a_subgroup_without_any_measured_category_only_has_counts_and_pooled_scores():
    data, score = make_set(n_articles=100)
    mask = np.random.default_rng(3).random(len(score)) < 0.1
    never = lambda *args: pytest.fail("aucun bootstrap sous le seuil")
    block = analyse_group(data.restrict(mask), {"a": [score[mask]]}, [("a", "a")], never, 100, QUANTILES, 0.95)
    assert block["eligible"] == [] and block["models"] == {} and block["gaps"] == {} and block["chance"] == {}
    assert set(block["distributions"]) == {*CATEGORY_KEYS, ALL}
    pooled = block["distributions"][ALL]["a"]
    assert pooled["references"]["n"] + pooled["negatives"]["n"] == mask.sum()


# ====================================================================== metrics of a subgroup
def test_subgroup_metrics_are_the_common_metrics_on_the_restricted_edges_and_chance_is_the_prevalence():
    data, score = make_set()
    second = np.clip(score + np.random.default_rng(5).normal(scale=0.3, size=len(score)), 0, 1)
    mask = np.random.default_rng(4).random(len(score)) < 0.6
    part = data.restrict(mask)
    metrics = evaluate_subgroup([score[mask], second[mask]], part, CATEGORY_KEYS)
    expected = [evaluate(s[mask], part) for s in (score, second)]
    for key in (MAIN, "auc_roc/mean", *[f"{m}/{name}" for m in ("auc_pr", "auc_roc") for name in CATEGORY_KEYS]):
        assert np.isclose(metrics[key]["mean"], np.mean([e[key] for e in expected]))
        assert np.isclose(metrics[key]["std"], np.std([e[key] for e in expected]))
    assert evaluate_subgroup([score[mask]], part, ("facile",)).keys() == {"auc_pr/facile", "auc_roc/facile"}
    assert evaluate_subgroup([score[mask]], part, CATEGORY_KEYS)[MAIN]["std"] is None      # one seed: no spread

    size = counts(part)
    for c, name in enumerate(CATEGORY_KEYS):                    # sizes are counted inside the category
        y = part.y[part.category == c]
        assert size["categories"][name] == {"references": int((y == 0).sum()), "negatives": int(y.sum()), "prevalence": y.mean()}
    assert size["total"]["references"] + size["total"]["negatives"] == mask.sum() and size["uncategorized"] == 0
    assert size["articles"] == len(np.unique(part.article))
    draws = article_draws(data.n_articles, 30, seed=0)
    block = analyse_group(part, {"a": [score[mask]]}, [], plain_sampler(choose_thresholds(score, data), draws), 100, QUANTILES, 0.95)
    assert block["chance"]["auc_pr/dur"] == size["categories"]["dur"]["prevalence"]
    assert np.isclose(block["chance"][MAIN], np.mean([size["categories"][name]["prevalence"] for name in CATEGORY_KEYS]))
    assert block["models"]["a"][MAIN]["low"] < block["models"]["a"][MAIN]["mean"] < block["models"]["a"][MAIN]["high"]


def test_edges_of_unknown_category_are_counted_apart():
    data, _ = make_set(n_articles=50)
    data.category[:7] = -1
    size = counts(data)
    assert size["uncategorized"] == 7
    assert size["total"]["references"] + size["total"]["negatives"] == len(data.y) - 7


def test_bootstrap_on_some_categories_is_the_full_bootstrap_without_the_others_and_without_their_mean():
    data, score = make_set(n_articles=200)
    thresholds = [choose_thresholds(score, data)]
    draws = article_draws(data.n_articles, 120, seed=0)
    full = bootstrap([score], data, thresholds, draws)
    part = bootstrap([score], data, thresholds, draws, categories=("tres_dur", "facile"))
    assert MAIN in full and len(full) == 16                    # default unchanged: four metrics, three categories, the mean
    assert not any(key.endswith(("/dur", "/mean")) for key in part) and len(part) == 8
    for key in part:
        assert np.array_equal(part[key], full[key]), key
    everything = bootstrap([score], data, thresholds, draws, categories=CATEGORY_KEYS)
    assert everything.keys() == full.keys() and np.array_equal(everything[MAIN], full[MAIN])


def test_gaps_of_a_subgroup_are_paired_on_the_draws_of_the_whole_split():
    data, score = make_set()
    better = 1 / (1 + np.exp(-(2.0 * data.y + np.random.default_rng(6).normal(size=len(score)))))
    mask = np.random.default_rng(7).random(len(score)) < 0.5
    part, draws = data.restrict(mask), article_draws(data.n_articles, 60, seed=0)
    thresholds = choose_thresholds(score, data)
    block = analyse_group(part, {"better": [better[mask]], "base": [score[mask]]}, [("better", "base")],
                          plain_sampler(thresholds, draws), 100, QUANTILES, 0.95)
    a, b = (bootstrap([s[mask]], part, [thresholds], draws) for s in (better, score))
    for key in (MAIN, "auc_pr/dur"):
        assert block["gaps"]["better_minus_base"][key] == compare(a[key], b[key], 0.95)
    assert block["gaps"]["better_minus_base"][MAIN]["low"] > 0
    assert part.n_articles == data.n_articles                   # the draws are those of the whole split


# ====================================================================== distribution of the scores
def test_score_distribution_separates_real_references_from_negatives():
    score, y = np.array([0.1, 0.2, 0.3, 0.9, 0.7]), np.array([0, 0, 0, 1, 1])
    out = score_distribution(score, y, [0.5])
    assert out["references"] == {"n": 3, "mean": pytest.approx(0.2), "quantiles": {"0.5": pytest.approx(0.2)}}
    assert out["negatives"]["n"] == 2 and out["negatives"]["mean"] == pytest.approx(0.8)
    empty = score_distribution(score[:3], y[:3], [0.5])["negatives"]
    assert empty == {"n": 0, "mean": None, "quantiles": {"0.5": None}}


# ====================================================================== real references of a group against the others
def hand_made():
    """Four citing articles, two categories. Real references of the group: 0.8 (category 0), 0.4 and 0.6 (category 1);
    the others: 0.2, 0.4 (category 0) and 0.1 (category 1). Two negatives, never used."""
    score = np.array([0.8, 0.4, 0.6, 0.2, 0.4, 0.1, 0.99, 0.01])
    data = EvalSet(rows=np.arange(8), y=np.array([0, 0, 0, 0, 0, 0, 1, 1]), category=np.array([0, 1, 1, 0, 0, 1, 0, 1]),
                   article=np.array([0, 1, 2, 3, 0, 1, 2, 3]), n_articles=4)
    group = np.array([True, True, True, False, False, False, True, False])
    return score, data, group


def test_score_gap_compares_real_references_only_raw_and_at_equal_category_mix():
    score, data, group = hand_made()
    draws = np.array([[1, 1, 1, 1], [2, 1, 1, 0], [1, 2, 1, 0]], dtype=np.int16)
    out = score_gap(score, data, group, draws, 0.95)
    assert (out["n_group"], out["n_other"]) == (3, 3)
    assert out["mean_group"] == pytest.approx(0.6) and out["mean_other"] == pytest.approx(0.7 / 3)
    assert out["raw"]["difference"] == pytest.approx(0.6 - 0.7 / 3)
    # the others with the mix of the group (one third category 0, two thirds category 1): 0.3 / 3 + 2 * 0.1 / 3
    assert out["mean_other_standardized"] == pytest.approx(0.1 + 0.2 / 3)
    assert out["standardized"]["difference"] == pytest.approx(0.6 - (0.1 + 0.2 / 3))
    # second draw (article 0 twice, article 3 never): group (2 * 0.8 + 0.4 + 0.6) / 4, others (2 * 0.4 + 0.1) / 3
    expected = [0.6 - 0.7 / 3, 2.6 / 4 - 0.9 / 3, (0.8 + 2 * 0.4 + 0.6) / 4 - (0.4 + 2 * 0.1) / 3]
    assert (out["raw"]["low"], out["raw"]["high"]) == pytest.approx(interval(np.array(expected), 0.95))

    changed = score.copy()
    changed[data.y == 1] = [0.0, 1.0]                           # the negatives play no part
    assert score_gap(changed, data, group, draws, 0.95) == out


def test_standardized_gap_equals_the_raw_gap_when_both_sides_have_the_same_mix_and_corrects_it_otherwise():
    rng = np.random.default_rng(0)
    n = 4000
    data = EvalSet(rows=np.arange(n), y=np.zeros(n, dtype=np.int64), category=np.tile([0, 1], n // 2),
                   article=np.repeat(np.arange(n // 4), 4), n_articles=n // 4)
    score = np.where(data.category == 0, 0.2, 0.6) + rng.normal(scale=0.01, size=n)   # the score depends on the category only
    draws = article_draws(data.n_articles, 50, seed=0)
    same_mix = np.repeat(rng.random(n // 2) < 0.3, 2)                                  # both edges of a (0, 1) pair together
    out = score_gap(score, data, same_mix, draws, 0.95)
    assert out["raw"]["difference"] == pytest.approx(out["standardized"]["difference"], abs=1e-12)
    skewed = (data.category == 1) & (rng.random(n) < 0.3) | (data.category == 0) & (rng.random(n) < 0.05)
    out = score_gap(score, data, skewed, draws, 0.95)
    assert out["raw"]["low"] > 0.05                             # the raw gap only shows the mix of categories
    assert abs(out["standardized"]["difference"]) < 0.005 and not out["standardized"]["excludes_zero"]


def test_flagged_share_uses_the_threshold_of_the_category_of_each_edge():
    score, data, group = hand_made()
    thresholds = [{"facile": 0.5, "dur": 0.5, "tres_dur": 0.5}, {"facile": 0.9, "dur": 0.3, "tres_dur": 0.5}]
    real = data.y == 0
    # seed 1: 0.8 and 0.6 reach 0.5 (2 of 3); seed 2: category 0 needs 0.9 (no), category 1 needs 0.3 (0.4 and 0.6): 2 of 3
    assert flagged_share([score, score], thresholds, data, real & group) == pytest.approx(2 / 3)
    assert flagged_share([score], thresholds[:1], data, real & ~group) == 0.0
    assert flagged_share([score], thresholds[:1], data, np.zeros(8, dtype=bool)) is None


# ====================================================================== files
def test_flags_are_read_in_the_order_of_the_labeled_edges_and_misaligned_files_are_refused(tmp_path):
    labels, features = tmp_path / "labels", tmp_path / "features"
    labels.mkdir()
    features.mkdir()
    keys = {"citing_id": ["W1", "W1", "W2"], "cited_id": ["W5", "W6", "W5"]}
    labeled = pd.DataFrame({**keys, "citing_non_english": [True, True, False], "cited_non_english": [False, True, False],
                            "cited_retracted": [False, False, True]})
    feats = pd.DataFrame({**keys, SHARED_AUTHOR: [True, False, False], MAIN_SET: [True, True, False]})
    write = lambda frame, path: pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    write(labeled, labels / "edges_labeled.parquet")
    write(feats, features / "edge_features.parquet")
    flags = load_flags(labels, features)
    assert list(flags.columns) == [*FLAGS, SHARED_AUTHOR, MAIN_SET]
    assert flags.cited_retracted.tolist() == [False, False, True] and flags[SHARED_AUTHOR].tolist() == [True, False, False]
    write(feats.iloc[[1, 0, 2]], features / "edge_features.parquet")
    with pytest.raises(ValueError, match="mêmes arêtes"):
        load_flags(labels, features)


# ====================================================================== the report, from saved scores
MODELS = {role: f"model_{role}" for role in ROLES}
SEEDS = [0, 1]


def saved_project(directory, val_seed):
    """Six models saved in the common format; the test scores never depend on ``val_seed``."""
    val, val_score = make_set(n_articles=40, seed=val_seed)
    test, test_score = make_set(n_articles=600, seed=2, first_row=100_000)
    sets = {"val": val, "test": test}
    rng = np.random.default_rng(11)
    thresholds = {str(seed): {name: 0.5 for name in CATEGORY_KEYS} for seed in SEEDS}
    for strength, model in enumerate(MODELS.values()):
        noise = 0.1 * (strength + 1)
        scores = {seed: {"val": val_score, "test": np.clip(test_score + noise * rng.normal(size=len(test_score)), 0, 1)}
                  for seed in SEEDS}
        save_scores(directory, model, scores, sets, {"thresholds": thresholds, "main_set_rule": MAIN_SET_RULE})
    flag = np.random.default_rng(12).random((5, len(test.rows)))
    partly = flag[0] < np.where(test.category == 1, 0.05, 0.3)       # too few edges of the second category to measure it
    flags = pd.DataFrame({"citing_non_english": (test.article % 3 == 0), "cited_non_english": partly,
                          "cited_retracted": flag[1] < 0.01, SHARED_AUTHOR: flag[2] < 0.4, MAIN_SET: flag[3] < 0.9})
    return sets, flags


def run(directory, val_seed=1):
    sets, flags = saved_project(directory, val_seed)
    draws = article_draws(sets["test"].n_articles, 40, seed=0)
    return analyse(directory, sets, flags, MODELS, SEEDS, draws, 100, QUANTILES, 0.95), sets, flags


def test_the_report_only_measures_what_passes_the_threshold_and_only_reads_the_test(tmp_path):
    summary, sets, flags = run(tmp_path / "a")
    assert summary["split"] == "test" and summary["seeds"] == SEEDS and set(summary["analyses"]) == set(ANALYSES)
    main = flags[MAIN_SET].to_numpy()
    whole = summary["main_set"]
    assert whole["label"] == WHOLE and whole["complete"]
    assert whole["counts"]["total"]["references"] + whole["counts"]["total"]["negatives"] == main.sum()
    expected = evaluate_subgroup([s for s in load_test_scores(tmp_path / "a", MODELS["main"], sets, main)],
                                 sets["test"].restrict(main), CATEGORY_KEYS)
    assert whole["models"][MODELS["main"]][MAIN]["mean"] == pytest.approx(expected[MAIN]["mean"])

    blocks = [side for analysis in summary["analyses"].values() for cut in analysis["cuts"] for side in (cut["inside"], cut["outside"])]
    measured = [block for block in blocks if block["measured"]]
    assert len(blocks) == 8 and len(measured) == 7              # the complement of the retracted works: counts only
    for block in measured:
        size = block["counts"]["categories"]
        for name in CATEGORY_KEYS:
            enough = min(size[name]["references"], size[name]["negatives"]) >= 100
            assert (name in block["eligible"]) == enough
            for metrics in block["models"].values():
                assert (f"auc_pr/{name}" in metrics) == enough and (f"auc_roc/{name}" in metrics) == enough
            assert (name in block["distributions"]) == (not enough)
        for metrics in block["models"].values():
            assert (MAIN in metrics) == block["complete"]
        assert set(block["gaps"]) == ({f"{MODELS['main']}_minus_{MODELS['plain']}", f"{MODELS['main']}_minus_{MODELS['best_han']}"}
                                      if block["eligible"] else set())

    # a subgroup and its complement share the edges of the main set
    for analysis in summary["analyses"].values():
        for cut in analysis["cuts"]:
            both = [cut[side]["counts"] for side in ("inside", "outside")]
            assert sum(c["total"]["references"] + c["total"]["negatives"] for c in both) == main.sum()
            assert both[0]["total"]["references"] == int((main & flags[cut["column"]].to_numpy() & (sets["test"].y == 0)).sum())
    cross = summary["analyses"]["non_english"]["cross"]
    assert len(cross) == 4 and sum(c["counts"]["total"]["references"] + c["counts"]["total"]["negatives"] for c in cross) == main.sum()

    # retracted works: far under the threshold, so no metric; the real references are compared on their scores
    retracted = summary["analyses"]["retracted"]["cuts"][0]["inside"]
    assert retracted["eligible"] == [] and retracted["models"] == {} and ALL in retracted["distributions"]
    ref = summary["analyses"]["retracted"]["reference_scores"]
    real = sets["test"].y == 0
    assert ref["model"] == MODELS["main"]
    assert ref["global"]["n_group"] == int((main & real & flags.cited_retracted.to_numpy()).sum()) == ref["global"]["group"]["n"]
    assert ref["global"]["n_other"] == int((main & real & ~flags.cited_retracted.to_numpy()).sum())
    assert sum(ref["by_category"][name]["group"]["n"] for name in CATEGORY_KEYS) == ref["global"]["n_group"]
    assert all("low" not in ref["by_category"][name] and "raw" not in ref["by_category"][name] for name in CATEGORY_KEYS)
    assert ref["global"]["raw"]["low"] <= ref["global"]["raw"]["difference"] <= ref["global"]["raw"]["high"]

    # the validation scores play no part
    other, _, _ = run(tmp_path / "b", val_seed=5)
    summary.pop("generated")
    other.pop("generated")
    assert summary == other


def load_test_scores(directory, model, sets, mask):
    from citation_relevance.eval.scores import load_scores

    scores, _ = load_scores(directory, model, sets)
    return [scores[seed]["test"][mask] for seed in SEEDS]


def test_the_rendered_report_is_exploratory_and_shows_no_metric_under_the_threshold(tmp_path):
    import json

    summary, _, _ = run(tmp_path)
    lines, conclusions = render(json.loads(json.dumps(summary)))            # the report is written from the saved summary
    text = "\n".join(lines)
    assert "exploratoires : aucune décision de modèle n'en dépend" in text and len(conclusions) == 3
    assert all(f"**Conclusion.** {conclusion}" in text for conclusion in conclusions)
    assert "| Cité rétracté | toutes | `model_main` |" in text         # scores of the retracted subgroup ...
    assert not any(line.startswith("| Cité rétracté | `") for line in lines)        # ... but no row of metrics or gaps
    assert not any(line.startswith("| Cité rétracté | Hasard") for line in lines)
    assert sum(line.startswith(f"| {WHOLE} | Hasard") for line in lines) == 1
    assert "aucune métrique" in conclusions[1]
    # every measured subgroup has its chance row, hence its prevalence, next to its metrics
    for analysis in summary["analyses"].values():
        for cut in analysis["cuts"]:
            for side in (cut["inside"], cut["outside"]):
                shown = any(line.startswith(f"| {side['label']} | Hasard") for line in lines)
                assert shown == bool(side["measured"] and side["eligible"])
    # a category under the threshold shows a dash, never a number, in the tables of metrics
    small = summary["analyses"]["non_english"]["cuts"][1]["inside"]
    missing = [name for name in CATEGORY_KEYS if name not in small["eligible"]]
    assert missing == ["dur"], "le sous-groupe d'essai doit avoir une catégorie sous le seuil, et une seule"
    assert any(line.startswith(f"| {small['label']} | dur | `model_main` |") for line in lines)     # its scores instead
    for line in lines:
        if line.startswith(f"| {small['label']} | `"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            assert cells[2] == "—"                                  # no main metric
            for name in missing:
                assert cells[3 + CATEGORY_KEYS.index(name)] == "—"
