"""Tests of the control experiments of phase 11: spread between seeds, differences seed by seed, the two orders of
the decomposition, the differences of the article under the threshold, and the report written from its summary."""

import json

import numpy as np
import pytest

from citation_relevance.eval.controls import (
    DECOMPOSITION,
    KEYS,
    MODEL_KEYS,
    ORDERS,
    Evaluator,
    analyse,
    architecture,
    costs,
    equal_position,
    feature_gaps,
    neighbourhood,
    reach,
    score_spread,
    seed_gaps,
    spread,
)
from citation_relevance.eval.metrics import (
    CATEGORY_KEYS,
    MAIN,
    EvalSet,
    article_draws,
    bootstrap,
    choose_thresholds,
    compare,
    evaluate,
)
from citation_relevance.eval.report_controls import render

SEEDS = [0, 1, 2, 3, 4]
# model -> (signal of its scores, seeds): a stronger signal for the models that read more
MODELS = {"gat": (1.6, 5), "gat_plain": (1.3, 5), "mlp": (1.2, 5), "mlp_plain": (0.8, 5), "gat_cited": (0.2, 3),
          "gat_cited_noedge": (0.1, 3), "gat_citing": (0.0, 3), "mlp_cited": (0.1, 5), "mlp_citing": (0.0, 5),
          "ten": (1.1, 5), "single": (0.5, 1), "single_ten": (0.4, 1), "gat_cited_alone": (0.1, 3)}
NAMES = {role: role for role in ("gat", "gat_plain", "mlp", "mlp_plain", "gat_cited", "gat_cited_noedge", "gat_citing",
                                 "mlp_cited", "mlp_citing", "gat_cited_alone")}
CFG = {"small_gap": 0.05, "gaps": [["gat", "mlp", 5], ["gat", "gat_plain", 3], ["mlp_cited", "mlp_citing", 5]],
       "neighbourhood_rule": {"control": "cited_nociting", "threshold": 0.01},
       "feature_gaps": [["ten", "mlp_plain", "pair_counts"], ["mlp", "ten", "in_degree"], ["gat_plain", "mlp_plain", "counts_vs_text"]]}


def make_split(n_articles, per_article, seed):
    rng = np.random.default_rng(seed)
    n = n_articles * per_article
    return EvalSet(rows=np.arange(n), y=(rng.random(n) < 0.15).astype(np.int64), category=rng.integers(0, 3, size=n),
                   article=np.repeat(np.arange(n_articles), per_article), n_articles=n_articles)


@pytest.fixture(scope="module")
def world():
    sets = {"val": make_split(150, 20, 0), "test": make_split(300, 20, 1)}
    scores, thresholds = {}, {}
    for number, (model, (signal, n_seeds)) in enumerate(MODELS.items()):
        scores[model], thresholds[model] = {}, {}
        for seed in SEEDS[:n_seeds]:
            rng = np.random.default_rng(1000 * number + seed)
            scores[model][seed] = {split: 1 / (1 + np.exp(-(signal * data.y + rng.normal(size=len(data.y)))))
                                   for split, data in sets.items()}
            thresholds[model][seed] = choose_thresholds(scores[model][seed]["val"], sets["val"])
    draws = article_draws(sets["test"].n_articles, 60, seed=0)
    calls = []

    def sampler(model, seeds, by_seed, chosen):
        calls.append((model, tuple(seeds)))
        return bootstrap(by_seed, sets["test"], chosen, draws)

    return {"sets": sets, "scores": scores, "thresholds": thresholds, "draws": draws, "calls": calls,
            "evaluator": Evaluator(scores, thresholds, sets, sampler, 0.95)}


def test_spread_gives_both_standard_deviations_and_none_for_a_single_seed():
    out = spread([0.70, 0.74, 0.72])
    assert out["per_seed"] == [0.70, 0.74, 0.72] and out["mean"] == pytest.approx(0.72)
    assert out["std"] == pytest.approx(np.std([0.70, 0.74, 0.72])) and out["std_sample"] == pytest.approx(0.02)
    assert (out["min"], out["max"]) == (0.70, 0.74)
    alone = spread([0.5])
    assert alone["std"] is None and alone["std_sample"] is None and alone["mean"] == 0.5


def test_seed_gaps_count_the_seeds_that_agree_with_the_mean():
    out = seed_gaps([0.75, 0.74, 0.76], [0.74, 0.745, 0.74])
    assert out["per_seed"] == pytest.approx([0.01, -0.005, 0.02]) and out["mean"] == pytest.approx(0.025 / 3)
    assert out["min"] == pytest.approx(-0.005) and out["max"] == pytest.approx(0.02) and (out["same_sign"], out["n"]) == (2, 3)
    with pytest.raises(ValueError, match="graines"):
        seed_gaps([0.1, 0.2], [0.1])


def test_a_model_is_the_mean_of_its_seeds_with_its_spread_and_its_bootstrap_interval(world):
    evaluator, sets = world["evaluator"], world["sets"]
    entry = evaluator.entry("gat")
    expected = [evaluate(world["scores"]["gat"][seed]["test"], sets["test"], world["thresholds"]["gat"][seed]) for seed in SEEDS]
    assert entry["seeds"] == SEEDS and set(entry["test"]) == set(MODEL_KEYS) == set(entry["interval"])
    for key in MODEL_KEYS:
        assert entry["test"][key]["per_seed"] == pytest.approx([e[key] for e in expected])
        assert entry["test"][key]["std"] == pytest.approx(np.std([e[key] for e in expected]))
        low, high = entry["interval"][key]
        assert low < entry["test"][key]["mean"] < high
    assert len(evaluator.entry("gat", [0, 1, 2])["test"][MAIN]["per_seed"]) == 3
    assert evaluator.entry("single")["test"][MAIN]["std"] is None
    with pytest.raises(SystemExit, match="graines absentes"):
        evaluator.run("gat_cited", SEEDS)


def test_a_difference_is_paired_on_the_same_seeds_and_the_same_draws(world):
    evaluator, sets, draws = world["evaluator"], world["sets"], world["draws"]
    gap = evaluator.gap("gat", "mlp", [0, 1, 2])
    samples = {model: bootstrap([world["scores"][model][seed]["test"] for seed in (0, 1, 2)], sets["test"],
                                [world["thresholds"][model][seed] for seed in (0, 1, 2)], draws) for model in ("gat", "mlp")}
    for key in KEYS:
        assert {k: gap["keys"][key][k] for k in ("difference", "low", "high", "excludes_zero")} == compare(samples["gat"][key], samples["mlp"][key])
        by_seed = gap["keys"][key]["by_seed"]
        one = [evaluate(world["scores"]["gat"][s]["test"], sets["test"])[key] - evaluate(world["scores"]["mlp"][s]["test"], sets["test"])[key]
               for s in (0, 1, 2)]
        assert by_seed["per_seed"] == pytest.approx(one) and by_seed["n"] == 3
    assert gap["tolerance"] == pytest.approx(max(gap["std_first"], gap["std_second"])) and gap["seeds"] == [0, 1, 2]
    before = len(world["calls"])
    evaluator.gap("gat", "mlp", [0, 1, 2])                    # computed once per (model, seeds)
    assert len(world["calls"]) == before


def test_analysis_decomposes_the_gain_in_both_orders_and_marks_the_small_differences(world):
    evaluator, sets = world["evaluator"], world["sets"]
    flags = {seed: np.random.default_rng(seed).random(len(sets["test"].y)) < 0.4 for seed in (0, 1, 2)}
    summary = analyse(evaluator, CFG, NAMES, list(MODELS), SEEDS, [("mlp", "ten"), ("single", "single_ten")], flags)
    dec = summary["decomposition"]
    assert dec["seeds"] == SEEDS and set(dec["gaps"]) == set(DECOMPOSITION) and set(dec["orders"]) == set(ORDERS)
    for one, two in dec["orders"].values():                     # the two parts of an order give back the total
        for key in KEYS:
            parts = dec["gaps"][one]["keys"][key]["difference"] + dec["gaps"][two]["keys"][key]["difference"]
            assert parts == pytest.approx(dec["gaps"]["total"]["keys"][key]["difference"], abs=1e-12)
    assert dec["gaps"]["total"]["keys"][MAIN]["difference"] > dec["gaps"]["messages_with_counts"]["keys"][MAIN]["difference"] > 0
    end = summary["one_end"]
    assert end["seeds"] == [0, 1, 2] and all(entry["seeds"] == [0, 1, 2] for entry in end["models"].values())
    assert "auc_roc/facile" in end["gaps"]["gat_cited_minus_mlp_cited"]["keys"]
    assert set(end["reach"]["categories"]) == set(CATEGORY_KEYS) and 0.3 < end["reach"]["total"]["references"]["share"] < 0.5
    assert [gap["seeds"] for gap in summary["eleventh"]] == [SEEDS, [0]] and summary["eleventh"][1]["tolerance"] is None
    assert set(summary["models"]) == set(MODELS) and summary["chance"][MAIN] == pytest.approx(0.15, abs=0.02)
    large, ablation, floor = summary["paper_gaps"]
    assert (large["first"], large["seeds"], large["small"]) == ("gat", SEEDS, False) and ablation["seeds"] == [0, 1, 2]
    assert floor["small"] and floor["within_tolerance"] in (True, False)
    assert floor["within_tolerance"] == (abs(floor["keys"][MAIN]["difference"]) <= floor["tolerance"])
    assert analyse(evaluator, CFG, NAMES, list(MODELS), SEEDS, [], None)["one_end"]["reach"] is None
    assert [gap["what"] for gap in summary["feature_gaps"]] == ["pair_counts", "in_degree", "counts_vs_text"]
    assert all(gap["seeds"] == SEEDS for gap in summary["feature_gaps"])
    five = summary["neighbourhood"]
    assert five["seeds"] == [0, 1, 2] and five["sampled"] is None and five["verdict"] in ("none", "residual")
    assert set(summary["one_end"]["score_spread"]) == {"gat_citing", "mlp_citing", "gat"}
    earlier = {role: name for role, name in NAMES.items() if role != "gat_cited_alone"}       # before control 5 is trained
    assert analyse(evaluator, CFG, earlier, list(MODELS), SEEDS, [], None)["neighbourhood"] is None
    # the difference at equal position is the model without message passing that reads the counts minus the GAT without them
    equal = dec["equal"]
    assert (equal["first"], equal["second"], equal["seeds"]) == ("mlp", "gat_plain", SEEDS)
    gap = lambda name: dec["gaps"][name]["keys"][MAIN]["difference"]
    assert equal["keys"][MAIN]["difference"] == pytest.approx(gap("counts_without_messages") - gap("messages_without_counts"), abs=1e-12)
    assert equal["keys"][MAIN]["difference"] == pytest.approx(gap("counts_with_messages") - gap("messages_with_counts"), abs=1e-12)
    assert summary["architecture"] is None                      # before control 6 is trained
    six = analyse(evaluator, CFG, NAMES | {"base": "ten", "base_plain": "mlp_cited"}, list(MODELS), SEEDS, [], None)["architecture"]
    assert six["roles"] == {"gat": "gat", "gat_plain": "gat_plain", "mlp": "ten", "mlp_plain": "mlp_cited"} and six["seeds"] == SEEDS
    assert six["gaps"]["messages_with_counts"]["first"] == "gat" and six["gaps"]["messages_with_counts"]["second"] == "ten"


def test_the_rule_of_control_6_asks_that_the_counts_add_more_at_either_position(world):
    evaluator = world["evaluator"]
    # the model without message passing that reads the counts is far above the GAT without them: the rule holds
    clear = architecture(evaluator, {"gat": "gat", "gat_plain": "mlp_plain", "mlp": "mlp", "mlp_plain": "mlp_citing"})
    assert clear["equal"]["first"] == "mlp" and clear["equal"]["second"] == "mlp_plain" and clear["equal"]["keys"][MAIN]["low"] > 0
    assert clear["holds"] is True and set(clear["gaps"]) == set(DECOMPOSITION)
    for one, two in clear["orders"].values():                   # the two parts of an order still give back the total
        parts = clear["gaps"][one]["keys"][MAIN]["difference"] + clear["gaps"][two]["keys"][MAIN]["difference"]
        assert parts == pytest.approx(clear["gaps"]["total"]["keys"][MAIN]["difference"], abs=1e-12)
    # the other way round: message passing adds more at either position
    reverse = architecture(evaluator, {"gat": "gat", "gat_plain": "mlp", "mlp": "mlp_plain", "mlp_plain": "mlp_citing"})
    assert reverse["equal"]["keys"][MAIN]["high"] < 0 and reverse["holds"] is False
    # the same model on both sides: the interval holds zero, nothing is confirmed
    same = architecture(evaluator, {"gat": "gat", "gat_plain": "mlp", "mlp": "mlp", "mlp_plain": "mlp_citing"})
    assert same["equal"]["keys"][MAIN]["difference"] == 0 and same["holds"] is False
    part = lambda value: {"keys": {MAIN: {"difference": value}}}
    gaps = {"total": part(0.14), "counts_without_messages": part(0.10), "messages_with_counts": part(0.04),
            "messages_without_counts": part(0.08), "counts_with_messages": part(0.06)}
    assert equal_position(gaps, {"keys": {MAIN: {"low": 0.01}}}) and not equal_position(gaps, {"keys": {MAIN: {"low": -0.001}}})
    assert not equal_position(gaps | {"messages_without_counts": part(0.11)}, {"keys": {MAIN: {"low": 0.01}}})


def test_the_rule_of_control_5_needs_an_interval_off_zero_and_a_difference_above_the_threshold(world):
    evaluator, sets = world["evaluator"], world["sets"]
    # other streams than the one that drew the labels of the split
    flags = {seed: np.random.default_rng(100 + seed).random(len(sets["test"].y)) < 0.7 for seed in (0, 1, 2)}
    clear = neighbourhood(evaluator, "gat", "mlp_citing", "gat_cited_noedge", 0.01, flags)     # far above the floor
    main = clear["gap"]["keys"][MAIN]
    assert main["excludes_zero"] and main["difference"] > 0.01 and clear["verdict"] == "residual" and clear["seeds"] == [0, 1, 2]
    assert 0.6 < clear["sampled"]["total"]["negatives"]["share"] < 0.8 and "auc_roc/facile" in clear["gap"]["keys"]
    assert clear["indirect"]["first"] == "gat_cited_noedge" and clear["indirect"]["second"] == "gat"
    # the same difference under a higher threshold, then a difference whose interval holds zero: nothing is detected
    assert neighbourhood(evaluator, "gat", "mlp_citing", "gat_cited_noedge", main["difference"] + 0.001, None)["verdict"] == "none"
    same = neighbourhood(evaluator, "mlp_cited", "mlp_cited", "gat_cited_noedge", 0.0, None)
    assert same["gap"]["keys"][MAIN]["difference"] == 0 and not same["gap"]["keys"][MAIN]["excludes_zero"] and same["verdict"] == "none"
    worse = neighbourhood(evaluator, "mlp_citing", "gat", "gat_cited_noedge", 0.01, None)      # below the floor: no cue either
    assert worse["gap"]["keys"][MAIN]["excludes_zero"] and worse["verdict"] == "none"
    gaps = feature_gaps(evaluator, [["gat", "single", "pair_counts"]])
    assert gaps[0]["seeds"] == [0] and gaps[0]["what"] == "pair_counts" and gaps[0]["tolerance"] is None


def test_score_spread_tells_scores_that_only_depend_on_the_citing_article():
    data = EvalSet(rows=np.arange(600), y=np.zeros(600, dtype=np.int64), category=np.zeros(600, dtype=np.int64),
                   article=np.repeat(np.arange(60), 10), n_articles=80)                 # twenty articles without any edge
    rng = np.random.default_rng(0)
    per_article = np.repeat(rng.random(60), 10)
    out = score_spread([per_article, per_article], data)
    assert out["between_articles"] == pytest.approx(1.0) and out["std"] == pytest.approx(per_article.std()) and out["n_seeds"] == 2
    assert out["quantiles"]["0.05"] <= out["quantiles"]["0.5"] <= out["quantiles"]["0.95"]
    free = score_spread([rng.random(600)], data)
    assert free["between_articles"] < 0.3
    assert score_spread([np.full(600, 0.2)], data) == {"n_seeds": 1, "std": 0.0, "between_articles": None,
                                                       "quantiles": {"0.05": pytest.approx(0.2), "0.5": pytest.approx(0.2), "0.95": pytest.approx(0.2)}}


def test_reach_is_a_share_per_category_and_label_averaged_over_the_seeds():
    data = EvalSet(rows=np.arange(8), y=np.array([0, 0, 1, 1, 0, 1, 0, 0]), category=np.array([0, 0, 0, 0, 1, 1, -1, 2]),
                   article=np.arange(8), n_articles=8)
    flags = {0: np.array([1, 1, 1, 0, 0, 1, 1, 0], dtype=bool), 1: np.array([1, 0, 0, 0, 0, 1, 1, 0], dtype=bool)}
    out = reach(flags, data)
    easy = out["categories"]["facile"]
    assert easy["references"] == {"n": 2, "share": 0.75} and easy["negatives"] == {"n": 2, "share": 0.25}
    assert out["categories"]["tres_dur"]["negatives"] == {"n": 0, "share": None}
    assert out["total"]["references"]["n"] == 4 and out["seeds"] == [0, 1]            # the edge without a category is left out


def test_report_is_written_from_the_summary_alone(world):
    evaluator, sets = world["evaluator"], world["sets"]
    flags = {seed: np.ones(len(sets["test"].y), dtype=bool) for seed in (0, 1, 2)}
    summary = analyse(evaluator, CFG, NAMES, list(MODELS), SEEDS, [("mlp", "ten")], flags, flags)
    summary["neighbourhood"]["disjoint_split"] = 2
    run = {"seconds": 60.0, "epochs_run": 10, "best_epoch": 6, "epoch_seconds": 5.0, "peak_gpu_mib": 2048.0, "message_edges_per_batch": 100}
    metas = {model: {"runs": {str(seed): run for seed in SEEDS[:MODELS[model][1]]}, "hyperparameters": {"lr": 0.001},
                     "hyperparameters_from": "gat_search"}
             for model in ("gat_plain", "gat_cited", "gat_cited_noedge", "gat_citing", "gat_cited_alone")}
    metas["mlp_plain"] = {"runs": {str(seed): {"seconds": 10.0, "epochs_run": 20, "best_epoch": 15} for seed in SEEDS},
                          "hyperparameters": {"lr": 0.001}, "hyperparameters_from": "mlp_embeddings_10"}
    summary |= {"generated": "2026-12-03 00:00:00 UTC", "draws": 60, "announced_hours": {"expected": 5.2, "max": 6.7},
                "announced_hours_nociting": {"expected": 3.4, "max": 4.2},
                "planned_seeds": {"mlp_plain": 5, "gat_plain": 5, "gat_cited": 3, "gat_cited_noedge": 3, "gat_citing": 4,
                                  "gat_cited_alone": 3},
                "costs": costs(metas)}
    lines, conclusions = render(json.loads(json.dumps(summary)))
    text = "\n".join(lines)
    assert len(conclusions) == 5 and all(conclusion in text for conclusion in conclusions)
    assert "### Contrôle 5" in text and "Règle fixée avant le lancement" in text and "coupé en 2 sous-lots" in text
    verdict = conclusions[2]                                    # one branch of the rule, and only one
    assert verdict.startswith("**Contrôle 5")
    assert ("aucun indice venant du voisinage du cité n'est détecté" in verdict) != ("indice résiduel venant du voisinage" in verdict)
    assert ("indice résiduel venant du voisinage" in verdict) == (summary["neighbourhood"]["verdict"] == "residual")
    assert "**Scores côté citant.**" in text and "Quatre comptages de paires, sans le degré entrant" in text
    assert "3,4 attendues, 4,2 au pire pour le contrôle 5" in text
    without = json.loads(json.dumps(summary)) | {"neighbourhood": None, "feature_gaps": []}       # the report before control 5
    earlier, found = render(without)
    assert len(found) == 3 and "### Contrôle 5" not in "\n".join(earlier)
    assert "après lecture du test" in text and "`gat_cited_noedge`" in text and "100,0 % de" in text
    assert "**Contrôles incomplets** : `gat_citing` a 3 graines sur 4" in text
    assert summary["costs"]["mlp_plain"]["peak_gpu_mib"] is None and summary["costs"]["gat_plain"]["seconds"] == 300.0
    for model in MODELS:                                        # every model has its row of spread between seeds
        assert f"| `{model}` |" in text
    assert text.count("`gat` − `mlp`") >= 2 and "(ns)" in text
    assert "À position égale : seuls, les comptages apportent" in text and "### Contrôle 6" not in text
    assert "n'ont pas les mêmes entrées" in text and "en plus de ce degré" not in text


def test_report_shows_control_6_beside_the_first_decomposition(world):
    evaluator, sets = world["evaluator"], world["sets"]
    flags = {seed: np.ones(len(sets["test"].y), dtype=bool) for seed in (0, 1, 2)}
    names = NAMES | {"base": "ten", "base_plain": "mlp_cited"}
    summary = analyse(evaluator, CFG, names, list(MODELS), SEEDS, [("mlp", "ten")], flags, flags)
    summary["neighbourhood"]["disjoint_split"] = 2
    summary["architecture"] |= {"added": {"model": "ten", "kept": 3, "seeds": [3, 4], "seconds": 15.0},
                                "rule": "Les chiffres de l'article restent ceux mesurés contre le perceptron."}
    run = {"seconds": 60.0, "epochs_run": 10, "best_epoch": 6, "epoch_seconds": 5.0, "peak_gpu_mib": 2048.0, "message_edges_per_batch": 100}
    controls = ("gat_plain", "gat_cited", "gat_cited_noedge", "gat_citing", "gat_cited_alone", "mlp_plain", "mlp_cited")
    metas = {model: {"runs": {str(seed): run for seed in SEEDS[:MODELS[model][1]]}, "hyperparameters": {"lr": 0.001},
                     "hyperparameters_from": "gat_search"} for model in controls}
    summary |= {"generated": "2026-12-04 00:00:00 UTC", "draws": 60, "announced_hours": {"expected": 5.2, "max": 6.7},
                "announced_hours_nociting": {"expected": 3.4, "max": 4.2}, "announced_minutes_architecture": {"expected": 15, "max": 30},
                "planned_seeds": {model: MODELS[model][1] for model in controls}, "costs": costs(metas)}
    lines, conclusions = render(json.loads(json.dumps(summary)))
    text = "\n".join(lines)
    six = summary["architecture"]
    assert len(conclusions) == 6 and conclusions[3].startswith("**Contrôle 6") and conclusions[3] in text
    assert "### Contrôle 6 : la même décomposition à architecture égale" in text
    assert "`controls.architecture_rule`" in text and "restent ceux mesurés contre le perceptron" in text
    assert "complété aux graines 3 / 4" in text and "| Zéro saut sans les comptages | `mlp_cited` |" in text
    assert "| Position égale |" in text and "Contre le perceptron (contrôles 1 et 2)" in text
    assert "15 minutes attendues, 30 au pire" in text and "| 6 | `mlp_cited` |" in text
    confirmed = "à architecture égale aussi, les comptages apportent plus" in conclusions[3]
    assert confirmed == six["holds"] and confirmed != ("n'est pas confirmé" in conclusions[3])
    other = json.loads(json.dumps(summary))                     # the other branch of the rule
    other["architecture"]["holds"] = not six["holds"]
    assert ("n'est pas confirmé" in render(other)[1][3]) == six["holds"]
