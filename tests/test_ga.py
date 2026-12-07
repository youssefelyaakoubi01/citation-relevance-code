"""Tests of the genetic algorithm: chromosome, cached fitness, search loops, retained configuration, and the
configurations as variants of the HAN on the synthetic world."""

import copy
import json
import random
from itertools import pairwise

import numpy as np
import pytest
import torch
from test_gat import CPU, HP, LOADER, make_bundle
from test_graph import build_world

from citation_relevance.ga import search as ga_search
from citation_relevance.ga.evaluate import (
    Evaluator,
    graph_evaluator,
    read_records,
    release,
    train_config,
    variant_of,
)
from citation_relevance.ga.genome import (
    GENE_NAMES,
    LOOPS,
    N_GENES,
    RELATIONS,
    Space,
    active,
    all_configurations,
    config_key,
    decode,
    default_config,
    draw_distinct,
    encode,
    enumerated,
    mutate,
    random_genome,
    relation_subsets,
    repair,
)
from citation_relevance.graph.build import CITED_BY, CITES, VIEWS, build_nearest_metapaths, nearest_metapath
from citation_relevance.graph.build import METAPATHS as METAPATH_TABLES
from citation_relevance.graph.loaders import neighbor_settings
from citation_relevance.models import han
from citation_relevance.models.gat import model_name

SPACE = Space(counts=(5, 10, 20), modes=("random", "nearest"), default_count=20, default_citers=10, default_mode="random")
SMALL = Space.from_config({"counts": [2, 4, 5], "modes": ["random", "nearest"]}, LOADER)      # the synthetic world is capped at 5
GA = {"population": 8, "max_generations": 5, "elite": 2, "tournament": 3, "crossover_probability": 0.9,
      "crossover_gene_probability": 0.5, "mutations_per_genome": 1, "budget": 32}
PROTOCOL = {"hops": 1, "train_fraction": 0.5, "max_epochs": 2, "patience": 1, "batch_size": 64, "hyperparameters": HP}


# ====================================================================== chromosome
def test_the_space_has_3134_configurations_and_62_enumerated_ones():
    assert N_GENES == 12 == len(GENE_NAMES) == len(SPACE.sizes()) and GENE_NAMES[-1] == LOOPS == "self_loops"
    configurations = all_configurations(SPACE)
    assert len(configurations) == 2 * (2 * 4 * 4 * 7 * 7 - 1) == 3134
    assert sum(config[LOOPS] for config in configurations.values()) == 1567              # half of them with self-loops
    subsets = relation_subsets(SPACE)
    assert len(subsets) == 31 == len({config_key(c) for c in subsets}) and all(config_key(c) in configurations for c in subsets)
    assert subsets[0] == default_config(SPACE) and active(subsets[0]) == RELATIONS and not any(c[LOOPS] for c in subsets)
    both = enumerated(SPACE)
    assert len(both) == 62 == len({config_key(c) for c in both}) and both[:31] == subsets
    assert both[31:] == relation_subsets(SPACE, True) == [{**c, LOOPS: True} for c in subsets]
    assert config_key(default_config(SPACE)) == "ref1.cit10.pap20.psp-r20.ptp-r20"        # the key of the first run
    assert config_key(default_config(SPACE, self_loops=True)) == "ref1.cit10.pap20.psp-r20.ptp-r20.loops"
    assert Space.from_config({"counts": [5, 10, 20], "modes": ["random", "nearest"]},
                             {"metapath": [20, 5, 2], "citations": [10, 5, 2]}) == SPACE
    with pytest.raises(ValueError, match="défaut"):
        Space.from_config({"counts": [5, 10], "modes": ["random"]}, {"metapath": [20, 5, 2], "citations": [10, 5, 2]})


def test_silent_genes_do_not_change_the_configuration_and_encode_inverts_decode():
    genome = [1, 0, 0, 1, 0, 2, 1, 0, 2, 1, 0, 0]              # references and psp on; psp: 5 nearest neighbours
    config = decode(genome, SPACE)
    assert config == {"references": True, "cited_by": None, "pap": None, "psp": ["nearest", 5], "ptp": None, "self_loops": False}
    assert config_key(config) == "ref1.cit0.pap0.psp-n5.ptp0" and active(config) == ("references", "psp")
    other = [1, 0, 0, 1, 0, 0, 2, 0, 0, 1, 1, 0]               # only silent genes differ
    assert decode(other, SPACE) == config
    looped = decode([*genome[:-1], 1], SPACE)                  # the self-loops gene is never silent
    assert looped == {**config, "self_loops": True} and config_key(looped) == "ref1.cit0.pap0.psp-n5.ptp0.loops"
    for config in all_configurations(SPACE).values():
        assert decode(encode(config, SPACE), SPACE) == config
    with pytest.raises(ValueError, match="aucune relation"):
        decode([0] * 12, SPACE)
    with pytest.raises(ValueError, match="12 gènes"):
        decode([1] * 11, SPACE)                                 # a genome of the first run


def test_drawing_and_mutation_are_reproducible_and_always_leave_a_relation():
    assert repair([0] * 12, random.Random(0))[:5].count(1) == 1
    first = [random_genome(random.Random(3), SPACE) for _ in range(2)]
    assert first[0] == first[1]
    rng = random.Random(1)
    genomes = [random_genome(rng, SPACE) for _ in range(300)]
    assert all(any(g[:5]) for g in genomes) and all(0 <= v < size for g in genomes for v, size in zip(g, SPACE.sizes(), strict=True))
    base = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    assert mutate(list(base), random.Random(0), SPACE, 0.0) == base
    flipped = mutate(list(base), random.Random(0), SPACE, 1.0)
    assert all(a != b for a, b in zip(flipped[5:], base[5:], strict=True)) and any(flipped[:5])     # every gene moved, then repaired
    assert mutate(list(base), random.Random(5), SPACE, 0.3) == mutate(list(base), random.Random(5), SPACE, 0.3)
    drawn = draw_distinct(random.Random(2), SPACE, 40, seen={config_key(default_config(SPACE))})
    keys = [config_key(decode(g, SPACE)) for g in drawn]
    assert len(set(keys)) == 40 and config_key(default_config(SPACE)) not in keys


# ====================================================================== cached fitness
def synthetic_runner(calls):
    """A fitness that prefers few relations with many neighbours, plus a seed effect; it reseeds the global
    generators like a real training does."""
    def run(config, seed):
        calls.append((config_key(config), seed))
        random.seed(seed)
        np.random.seed(seed)
        value = 0.70 + 0.02 * bool(config["references"]) + 0.01 * (config["cited_by"] or 0) / 20 \
            + 0.004 * (config["psp"] is not None and config["psp"][0] == "nearest") - 0.003 * (config["pap"] is not None) \
            + 0.002 * (config["self_loops"] and config["cited_by"] is not None) + 0.001 * seed
        edges = 100 * bool(config["references"]) + (config["cited_by"] or 0) + (config["pap"] or 0) \
            + sum(config[name][1] for name in ("psp", "ptp") if config[name])
        return {"val_main_metric": value, "best_epoch": 1, "epochs_run": 2, "history": [value], "seconds": 1.0,
                "epoch_seconds": 0.5, "batches_per_epoch": 1, "train_edges": 1, "nodes_per_batch": 1,
                "message_edges_per_batch": edges, "peak_gpu_mib": 0.0, "wall_seconds": 1.0}
    return run


def test_a_configuration_is_never_trained_twice_under_the_same_protocol(tmp_path):
    calls, path = [], tmp_path / "ga" / "evaluations.jsonl"
    evaluator = Evaluator(path, PROTOCOL, synthetic_runner(calls))
    config = default_config(SPACE)
    first = evaluator.evaluate(config, [0, 1])
    assert first["fitness"] == pytest.approx(np.mean(first["values"])) and first["seeds"] == [0, 1] and evaluator.trained == 2
    assert evaluator.evaluate(copy.deepcopy(config), [0, 1]) == first and len(calls) == 2                # same object or not
    more = evaluator.evaluate(config, [0, 1, 2])
    assert len(calls) == 3 and more["values"][:2] == first["values"]
    again = Evaluator(path, PROTOCOL, synthetic_runner(calls))                                          # another process
    assert again.evaluate(config, [0, 1, 2]) == more and len(calls) == 3 and again.trained == 0
    assert len(path.read_text().splitlines()) == 3 and json.loads(path.read_text().splitlines()[0])["protocol"] == PROTOCOL
    shorter = Evaluator(path, {**PROTOCOL, "max_epochs": 1}, synthetic_runner(calls))                  # another experiment
    shorter.evaluate(config, [0])
    assert len(calls) == 4 and shorter.trained == 1
    looped = Evaluator(path, PROTOCOL, synthetic_runner(calls))                                         # another configuration
    assert looped.evaluate({**config, LOOPS: True}, [0])["key"] == first["key"] + ".loops" and len(calls) == 5


def test_the_evaluations_of_the_first_run_count_as_without_self_loops(tmp_path):
    """Before the gene, the self-loops were a field of the protocol (off) and the configurations had no such field."""
    path, calls = tmp_path / "evaluations.jsonl", []
    config = default_config(SPACE)
    old_config = {key: value for key, value in config.items() if key != LOOPS}
    result = synthetic_runner([])(config, 0)
    lines = [{"key": config_key(config), "config": old_config, "seed": seed, "protocol": {**PROTOCOL, "self_loops": False}, **result}
             for seed in (0, 1)]
    lines.append({**lines[0], "seed": 2, "protocol": {**PROTOCOL, "self_loops": True}})        # another model under that key
    lines.append({**lines[0], "seed": 3, "protocol": {**PROTOCOL, "max_epochs": 1, "self_loops": False}})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    before = path.read_text()
    records = read_records(path, PROTOCOL)
    assert [(r["seed"], r["config"], r["protocol"], r["first_run"]) for r in records] == [(0, config, PROTOCOL, True), (1, config, PROTOCOL, True)]
    evaluator = Evaluator(path, PROTOCOL, synthetic_runner(calls))
    assert evaluator.evaluate(config, [0, 1])["values"] == [result["val_main_metric"]] * 2 and not calls     # nothing trained again
    evaluator.evaluate({**config, LOOPS: True}, [0])
    evaluator.evaluate(config, [2])                                                              # the line with self-loops is not it
    assert calls == [(config_key(config) + ".loops", 0), (config_key(config), 2)]
    assert path.read_text().startswith(before) and len(path.read_text().splitlines()) == 6      # appended to, never rewritten
    new = [json.loads(line) for line in path.read_text().splitlines()[4:]]
    assert all(line["protocol"] == PROTOCOL and LOOPS in line["config"] for line in new)
    assert len(read_records(path, PROTOCOL)) == 4 and sum(r.get("first_run", False) for r in read_records(path, PROTOCOL)) == 2


# ====================================================================== search loops
def run_evolution(tmp_path, name, stop_after=None, state=None, cfg=GA):
    calls, saved = [], []
    evaluator = Evaluator(tmp_path / name / "evaluations.jsonl", PROTOCOL, synthetic_runner(calls))

    def save(current):
        saved.append(json.loads(json.dumps(current)))
        if stop_after is not None and current["generations_done"] == stop_after:
            raise KeyboardInterrupt

    try:
        final = ga_search.evolve(lambda config: evaluator.evaluate(config, [0, 1]), SPACE, cfg, 0, state, save)
    except KeyboardInterrupt:
        final = None
    return final, saved, calls


def test_the_genetic_algorithm_is_reproducible_keeps_its_elites_and_stays_in_budget(tmp_path):
    random.seed(123)
    outer = random.getstate()
    final, saved, calls = run_evolution(tmp_path, "a")
    assert random.getstate() != outer                      # the trainings reseed the global generator...
    again, _, _ = run_evolution(tmp_path, "b")
    assert final["history"] == again["history"] and final["order"] == again["order"]        # ...without moving the search
    assert final["complete"] and final["generations_done"] == len(final["history"]) == len(saved) <= GA["max_generations"]
    assert final["genes"] == 12
    best = [entry["best"] for entry in final["history"]]
    assert all(b >= a for a, b in pairwise(best)) and best[-1] > best[0]   # elitism; the search improves
    assert len(final["order"]) == len(set(final["order"])) == len(final["evaluations"]) <= GA["budget"]
    assert len(calls) == 2 * len(final["order"])                                               # two seeds, each trained once
    assert final["history"][0]["distinct_in_population"] == GA["population"]                   # generation 0: distinct draws
    assert all(len(entry["genomes"]) == entry["size"] for entry in final["history"])
    assert all(entry["size"] == GA["population"] for entry in final["history"] if not entry["truncated"])
    assert sum(entry["new_evaluations"] for entry in final["history"]) == len(final["order"])
    with pytest.raises(SystemExit, match="incohérents"):
        ga_search.check_budget({**GA, "budget": 7})


def test_the_genetic_algorithm_runs_until_its_budget_of_distinct_configurations(tmp_path):
    """Beyond any fixed number of generations: exactly the budget, the generation that reaches it being cut."""
    cfg = {**GA, "max_generations": 40, "budget": 37}
    final, _, calls = run_evolution(tmp_path, "budget", cfg=cfg)
    history = final["history"]
    assert final["complete"] and len(final["order"]) == len(set(final["order"])) == 37 and len(calls) == 2 * 37
    assert history[-1]["distinct_evaluations"] == 37 and all(entry["distinct_evaluations"] < 37 for entry in history[:-1])
    assert not any(entry["truncated"] for entry in history[:-1])
    last = history[-1]
    assert last["size"] == len(last["genomes"]) == len(final["population"]) == len(final["fitness"]) <= GA["population"]
    assert last["truncated"] == (last["size"] < GA["population"]) and last["size"] >= GA["elite"]      # the elites are known
    assert history[-1]["best"] >= history[-2]["best"] and len(history) > 5                             # more than the 5 of GA
    again, _, _ = run_evolution(tmp_path, "budget-again", cfg=cfg)
    assert again["history"] == history
    _, cut, _ = run_evolution(tmp_path, "budget-cut", stop_after=3, cfg=cfg)
    resumed, _, _ = run_evolution(tmp_path, "budget-cut", state=copy.deepcopy(cut[-1]), cfg=cfg)
    assert resumed["history"] == history and resumed["order"] == final["order"]
    done, _, more = run_evolution(tmp_path, "budget", state=copy.deepcopy(final), cfg=cfg)            # complete: nothing more
    assert done["history"] == history and not more
    capped, _, _ = run_evolution(tmp_path, "capped", cfg={**GA, "max_generations": 3, "budget": 1000})
    assert capped["complete"] and capped["generations_done"] == 3 and len(capped["order"]) < 1000
    assert not any(entry["truncated"] for entry in capped["history"])
    out = ga_search.random_search(lambda config: Evaluator(tmp_path / "r.jsonl", PROTOCOL, synthetic_runner([])).evaluate(config, [0]),
                                  SPACE, len(final["order"]), 0)
    assert len(out["order"]) == 37 == out["budget"]                                                   # the same number


def test_the_genetic_algorithm_resumes_from_its_saved_state(tmp_path):
    whole, _, _ = run_evolution(tmp_path, "whole")
    _, saved, _ = run_evolution(tmp_path, "cut", stop_after=2)
    assert saved[-1]["generations_done"] == 2 and not saved[-1]["complete"]
    done = {key for entry in saved[-1]["history"] for key in entry["keys"]}
    resumed, _, calls = run_evolution(tmp_path, "cut", state=copy.deepcopy(saved[-1]))        # the state is updated in place
    assert resumed["history"] == whole["history"] and resumed["order"] == whole["order"]
    assert resumed["population"] == whole["population"] and resumed["random_state"] == whole["random_state"]
    assert calls and not {key for key, _ in calls} & done                                     # nothing trained again
    with pytest.raises(SystemExit, match="autre graine"):
        ga_search.evolve(lambda config: {}, SPACE, GA, 1, saved[-1])
    for first_run in ({**saved[-1], "genes": 11}, {k: v for k, v in saved[-1].items() if k != "genes"}):
        with pytest.raises(SystemExit, match="autre chromosome"):                             # a state of the first run
            ga_search.evolve(lambda config: {}, SPACE, GA, 0, first_run)


def test_random_search_has_the_budget_and_the_drawing_law_of_generation_zero(tmp_path):
    calls = []
    evaluator = Evaluator(tmp_path / "evaluations.jsonl", PROTOCOL, synthetic_runner(calls))
    fitness = lambda config: evaluator.evaluate(config, [0, 1])
    out = ga_search.random_search(fitness, SPACE, 25, 0)
    assert out["complete"] and len(out["order"]) == len(set(out["order"])) == 25 == out["budget"] and len(calls) == 50
    assert out["genes"] == 12 and all(len(genome) == 12 for genome in out["genomes"])
    assert out["order"] == ga_search.random_search(fitness, SPACE, 25, 0)["order"] and len(calls) == 50      # cached, same draws
    assert out["order"] != ga_search.random_search(fitness, SPACE, 25, 1)["order"]
    assert out["genomes"] == draw_distinct(random.Random("0-random"), SPACE, 25)
    state, _, _ = run_evolution(tmp_path, "ga")
    assert state["history"][0]["keys"] != out["order"][:GA["population"]]                     # its own stream


def test_resampled_best_is_reproducible_and_bounded_by_the_values():
    values = [0.70, 0.74, 0.71, 0.73, 0.72, 0.69, 0.75, 0.70]
    assert ga_search.best_so_far(values).tolist() == [0.70, 0.74, 0.74, 0.74, 0.74, 0.74, 0.75, 0.75]
    band = ga_search.resampled_best(values, 500, 0)
    assert band == ga_search.resampled_best(values, 500, 0) and band != ga_search.resampled_best(values, 500, 1)
    low, median, high = (np.array(band[key]) for key in ("low", "median", "high"))
    assert len(median) == len(values) and (low <= median).all() and (median <= high).all()
    assert (np.diff(median) >= 0).all() and low.min() >= min(values) and high.max() <= max(values)
    assert band["level"] == 0.9 and high[-1] == max(values)


# ====================================================================== retained configuration
def finalist(key, values, edges):
    return {"key": key, "values": values, "fitness": float(np.mean(values)), "message_edges_per_batch": edges}


def test_the_retained_configuration_is_the_lightest_within_the_tolerance_of_the_best():
    best = finalist("best", [0.740, 0.744, 0.742, 0.746, 0.738], 300_000)         # mean 0.742, std 0.00283
    light = finalist("light", [0.740, 0.740, 0.740, 0.740, 0.740], 100_000)       # within the tolerance
    lighter_but_far = finalist("far", [0.730] * 5, 50_000)                        # outside
    heavy = finalist("heavy", [0.7415] * 5, 400_000)
    choice = ga_search.choose([heavy, best, lighter_but_far, light])
    assert choice["best_raw"] == "best" and choice["best_raw_fitness"] == pytest.approx(0.742)
    assert choice["tolerance"] == pytest.approx(np.std(best["values"])) and choice["chosen"] == "light"
    assert set(choice["within_tolerance"]) == {"best", "light", "heavy"}
    alone = ga_search.choose([best, lighter_but_far])
    assert alone["chosen"] == "best" == alone["best_raw"]
    evaluations = {"a": {"fitness": 0.72}, "b": {"fitness": 0.74}, "c": {"fitness": 0.74}, "d": {"fitness": 0.70}}
    assert ga_search.top(evaluations, 3) == ["b", "c", "a"]


def test_a_retained_configuration_already_trained_is_not_trained_again():
    full, pp = default_config(SPACE), default_config(SPACE, ("references", "cited_by"))
    looped = lambda config: {**config, LOOPS: True}
    assert ga_search.known_model(looped(full), SPACE, 2) == "han_2_loops" and ga_search.known_model(full, SPACE, 2) == "han_2"
    assert ga_search.known_model(looped(pp), SPACE, 2) == "han_2_pp_loops" and ga_search.known_model(pp, SPACE, 2) == "han_2_pp"
    other = {**full, "psp": ["nearest", 10]}
    assert ga_search.known_model(other, SPACE, 2) is None and ga_search.known_model(looped(other), SPACE, 2) is None
    available = {"han_2", "han_2_loops", "han_2_pp_loops"}
    plan = ga_search.retrain_plan({"evolve": other, "random": other}, SPACE, 2, available)
    assert plan["evolve"]["train"] and plan["evolve"]["model"] == "han_2_ga" == model_name(2, "ga", "han")
    assert not plan["random"]["train"] and plan["random"]["model"] == "han_2_ga" and plan["random"]["same_as"] == "evolve"
    plan = ga_search.retrain_plan({"evolve": looped(pp), "random": {**full, "pap": None}}, SPACE, 2, available)
    assert plan["evolve"] == {"key": config_key(looped(pp)), "config": looped(pp), "model": "han_2_pp_loops", "train": False,
                              "same_as": "han_2_pp_loops"}
    assert plan["random"]["train"] and plan["random"]["model"] == "han_2_rs"
    plan = ga_search.retrain_plan({"evolve": other, "random": looped(other)}, SPACE, 2, available)   # the gene alone: two models
    assert plan["evolve"]["train"] and plan["random"]["train"] and plan["random"]["model"] == "han_2_rs"
    plan = ga_search.retrain_plan({"evolve": looped(full), "random": pp}, SPACE, 2, {"han_2"})        # neither is available
    assert plan["evolve"]["train"] and plan["random"]["train"]
    plan = ga_search.retrain_plan({"evolve": full, "random": full}, SPACE, 2, available)
    assert [entry["model"] for entry in plan.values()] == ["han_2", "han_2"] and not any(entry["train"] for entry in plan.values())


def test_the_self_loops_are_a_gene_and_not_a_setting_of_the_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(han, "reference_path", lambda cfg_all: tmp_path / "reference.json")
    with pytest.raises(SystemExit, match="han-loops-bg"):
        ga_search.reference({})
    cfg_all = {"ga": {"hops": 1, "train_fraction": 0.5, "max_epochs": 6, "patience": 2}, "han": {"batch_size": 2048}}
    protocol = ga_search.protocol_of(cfg_all, HP)
    assert LOOPS not in protocol and protocol["hops"] == 1 and protocol["hyperparameters"] == HP
    for self_loops in (True, False):
        assert variant_of(default_config(SPACE, self_loops=self_loops), "x").self_loops is self_loops
    for saved in ({"genes": 11}, {}):
        with pytest.raises(SystemExit, match="autre chromosome"):
            ga_search.check_genes(saved, "ga/estimate.json")
    ga_search.check_genes({"genes": 12}, "ga/estimate.json")


# ====================================================================== configurations as variants of the HAN
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("ga"))


@pytest.fixture(scope="module")
def nearest(world):
    x = torch.nn.functional.normalize(world["x"], dim=1)
    return build_nearest_metapaths(world["store"], world["metapaths"], x, 5, ["psp", "ptp"])[0]


def bundle_of(world, nearest, metapaths=None, eval_splits=("val",)):
    bundle = make_bundle(world["store"], world["x"], eval_splits=eval_splits)
    views = ("train", *eval_splits)                      # as on disk: only the views of the run can be read
    bundle._metapaths = {view: (metapaths or world["metapaths"])[view] for view in views}
    bundle._nearest = {view: nearest[view] for view in views}
    return bundle


def test_the_first_neighbours_of_a_nearest_file_are_the_nearest(world, nearest):
    store, x = world["store"], torch.nn.functional.normalize(world["x"], dim=1)
    level = store["paper_level"].numpy()
    for view in VIEWS:
        for name in ("psp", "ptp"):
            papers, entities = store["edges"][METAPATH_TABLES[name]]["index"].numpy()
            for count in (2, 4):
                cut = han.first_per_target(nearest[view][name], count)
                expected, _ = nearest_metapath(papers, entities, level <= han.LEVELS[view], x, count)
                assert torch.equal(cut, expected), (view, name, count)
            assert torch.equal(han.first_per_target(nearest[view][name], 5), nearest[view][name])
        random_file = world["metapaths"][view]["pap"]
        cut = han.first_per_target(random_file, 2)
        pairs = set(zip(*random_file.numpy().tolist(), strict=True))
        assert set(zip(*cut.numpy().tolist(), strict=True)) <= pairs and torch.bincount(cut[1]).max() == 2
        assert len(torch.unique(cut[1])) == len(torch.unique(random_file[1]))                 # every target keeps neighbours
    with pytest.raises(ValueError, match="groupées"):
        han.first_per_target(torch.tensor([[0, 1, 2], [1, 0, 1]]), 1)


def test_a_configuration_only_samples_and_reads_its_relations(world, nearest):
    bundle = bundle_of(world, nearest)
    config = {"references": True, "cited_by": None, "pap": 2, "psp": ["nearest", 4], "ptp": None, "self_loops": True}
    variant = variant_of(config, "ga:test")
    assert variant.relations == (CITED_BY, ("paper", "pap", "paper"), ("paper", "psp", "paper")) and variant.self_loops
    assert variant.metapaths == (("pap", "random", 2), ("psp", "nearest", 4)) and variant.citers is None
    assert han.configured_neighbours(variant, LOADER) == {CITED_BY: [-1, 3, 2], CITES: [0, 0, 0]}
    sampled = variant_of({**config, "cited_by": 2}, "x")
    assert han.configured_neighbours(sampled, LOADER) == {CITED_BY: [-1, 3, 2], CITES: [2, 3, 2]}
    han.VARIANTS["ga:test"] = variant
    try:
        graph = han.configured_graph(bundle, "val", variant)
        assert set(graph.edge_types) == {CITES, CITED_BY, ("paper", "pap", "paper"), ("paper", "psp", "paper")}
        assert torch.equal(graph["paper", "psp", "paper"].edge_index, han.first_per_target(nearest["val"]["psp"], 4))
        settings = neighbor_settings(graph, LOADER, 2, han.configured_neighbours(variant, LOADER))
        assert settings[CITES] == [0, 0] and settings[CITED_BY] == [-1, 3] and settings[("paper", "pap", "paper")] == [5, 2]
        with pytest.raises(ValueError, match="voisins"):
            neighbor_settings(graph, LOADER, 2, {CITES: [0]})
        for hops in (1, 2):
            provider, _ = han.han_batches(bundle, "val", bundle.supervised("val"), hops, False, 0, 64, "ga:test")
            batch = next(iter(provider()))
            assert set(batch.edges) == set(variant.relations) and batch.edges[CITED_BY].shape[1] > 0
            n_id = batch.n_id.numpy()
            for name, source in (("pap", han.first_per_target(world["metapaths"]["val"]["pap"], 2)),
                                 ("psp", han.first_per_target(nearest["val"]["psp"], 4))):
                src, dst = batch.edges[("paper", name, "paper")].numpy()
                assert len(src) > 0 and set(zip(n_id[src].tolist(), n_id[dst].tolist(), strict=True)) <= set(zip(*source.numpy().tolist(), strict=True))
        assert ("han", "val", "ga:test") in bundle.cache
        release(bundle, "ga:test")
        assert not [key for key in bundle.cache if key[2] == "ga:test"]
    finally:
        del han.VARIANTS["ga:test"]


def test_fitness_trains_on_validation_only_and_ignores_the_relations_switched_off(world, nearest):
    generator = torch.Generator().manual_seed(0)
    scramble = lambda paths: {view: {name: (torch.stack([index[0], index[1][torch.randperm(index.shape[1], generator=generator)]])
                                            if name == "ptp" else index) for name, index in by_name.items()}
                              for view, by_name in paths.items()}
    scrambled = {view: {name: index[:, torch.argsort(index[1], stable=True)] for name, index in by_name.items()}
                 for view, by_name in scramble(world["metapaths"]).items()}
    config = {"references": True, "cited_by": 4, "pap": 5, "psp": ["random", 5], "ptp": None, "self_loops": True}
    with_ptp = {**config, "ptp": ["random", 5]}
    results = {}
    for label, paths in (("plain", world["metapaths"]), ("scrambled", scrambled)):
        bundle = bundle_of(world, nearest, paths)
        results[label] = {key: train_config(bundle, CPU, c, PROTOCOL, 0) for key, c in (("without", config), ("with", with_ptp))}
        assert not han.VARIANTS.keys() & {f"ga:{config_key(config)}", f"ga:{config_key(with_ptp)}"}      # unregistered afterwards
    assert results["plain"]["without"]["history"] == results["scrambled"]["without"]["history"]          # ptp is not read
    assert results["plain"]["with"]["history"] != results["scrambled"]["with"]["history"]
    assert results["plain"]["with"]["message_edges_per_batch"] > results["plain"]["without"]["message_edges_per_batch"]
    assert 0 <= results["plain"]["without"]["val_main_metric"] <= 1 and results["plain"]["without"]["epochs_run"] <= 2
    loops_off = train_config(bundle_of(world, nearest), CPU, {**config, "self_loops": False}, PROTOCOL, 0)
    assert loops_off["history"] != results["plain"]["without"]["history"]                               # another model...
    for key in ("message_edges_per_batch", "nodes_per_batch", "train_edges"):                          # ...on the same mini-batches:
        assert loops_off[key] == results["plain"]["without"][key]                                      # self-loops are not counted


def test_the_search_never_loads_the_test_split(world, nearest, tmp_path):
    with pytest.raises(RuntimeError, match="test"):
        graph_evaluator(tmp_path / "e.jsonl", PROTOCOL, bundle_of(world, nearest, eval_splits=("val", "test")), CPU)
    bundle = bundle_of(world, nearest)
    evaluator = graph_evaluator(tmp_path / "e.jsonl", PROTOCOL, bundle, CPU)
    result = evaluator.evaluate(default_config(SMALL, ("references", "pap")), [0, 1])
    assert len(result["values"]) == 2 and evaluator.trained == 2 and not [key for key in bundle.cache if str(key[2]).startswith("ga:")]
    assert "test" not in bundle._supervised and "test" not in bundle._metapaths
    with pytest.raises(RuntimeError, match="test"):
        bundle.metapaths("test")


# ====================================================================== report helpers
def test_report_describes_configurations_and_counts_only_the_genes_that_speak(tmp_path):
    from citation_relevance.eval.report_genetic import (
        describe,
        fig_fitness,
        first_run_annex,
        gene_frequencies,
    )

    assert describe(default_config(SPACE)) == ("références (toutes) ; cité par (10) ; P-A-P (20) ; P-S-P (hasard, 20) ; "
                                               "P-T-P (hasard, 20) ; sans auto-boucles")
    assert describe({"references": False, "cited_by": None, "pap": None, "psp": ["nearest", 5], "ptp": None,
                     "self_loops": True}) == "P-S-P (plus proches, 5) ; avec auto-boucles"
    genomes = [[1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],   # psp: nearest, 5 ; self-loops
               [1, 0, 0, 1, 0, 2, 2, 2, 2, 0, 1, 0],   # psp: random, 20 ; the genes of the relations off are silent
               [1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1],   # ptp: nearest, 10 ; self-loops
               [1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]]
    frequencies = gene_frequencies(genomes, SPACE)
    assert frequencies["self_loops"] == 0.75
    assert frequencies["n"] == 4 and frequencies["relations"] == {"references": 1.0, "cited_by": 0.5, "pap": 0.0, "psp": 0.5, "ptp": 0.25}
    assert frequencies["counts"]["psp"] == {"5": 0.5, "10": 0.0, "20": 0.5} and frequencies["modes"]["psp"] == {"random": 0.5, "nearest": 0.5}
    assert frequencies["counts"]["cited_by"] == {"5": 0.5, "10": 0.5, "20": 0.0} and frequencies["modes"]["ptp"] == {"random": 0.0, "nearest": 1.0}
    assert frequencies["counts"]["pap"] == {"5": None, "10": None, "20": None} and "references" not in frequencies["counts"]
    state, _, _ = run_evolution(tmp_path, "figure")
    values = [state["evaluations"][key]["fitness"] for key in state["order"]]
    band = ga_search.resampled_best(values, 200, 0)
    name = fig_fitness(state["history"], ga_search.best_so_far(values), ga_search.best_so_far(values[::-1]), band, max(values), tmp_path)
    assert name == "09_fitness.png" and (tmp_path / name).stat().st_size > 10_000
    # appendix: a first run kept in its own directory (its history has no size nor truncated field)
    cfg_all = {"seeds": [0, 1], "ga": {"population": 8, "resampling_draws": 200, "resampling_level": 0.9}}
    row = lambda label, cells: f"| {label} | " + " | ".join(cells) + " |"
    marks_of = lambda n: sorted({8, n // 2, n})
    assert first_run_annex(tmp_path / "absent", cfg_all, tmp_path, row, marks_of) == []
    first = tmp_path / "first"
    first.mkdir()
    old_history = [{key: value for key, value in entry.items() if key not in ("size", "truncated")} for entry in state["history"]]
    (first / "state.json").write_text(json.dumps({**state, "history": old_history, "seeds": [0, 1]}))
    (first / "random.json").write_text(json.dumps({"order": state["order"][::-1], "evaluations": state["evaluations"]}))
    (first / "enumeration.json").write_text(json.dumps({"order": state["order"][:3],
                                                        "evaluations": {key: state["evaluations"][key] for key in state["order"][:3]}}))
    annex = first_run_annex(first, cfg_all, tmp_path, row, marks_of)
    assert annex[0].startswith("## Annexe") and (tmp_path / "09_fitness_first_run.png").stat().st_size > 10_000
    assert any("seconde exécution" in line and "sans auto-boucles" in line for line in annex)
    assert sum(line.startswith("| ") and line.split(" | ")[0][2:].isdigit() for line in annex) >= len(old_history) + 2
