"""Genetic algorithm over the relations of the HAN, their neighbours and the self-loops, with its two points of
comparison.

Fitness: main metric on the validation split of the main set, shortened training at one hop, mean over two seeds
(``ga.evaluate``); the test split is never loaded by a search step. The self-loops are a gene: step 1 of the phase
(``loops`` of ``models.han``) showed that their effect depends on the relations the model reads.

Steps, in the order of ``scripts/ga_all.sh``; files in ``<scores_dir>/ga/``:

* ``estimate``: time of the cheapest and of the most expensive configuration, projected duration of everything
  below; stops before any search when the worst case exceeds ``ga.max_hours`` (``estimate.json``);
* ``enumerate``: the 31 subsets of the five relations with the default neighbours, without and with self-loops
  (``enumeration.json``);
* ``evolve``: the genetic algorithm (DEAP: tournament selection, uniform crossover; elitism; per-gene mutation),
  its state saved after every generation and resumed from there (``state.json``). It runs until it has evaluated
  ``ga.budget`` distinct configurations, the generation that reaches the budget being cut there, or until
  ``ga.max_generations``;
* ``random``: a random search with the drawing law of generation 0 and as many distinct configurations as the
  genetic algorithm evaluated (``random.json``);
* ``finalists``: the best configurations of each method on every seed of the configuration, and the configuration
  retained for each method: among the finalists within the tolerance between seeds of the best mean, the one with
  the fewest message edges per mini-batch, self-loops not counted (``selection.json``);
* ``retrain``: the retained configurations of the genetic algorithm and of the random search at the retained
  depth, full training, scores in the common format (``han_<d>_ga``, ``han_<d>_rs``; ``retrain.json``).

The randomness of the searches is a stream of its own, derived from the first seed of the configuration and saved
with the state: the trainings reseed the global generators and must not move it.
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from deap import base, creator, tools

from citation_relevance.data.extract import write_json_atomic
from citation_relevance.eval.scores import available_models
from citation_relevance.ga.evaluate import Evaluator, graph_evaluator, protocol_of, variant_of
from citation_relevance.ga.genome import (
    LOOPS,
    N_GENES,
    Space,
    all_configurations,
    config_key,
    decode,
    default_config,
    draw_distinct,
    enumerated,
    mutate,
)
from citation_relevance.models import han
from citation_relevance.models.gat import family_file, model_name, read_json, scores_dir, setup
from citation_relevance.utils.config import load_config

logger = logging.getLogger("ga")

FAMILY = "ga"
METHODS = {"enumeration": "enumeration.json", "evolve": "state.json", "random": "random.json"}
RETRAINED = {"evolve": "ga", "random": "rs"}          # method -> variant of the HAN (``han_<d>_ga``, ``han_<d>_rs``)

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)


# ====================================================================== randomness of a search
def initial_state(seed: int, stream: str) -> list:
    """State of the random stream of a search, from the seed of the configuration and the name of the search."""
    return freeze(random.Random(f"{seed}-{stream}").getstate())


def freeze(state: tuple) -> list:
    return [state[0], list(state[1]), state[2]]


def thaw(state: list) -> tuple:
    return (state[0], tuple(state[1]), state[2])


@contextmanager
def own_random(holder: dict) -> Iterator[None]:
    """Inside the block the global ``random`` (the one DEAP draws from) continues the stream kept in
    ``holder["random_state"]``; the state of the global generator is put back afterwards."""
    outer = random.getstate()
    random.setstate(thaw(holder["random_state"]))
    try:
        yield
    finally:
        holder["random_state"] = freeze(random.getstate())
        random.setstate(outer)


# ====================================================================== genetic algorithm
def check_budget(cfg: dict) -> None:
    """The budget must hold generation 0, and there must be room for a generation after it."""
    if cfg["budget"] < cfg["population"] or cfg["max_generations"] < 1 or cfg["elite"] >= cfg["population"]:
        raise SystemExit("budget, population ou nombre de générations incohérents (section ga de la configuration)")


def check_genes(saved: dict, name: str) -> None:
    """A file written for another chromosome (the first run had 11 genes) is not continued nor compared."""
    if saved.get("genes") != N_GENES:
        raise SystemExit(f"{name} vient d'un autre chromosome ({saved.get('genes', 11)} gènes au lieu de {N_GENES}) : "
                         "le ranger avant de relancer")


def next_generation(population: list, space: Space, cfg: dict) -> list:
    """Elites kept as they are; the others are children of parents chosen by tournament: uniform crossover, then
    mutation gene by gene. Draws from the global ``random`` (to be called inside ``own_random``)."""
    offspring = [creator.Individual(individual) for individual in tools.selBest(population, cfg["elite"])]
    probability = cfg["mutations_per_genome"] / N_GENES
    while len(offspring) < cfg["population"]:
        a, b = (creator.Individual(parent) for parent in tools.selTournament(population, 2, cfg["tournament"]))
        if random.random() < cfg["crossover_probability"]:
            tools.cxUniform(a, b, cfg["crossover_gene_probability"])
        for child in (a, b):
            if len(offspring) < cfg["population"]:
                offspring.append(creator.Individual(mutate(child, random, space, probability)))
    return offspring


def evolve(fitness: Callable[[dict], dict], space: Space, cfg: dict, seed: int, state: dict | None = None,
           save: Callable[[dict], None] | None = None) -> dict:
    """Run the genetic algorithm from ``state`` (None: from the start) until it has evaluated ``cfg["budget"]``
    distinct configurations or run ``cfg["max_generations"]`` generations.

    The generation that reaches the budget is cut: its individuals are evaluated in order, and those that would
    need one more new configuration are dropped (``truncated`` in its entry of the history).

    ``fitness(config)`` returns the evaluation of a configuration (``Evaluator.evaluate``). The state holds the
    last population and its fitness, the stream of random numbers, one entry per generation and the configurations
    in the order they were first evaluated; ``save(state)`` is called after every generation.
    """
    check_budget(cfg)
    state = state or {"seed": seed, "genes": N_GENES, "generations_done": 0, "population": [], "fitness": [], "history": [],
                      "order": [], "evaluations": {}, "random_state": initial_state(seed, "evolve"), "complete": False}
    if state["seed"] != seed:
        raise SystemExit("l'état sauvegardé de l'algorithme vient d'une autre graine")
    check_genes(state, "l'état sauvegardé de l'algorithme")
    population = [creator.Individual(genome) for genome in state["population"]]
    for individual, value in zip(population, state["fitness"], strict=True):
        individual.fitness.values = (value,)
    while not state["complete"]:
        generation = state["generations_done"]
        with own_random(state):
            candidates = (next_generation(population, space, cfg) if generation else
                          [creator.Individual(genome) for genome in draw_distinct(random, space, cfg["population"])])
        population, new = [], 0
        for individual in candidates:
            config = decode(list(individual), space)
            known = config_key(config) in state["evaluations"]
            if not known and len(state["order"]) >= cfg["budget"]:
                continue                                        # one configuration too many: the generation is cut here
            result = fitness(config)
            individual.fitness.values = (result["fitness"],)
            population.append(individual)
            if not known:
                state["evaluations"][result["key"]] = result
                state["order"].append(result["key"])
                new += 1
        values = [individual.fitness.values[0] for individual in population]
        keys = [config_key(decode(list(individual), space)) for individual in population]
        state["history"].append({"generation": generation, "genomes": [list(individual) for individual in population], "keys": keys,
                                 "fitness": values, "best": float(np.max(values)), "mean": float(np.mean(values)),
                                 "min": float(np.min(values)), "best_key": keys[int(np.argmax(values))],
                                 "new_evaluations": new, "distinct_evaluations": len(state["order"]),
                                 "distinct_in_population": len(set(keys)), "size": len(population),
                                 "truncated": len(population) < len(candidates)})
        state.update(generations_done=generation + 1, population=[list(individual) for individual in population],
                     fitness=values,
                     complete=len(state["order"]) >= cfg["budget"] or generation + 1 >= cfg["max_generations"])
        logger.info("génération %d : meilleure %.4f, moyenne %.4f, %d nouvelles évaluations (%d en tout)%s", generation,
                    np.max(values), np.mean(values), new, len(state["order"]),
                    f", coupée à {len(population)} individus" if len(population) < len(candidates) else "")
        if save is not None:
            save(state)
    return state


def random_search(fitness: Callable[[dict], dict], space: Space, n: int, seed: int,
                  save: Callable[[dict], None] | None = None) -> dict:
    """``n`` distinct configurations drawn with the law of generation 0 of the genetic algorithm, in a stream of
    their own, evaluated in the order of the draw."""
    genomes = draw_distinct(random.Random(f"{seed}-random"), space, n)
    out: dict[str, Any] = {"seed": seed, "genes": N_GENES, "budget": n, "genomes": genomes, "order": [], "evaluations": {},
                           "complete": False}
    for genome in genomes:
        result = fitness(decode(genome, space))
        out["evaluations"][result["key"]] = result
        out["order"].append(result["key"])
        if save is not None:
            save(out)
    out["complete"] = True
    if save is not None:
        save(out)
    return out


def best_so_far(values: list[float]) -> np.ndarray:
    return np.maximum.accumulate(np.asarray(values, dtype=np.float64))


def resampled_best(values: list[float], draws: int, seed: int, level: float = 0.9) -> dict[str, list[float]]:
    """Best fitness reached after n evaluations of a random search, n = 1..len(values): median and central interval
    over ``draws`` resamplings of its evaluations (with replacement: each resampling is another random search drawn
    from the configurations this one saw)."""
    array = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(0, len(array), size=(draws, len(array)))
    curves = np.maximum.accumulate(array[picks], axis=1)
    low, high = np.quantile(curves, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    return {"median": np.median(curves, axis=0).tolist(), "low": low.tolist(), "high": high.tolist(), "level": level, "draws": draws}


# ====================================================================== finalists and retained configuration
def top(evaluations: dict[str, dict], n: int) -> list[str]:
    """Keys of the ``n`` best configurations of a method (ties: by key, for a reproducible order)."""
    return sorted(evaluations, key=lambda key: (-evaluations[key]["fitness"], key))[:n]


def choose(finalists: list[dict]) -> dict[str, Any]:
    """Configuration retained among the finalists of a method. ``best_raw``: the best mean. Tolerance: the standard
    deviation between seeds of that best one. ``chosen``: among the finalists whose mean is within the tolerance of
    the best, the one with the fewest message edges per mini-batch (ties: the better mean, then the key). The
    message edges are those of the sampled mini-batch: the self-loops, added inside the model, are not counted, so
    that two configurations differing only by them are told apart by their mean."""
    best = min(finalists, key=lambda f: (-f["fitness"], f["key"]))
    tolerance = float(np.std(best["values"]))
    within = [f for f in finalists if f["fitness"] >= best["fitness"] - tolerance]
    chosen = min(within, key=lambda f: (f["message_edges_per_batch"], -f["fitness"], f["key"]))
    return {"best_raw": best["key"], "best_raw_fitness": best["fitness"], "tolerance": tolerance,
            "within_tolerance": [f["key"] for f in within], "chosen": chosen["key"], "chosen_fitness": chosen["fitness"],
            "chosen_message_edges_per_batch": chosen["message_edges_per_batch"]}


# ====================================================================== steps
def ga_file(cfg_all: dict, name: str) -> Path:
    return family_file(cfg_all, FAMILY, name)


def reference(cfg_all: dict) -> dict:
    path = han.reference_path(cfg_all)
    if not path.exists():
        raise SystemExit("han/reference.json absent : lancer `make han-loops-bg` d'abord (étape 1 de la phase 9)")
    return read_json(path)


def search_seeds(cfg_all: dict) -> list[int]:
    return cfg_all["seeds"][:cfg_all[FAMILY]["seeds_per_individual"]]


def context(cfg_all: dict, purpose: str) -> tuple[Evaluator, Space, Any]:
    """Evaluator of the real runs (validation only), space of the genes, bundle."""
    bundle, device = setup(cfg_all, purpose, eval_splits=("val",))            # no test split in any search step
    hp = read_json(family_file(cfg_all, han.FAMILY, "search.json"))["best_params"]
    evaluator = graph_evaluator(ga_file(cfg_all, "evaluations.jsonl"), protocol_of(cfg_all, hp), bundle, device)
    return evaluator, Space.from_config(cfg_all[FAMILY]["space"], cfg_all["graph"]["loader"]), bundle


def check_nearest_order(bundle: Any, space: Space, split: str = "train") -> dict[str, bool]:
    """In the nearest-neighbour files, the neighbours of a paper must come by decreasing similarity: the first k
    are then its k nearest. Checked on the real files before any search."""
    out = {}
    if "nearest" not in space.modes:
        return out
    for name in ("psp", "ptp"):
        src, dst = bundle.metapaths(split, "nearest")[name].to(bundle.x.device)
        value = torch.cat([(bundle.x[src[i:i + 2**18]] * bundle.x[dst[i:i + 2**18]]).sum(dim=1) for i in range(0, len(src), 2**18)])
        same = dst[1:] == dst[:-1]
        out[name] = bool((value[1:][same] <= value[:-1][same] + 1e-4).all())
        if not out[name]:
            raise SystemExit(f"{name} : les voisins les plus proches ne sont pas rangés par similarité décroissante")
    return out


def run_estimate(cfg_all: dict) -> None:
    """Projected duration of the searches and of the retraining, from one training of the cheapest and of the most
    expensive configuration (kept in the cache: they are real evaluations). Stops when the worst case exceeds
    ``ga.max_hours``. The limit bears on this run alone (decision of 2026-12-01): the hours of the trainings of the
    first run, made before the self-loops gene, are reported beside it and not counted in it."""
    cfg = cfg_all[FAMILY]
    evaluator, space, bundle = context(cfg_all, "Mesure de durée de l'algorithme génétique")
    order = check_nearest_order(bundle, space)
    seed = search_seeds(cfg_all)[0]
    cheap = {"references": False, "cited_by": min(space.counts), "pap": None, "psp": None, "ptp": None, LOOPS: False}
    costly = {"references": True, "cited_by": max(space.counts), "pap": max(space.counts),
              "psp": [space.modes[-1], max(space.counts)], "ptp": [space.modes[-1], max(space.counts)], LOOPS: True}
    first_run = sum(record["wall_seconds"] for record in evaluator.records.values() if record.get("first_run")) / 3600
    measured = {}
    for label, config in (("cheapest", cheap), ("most_expensive", costly)):
        result = evaluator.evaluate(config, [seed])
        measured[label] = {key: result[key] for key in ("key", "wall_seconds", "epoch_seconds", "message_edges_per_batch", "peak_gpu_mib")}
    per_seed = {"expected": (measured["cheapest"]["wall_seconds"] + measured["most_expensive"]["wall_seconds"]) / 2,
                "max": measured["most_expensive"]["wall_seconds"]}
    ref = reference(cfg_all)
    runs = read_json(scores_dir(cfg_all) / f"{ref['candidate']}.json")["runs"]                  # the full HAN at the retained depth
    full = [run["seconds"] for run in runs.values()]
    n_seeds, n_final = cfg["seeds_per_individual"], cfg_all[han.FAMILY]["depth_seeds"]
    hours: dict[str, dict[str, float]] = {}
    for label in ("expected", "max"):
        parts = {"enumeration": len(enumerated(space)) * n_seeds * per_seed[label],
                 "evolve": cfg["budget"] * n_seeds * per_seed[label],
                 "random": cfg["budget"] * n_seeds * per_seed[label],
                 "finalists": len(METHODS) * cfg["finalists"] * (len(cfg_all["seeds"]) - n_seeds) * per_seed[label],
                 "retrain": len(RETRAINED) * n_final * (float(np.mean(full)) * 0.75 if label == "expected" else max(full))}
        hours[label] = {**{key: round(value / 3600, 2) for key, value in parts.items()},
                        "total_hours": round(sum(parts.values()) / 3600, 2),
                        "with_first_run": round(sum(parts.values()) / 3600 + first_run, 2)}
    go = hours["max"]["total_hours"] <= cfg["max_hours"]
    write_json_atomic(ga_file(cfg_all, "estimate.json"), {
        "genes": N_GENES, "configurations": len(all_configurations(space)), "enumerated": len(enumerated(space)),
        "measured": measured, "seconds_per_training": per_seed, "full_model": ref["candidate"], "full_model_seconds": full,
        "first_run_hours": first_run, "hours": hours, "max_hours": cfg["max_hours"], "go": go, "nearest_sorted": order,
        "note": ("retrain expected: three quarters of the mean of the full model (a retained configuration reads at most as many "
                 "edges); the limit bears on total_hours, this run alone; with_first_run adds the trainings made before "
                 "the self-loops gene")})
    print(f"durée attendue {hours['expected']['total_hours']} h, au pire {hours['max']['total_hours']} h pour ce lancement ; "
          f"{round(first_run, 2)} h déjà consommées par le premier lancement, hors limite ({hours})")
    if not go:
        raise SystemExit(f"durée au pire de {hours['max']['total_hours']} h au-delà de {cfg['max_hours']} h : arrêt avant toute recherche")


def require_estimate(cfg_all: dict) -> None:
    path = ga_file(cfg_all, "estimate.json")
    if not path.exists() or not read_json(path)["go"]:
        raise SystemExit("lancer d'abord l'étape estimate : la durée doit être mesurée et tenir sous la limite")
    check_genes(read_json(path), "ga/estimate.json")


def run_enumerate(cfg_all: dict) -> None:
    """The 31 subsets of relations with the default neighbours, without and with self-loops."""
    require_estimate(cfg_all)
    evaluator, space, _ = context(cfg_all, "Énumération des combinaisons de relations, sans et avec auto-boucles")
    seeds, out = search_seeds(cfg_all), {"genes": N_GENES, "order": [], "evaluations": {}, "complete": False}
    for config in enumerated(space):
        result = evaluator.evaluate(config, seeds)
        out["evaluations"][result["key"]] = result
        out["order"].append(result["key"])
    write_json_atomic(ga_file(cfg_all, METHODS["enumeration"]), {**out, "complete": True, "seeds": seeds})


def run_evolve(cfg_all: dict) -> None:
    require_estimate(cfg_all)
    evaluator, space, _ = context(cfg_all, "Algorithme génétique")
    seeds, path = search_seeds(cfg_all), ga_file(cfg_all, METHODS["evolve"])
    state = read_json(path) if path.exists() else None
    if state and state["protocol"] != evaluator.protocol:
        raise SystemExit("ga/state.json vient d'un autre protocole : le supprimer avant de relancer")
    save = lambda current: write_json_atomic(path, {**current, "seeds": seeds, "protocol": evaluator.protocol,
                                                    "parameters": {k: cfg_all[FAMILY][k] for k in (
                                                        "population", "max_generations", "elite", "tournament", "crossover_probability",
                                                        "crossover_gene_probability", "mutations_per_genome", "budget")}})
    state = evolve(lambda config: evaluator.evaluate(config, seeds), space, cfg_all[FAMILY], cfg_all["seeds"][0], state, save)
    logger.info("algorithme terminé : %d générations, %d configurations distinctes, meilleure fitness %.4f",
                state["generations_done"], len(state["order"]), max(e["fitness"] for e in state["evaluations"].values()))


def run_random(cfg_all: dict) -> None:
    """Random search with the budget the genetic algorithm really used."""
    require_estimate(cfg_all)
    state_path = ga_file(cfg_all, METHODS["evolve"])
    if not state_path.exists() or not read_json(state_path)["complete"]:
        raise SystemExit("l'algorithme génétique n'est pas terminé : son budget fixe celui de la recherche aléatoire")
    check_genes(read_json(state_path), "ga/state.json")
    budget = len(read_json(state_path)["order"])
    evaluator, space, _ = context(cfg_all, "Recherche aléatoire")
    seeds, path = search_seeds(cfg_all), ga_file(cfg_all, METHODS["random"])
    out = random_search(lambda config: evaluator.evaluate(config, seeds), space, budget, cfg_all["seeds"][0],
                        lambda current: write_json_atomic(path, {**current, "seeds": seeds, "protocol": evaluator.protocol}))
    logger.info("recherche aléatoire terminée : %d configurations, meilleure fitness %.4f", budget,
                max(e["fitness"] for e in out["evaluations"].values()))


def run_finalists(cfg_all: dict) -> None:
    """The best configurations of every method on all the seeds, and the configuration retained for each."""
    require_estimate(cfg_all)
    cfg = cfg_all[FAMILY]
    results = {}
    for method, name in METHODS.items():
        path = ga_file(cfg_all, name)
        if not path.exists() or not read_json(path)["complete"]:
            raise SystemExit(f"étape {method} à terminer d'abord")
        check_genes(read_json(path), f"ga/{name}")
        results[method] = read_json(path)["evaluations"]
    evaluator, _, _ = context(cfg_all, "Finalistes de l'algorithme génétique")
    selection: dict[str, Any] = {"seeds": cfg_all["seeds"], "search_seeds": search_seeds(cfg_all), "finalists_per_method": cfg["finalists"],
                                 "genes": N_GENES, "methods": {}}
    for method, evaluations in results.items():
        finalists = [{**evaluator.evaluate(evaluations[key]["config"], cfg_all["seeds"]), "search_fitness": evaluations[key]["fitness"]}
                     for key in top(evaluations, cfg["finalists"])]
        selection["methods"][method] = {"finalists": finalists, **choose(finalists),
                                        "best_search_fitness": max(e["fitness"] for e in evaluations.values()),
                                        "distinct_evaluations": len(evaluations)}
        logger.info("%s : retenue %s (%.4f), meilleure moyenne brute %s (%.4f), tolérance %.4f", method,
                    selection["methods"][method]["chosen"], selection["methods"][method]["chosen_fitness"],
                    selection["methods"][method]["best_raw"], selection["methods"][method]["best_raw_fitness"],
                    selection["methods"][method]["tolerance"])
    write_json_atomic(ga_file(cfg_all, "selection.json"), selection)


def known_model(config: dict, space: Space, depth: int) -> str | None:
    """The model already trained that a configuration is, if any: the full HAN or the citation-only HAN, with or
    without self-loops (same relations, same neighbours, same mini-batches)."""
    self_loops = config[LOOPS]
    if config == default_config(space, self_loops=self_loops):
        return model_name(depth, "loops" if self_loops else "none", han.FAMILY)
    if config == default_config(space, ("references", "cited_by"), self_loops):
        return model_name(depth, "pp_loops" if self_loops else "pp", han.FAMILY)
    return None


def retrain_plan(chosen: dict[str, dict], space: Space, depth: int, available: set[str]) -> dict[str, dict]:
    """What to train for the retained configuration of each method: nothing when it is a model already trained, or
    the configuration of a method handled before it."""
    plan: dict[str, dict] = {}
    for method, extra in RETRAINED.items():
        config, key = chosen[method], config_key(chosen[method])
        known = known_model(config, space, depth)
        same = next((other for other, entry in plan.items() if entry["key"] == key), None)
        if known in available:
            plan[method] = {"key": key, "config": config, "model": known, "train": False, "same_as": known}
        elif same is not None:
            plan[method] = {"key": key, "config": config, "model": plan[same]["model"], "train": False, "same_as": same}
        else:
            plan[method] = {"key": key, "config": config, "model": model_name(depth, extra, han.FAMILY), "train": True, "extra": extra}
    return plan


def run_retrain(cfg_all: dict) -> None:
    """Full training, at the retained depth, of the retained configuration of the genetic algorithm and of the
    random search; scores of val and test in the common format (the final evaluation, not a search)."""
    selection = read_json(ga_file(cfg_all, "selection.json"))
    ref = reference(cfg_all)
    check_genes(selection, "ga/selection.json")
    space = Space.from_config(cfg_all[FAMILY]["space"], cfg_all["graph"]["loader"])
    depth, seeds = ref["depth"], cfg_all["seeds"][:cfg_all[han.FAMILY]["depth_seeds"]]
    chosen = {method: next(f["config"] for f in selection["methods"][method]["finalists"] if f["key"] == selection["methods"][method]["chosen"])
              for method in RETRAINED}
    plan = retrain_plan(chosen, space, depth, set(available_models(scores_dir(cfg_all))))
    path = ga_file(cfg_all, "retrain.json")
    previous = read_json(path)["methods"] if path.exists() else {}
    for method, entry in plan.items():
        if entry["train"] and method in previous and previous[method].get("train") and previous[method]["key"] != entry["key"]:
            raise SystemExit(f"{entry['model']} a été entraîné pour une autre configuration : le supprimer avant de relancer")
    bundle, device = setup(cfg_all, "Réentraînement des configurations retenues")
    hp = read_json(family_file(cfg_all, han.FAMILY, "search.json"))["best_params"]
    start = time.time()
    save = lambda complete: write_json_atomic(path, {"depth": depth, "seeds": seeds, "genes": N_GENES, "methods": plan,
                                                     "complete": complete, "step_seconds": round(time.time() - start, 1)})
    save(False)                                # before any training: a later run with another configuration is refused
    for entry in plan.values():
        if entry["train"]:
            han.VARIANTS[entry["extra"]] = variant_of(entry["config"], entry["extra"])
            by_seed = han.run_han(cfg_all, bundle, device, depth, entry["extra"], seeds, hp)
            entry["val"] = [by_seed[seed] for seed in seeds]
    save(True)


STEPS = {"estimate": run_estimate, "enumerate": run_enumerate, "evolve": run_evolve, "random": run_random,
         "finalists": run_finalists, "retrain": run_retrain}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=list(STEPS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    STEPS[args.step](load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
