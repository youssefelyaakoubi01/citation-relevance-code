"""Phase 11: what the control experiments and the saved scores say, as numbers.

The controls were asked by a cold review of the article, after the test split had been read: nothing is
selected from them, and they are reported whatever they give. They are:

1. the Embedding MLP without the five counts computed on the citation graph (``mlp_embeddings_6``);
2. the retained GAT with a classifier that does not read these counts (``gat_3_nocounts``);
3. the retained GAT with a classifier that reads one end of the edge alone (``gat_3_cited``,
   ``gat_3_citing``), and the same without the two messages between the ends of the edge to classify
   (``gat_3_cited_noedge``);
4. without any training: the standard deviation between seeds of the test metric of every model, and,
   for every paired difference the article reports, the difference seed by seed;
5. asked after the first four had been read: the retained GAT with a classifier that reads the cited work alone,
   on a sampled subgraph of that work from which the citing article is removed at every hop
   (``gat_3_cited_nociting``). A rule fixed before the launch (``controls.neighbourhood_rule``) says what its
   difference with the cited-only floor means; ``neighbourhood`` applies it.

6. asked after the coherence review of the article (phase R8): the decomposition at equal architecture. The model
   without message passing is no longer the perceptron but the network with zero hops, with the counts (``gat_0``,
   completed to the seeds of the retained model) and without them (``gat_0_nocounts``). A rule fixed before the
   launch (``controls.architecture_rule``) says what the text keeps; ``architecture`` applies it.

Also without training: what the pair counts, the in-degree of the cited work and the text add to the Embedding MLP
(``feature_gaps``), and how much the scores of the citing-only models vary (``score_spread``).

Everything is measured on the main set, per thematic category, with the paired bootstrap over the
citing articles (the same draws for every model, the same seeds on both sides of a difference).
``analyse`` returns a summary; ``eval/report_controls.py`` saves it and writes the report from it alone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, EvalSet, compare, evaluate, interval

logger = logging.getLogger("controls")

PR = tuple(f"auc_pr/{name}" for name in CATEGORY_KEYS)
ROC = tuple(f"auc_roc/{name}" for name in CATEGORY_KEYS)
KEYS = (MAIN, *PR)                       # what a difference is reported on
MODEL_KEYS = (*KEYS, *ROC)               # what a model is reported on

# difference -> (first model, second model): the two ways to split what the graph adds to the model that reads
# neither the counts nor the messages (roles filled by ``decomposition_pairs``)
DECOMPOSITION = {
    "total": ("gat", "mlp_plain"),                       # counts and message passing together
    "counts_without_messages": ("mlp", "mlp_plain"),     # the counts, in a model without message passing
    "messages_with_counts": ("gat", "mlp"),              # message passing, the counts being read
    "messages_without_counts": ("gat_plain", "mlp_plain"),   # message passing, no count read
    "counts_with_messages": ("gat", "gat_plain"),        # the counts, in a model that passes messages
}
ORDERS = {"counts_first": ("counts_without_messages", "messages_with_counts"),
          "messages_first": ("messages_without_counts", "counts_with_messages")}

# (model, seeds, scores of the test edges of the main set per seed, thresholds per seed) -> bootstrap samples
Sampler = Callable[[str, list[int], list[np.ndarray], list[dict[str, float]]], dict[str, np.ndarray]]


def spread(values: list[float]) -> dict[str, Any]:
    """A metric over the seeds: every value, mean, standard deviation (``np.std``, the convention of the project,
    and the sample one, n - 1), smallest and largest value."""
    array = np.asarray(values, dtype=np.float64)
    several = len(array) > 1
    return {"per_seed": [float(v) for v in array], "mean": float(array.mean()),
            "std": float(array.std()) if several else None, "std_sample": float(array.std(ddof=1)) if several else None,
            "min": float(array.min()), "max": float(array.max())}


def seed_gaps(first: list[float], second: list[float]) -> dict[str, Any]:
    """Difference seed by seed between two models run on the same seeds: every difference, their mean, the smallest
    and the largest, and how many seeds have the sign of the mean."""
    if len(first) != len(second):
        raise ValueError("les deux modèles n'ont pas le même nombre de graines")
    gaps = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    return {"per_seed": [float(v) for v in gaps], "mean": float(gaps.mean()), "min": float(gaps.min()),
            "max": float(gaps.max()), "same_sign": int((np.sign(gaps) == np.sign(gaps.mean())).sum()), "n": len(gaps)}


class Evaluator:
    """Per-seed metrics and bootstrap samples of the saved models on the main set, computed once per (model, seeds)."""

    def __init__(self, scores: dict[str, dict[int, dict[str, np.ndarray]]], thresholds: dict[str, dict[int, dict[str, float]]],
                 sets: dict[str, EvalSet], sampler: Sampler, level: float) -> None:
        """``scores[model][seed][split]`` and ``sets[split]`` hold the edges of the main set only, in the same order."""
        self.scores, self.thresholds, self.sets, self.sampler, self.level = scores, thresholds, sets, sampler, level
        self._done: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}

    def seeds(self, model: str) -> list[int]:
        return sorted(self.scores[model])

    def run(self, model: str, seeds: list[int] | None = None) -> dict[str, Any]:
        seeds = self.seeds(model) if seeds is None else list(seeds)
        missing = [seed for seed in seeds if seed not in self.scores[model]]
        if missing:
            raise SystemExit(f"{model} : graines absentes {missing}")
        key = (model, tuple(seeds))
        if key not in self._done:
            thresholds = [self.thresholds[model][seed] for seed in seeds]
            per_seed = {split: [evaluate(self.scores[model][seed][split], data, t) for seed, t in zip(seeds, thresholds, strict=True)]
                        for split, data in self.sets.items()}
            samples = self.sampler(model, seeds, [self.scores[model][seed]["test"] for seed in seeds], thresholds)
            self._done[key] = {"model": model, "seeds": seeds, "per_seed": per_seed, "samples": samples}
        return self._done[key]

    def entry(self, model: str, seeds: list[int] | None = None) -> dict[str, Any]:
        """A model as the report shows it: the main metric on validation, the metrics on test with their spread
        between seeds, and the bootstrap interval of each (mean of the seeds inside every draw)."""
        result = self.run(model, seeds)
        values = lambda split, key: [metrics[key] for metrics in result["per_seed"][split]]
        return {"model": model, "seeds": result["seeds"], "val": {MAIN: spread(values("val", MAIN))},
                "test": {key: spread(values("test", key)) for key in MODEL_KEYS},
                "interval": {key: list(interval(result["samples"][key], self.level)) for key in MODEL_KEYS}}

    def gap(self, first: str, second: str, seeds: list[int], keys: tuple[str, ...] = KEYS) -> dict[str, Any]:
        """``first`` minus ``second`` on the same seeds: the paired bootstrap (mean over the draws and percentile
        interval, as everywhere in the project), and the difference seed by seed on the whole test split."""
        a, b = self.run(first, seeds), self.run(second, seeds)
        out: dict[str, Any] = {"first": first, "second": second, "seeds": list(seeds), "keys": {}}
        for key in keys:
            by_seed = seed_gaps([m[key] for m in a["per_seed"]["test"]], [m[key] for m in b["per_seed"]["test"]])
            out["keys"][key] = {**compare(a["samples"][key], b["samples"][key], self.level), "by_seed": by_seed}
        stds = [spread([m[MAIN] for m in side["per_seed"]["test"]])["std"] for side in (a, b)]
        out["std_first"], out["std_second"] = stds
        out["tolerance"] = None if None in stds else float(max(stds))     # the rule of the validation choices, on test
        return out


def common_seeds(evaluator: Evaluator, models: list[str]) -> list[int]:
    return sorted(set.intersection(*[set(evaluator.seeds(model)) for model in models]))


def decomposition(evaluator: Evaluator, roles: dict[str, str]) -> dict[str, Any]:
    """What the graph adds to the model that reads neither the counts nor the messages, and its two parts in both
    orders. ``roles``: ``gat``, ``gat_plain`` (no count), ``mlp``, ``mlp_plain`` (no count) -> model names. On the
    seeds the four models share. The two parts of an order add up to the total by construction, in every draw."""
    seeds = common_seeds(evaluator, list(roles.values()))
    gaps = {name: evaluator.gap(roles[first], roles[second], seeds) for name, (first, second) in DECOMPOSITION.items()}
    for order, (one, two) in ORDERS.items():
        for key in KEYS:
            total = gaps[one]["keys"][key]["difference"] + gaps[two]["keys"][key]["difference"]
            if abs(total - gaps["total"]["keys"][key]["difference"]) > 1e-9:
                raise ValueError(f"les deux parts de l'ordre {order} ne redonnent pas le total pour {key}")
    return {"roles": roles, "seeds": seeds, "models": {role: evaluator.entry(model, seeds) for role, model in roles.items()},
            "gaps": gaps, "orders": {order: list(parts) for order, parts in ORDERS.items()}}


def equal_position(gaps: dict[str, dict[str, Any]], equal: dict[str, Any]) -> bool:
    """Do the counts add more than message passing at either position? Alone: the counts without message passing
    against message passing without the counts; second: the counts on top of message passing against message passing
    on top of the counts. Both comparisons are the one paired difference ``equal`` (the model without message passing
    that reads the counts minus the GAT without them), whose interval must exclude zero on the positive side."""
    part = {name: gaps[name]["keys"][MAIN]["difference"] for name in DECOMPOSITION}
    return bool(part["counts_without_messages"] > part["messages_without_counts"]
                and part["counts_with_messages"] > part["messages_with_counts"] and equal["keys"][MAIN]["low"] > 0)


def architecture(evaluator: Evaluator, roles: dict[str, str]) -> dict[str, Any]:
    """Control 6: the decomposition of ``decomposition`` at equal architecture. ``roles``: ``gat``, ``gat_plain``, and,
    in the places of the perceptron, ``mlp`` (the network with zero hops that reads the counts) and ``mlp_plain`` (the
    same without the counts). ``equal`` is the difference at equal position and ``holds`` what the rule fixed before the
    launch asks: the counts add more than message passing at either position."""
    out = decomposition(evaluator, roles)
    out["equal"] = evaluator.gap(roles["mlp"], roles["gat_plain"], out["seeds"])
    out["holds"] = equal_position(out["gaps"], out["equal"])
    return out


def one_end(evaluator: Evaluator, models: dict[str, str]) -> dict[str, Any]:
    """Control 3: the models that read one end of the edge. ``models``: ``gat_cited``, ``gat_cited_noedge``,
    ``gat_citing``, ``mlp_cited``, ``mlp_citing`` -> names. Differences on the seeds both sides share."""
    seeds = common_seeds(evaluator, list(models.values()))
    pairs = {"gat_cited_minus_mlp_cited": ("gat_cited", "mlp_cited"),
             "gat_cited_noedge_minus_mlp_cited": ("gat_cited_noedge", "mlp_cited"),
             "gat_cited_minus_gat_cited_noedge": ("gat_cited", "gat_cited_noedge"),
             "gat_citing_minus_mlp_citing": ("gat_citing", "mlp_citing")}
    return {"roles": models, "seeds": seeds, "models": {role: evaluator.entry(model, seeds) for role, model in models.items()},
            "gaps": {name: evaluator.gap(models[first], models[second], seeds, (*KEYS, *ROC))
                     for name, (first, second) in pairs.items()}}


def reach(flags: dict[int, np.ndarray], data: EvalSet) -> dict[str, Any]:
    """Share of the edges of ``data`` whose cited paper has its citing article among the neighbours it listens to,
    per category and per label, averaged over the seeds; ``flags[seed]`` is aligned with ``data``."""
    def share(mask: np.ndarray) -> dict[str, Any]:
        values = [float(flag[mask].mean()) for flag in flags.values()] if mask.any() else []
        return {"n": int(mask.sum()), "share": float(np.mean(values)) if values else None}

    out: dict[str, Any] = {"seeds": sorted(flags), "categories": {}}
    for c, name in enumerate(CATEGORY_KEYS):
        inside = data.category == c
        out["categories"][name] = {"references": share(inside & (data.y == 0)), "negatives": share(inside & (data.y == 1))}
    known = data.category >= 0
    out["total"] = {"references": share(known & (data.y == 0)), "negatives": share(known & (data.y == 1))}
    return out


def neighbourhood(evaluator: Evaluator, control: str, floor: str, without_edge: str, threshold: float,
                  flags: dict[int, np.ndarray] | None) -> dict[str, Any]:
    """Control 5 and its rule, fixed before the control was run: the paired difference between ``control`` (the cited
    work alone, its citing article removed from its subgraph) and the cited-only ``floor`` on the same seeds, main
    metric. An interval that contains zero, or a difference below ``threshold``: no cue from the neighbourhood of the
    cited work is detected beyond the floor (``verdict: none``); otherwise the difference is a residual cue
    (``verdict: residual``). ``indirect`` is what the paths from the citing article still add when only its two direct
    messages are removed (``without_edge`` minus ``control``); ``flags[seed]``: was the citing article sampled?"""
    seeds = common_seeds(evaluator, [control, floor, without_edge])
    gap = evaluator.gap(control, floor, seeds, (*KEYS, *ROC))
    main = gap["keys"][MAIN]
    residual = bool(main["excludes_zero"] and main["difference"] >= threshold)
    return {"control": control, "floor": floor, "seeds": seeds, "threshold": threshold, "model": evaluator.entry(control, seeds),
            "gap": gap, "indirect": evaluator.gap(without_edge, control, seeds, (*KEYS, *ROC)),
            "verdict": "residual" if residual else "none",
            "sampled": None if flags is None else reach(flags, evaluator.sets["test"])}


def feature_gaps(evaluator: Evaluator, gaps: list[list[str]]) -> list[dict[str, Any]]:
    """Differences between saved models that read different edge features (``[first, second, what it measures]``),
    on the seeds both have; no training."""
    return [{**evaluator.gap(first, second, common_seeds(evaluator, [first, second])), "what": what} for first, second, what in gaps]


def score_spread(by_seed: list[np.ndarray], data: EvalSet, quantiles: tuple[float, ...] = (0.05, 0.5, 0.95)) -> dict[str, Any]:
    """How much the scores of a model vary over the edges of ``data``, averaged over the seeds: standard deviation,
    some quantiles, and the share of the variance that lies between citing articles (1: every reference of an article
    has the same score)."""
    counts = np.bincount(data.article, minlength=data.n_articles).astype(np.float64)
    seen = counts > 0
    stds, shares, cuts = [], [], []
    for scores in by_seed:
        scores = np.asarray(scores, dtype=np.float64)
        means = np.bincount(data.article, weights=scores, minlength=data.n_articles)[seen] / counts[seen]
        between = float((counts[seen] * (means - scores.mean()) ** 2).sum() / len(scores))
        stds.append(float(scores.std()))
        shares.append(between / float(scores.var()) if scores.var() > 0 else None)
        cuts.append(np.quantile(scores, quantiles))
    known = [share for share in shares if share is not None]
    return {"n_seeds": len(by_seed), "std": float(np.mean(stds)), "between_articles": float(np.mean(known)) if known else None,
            "quantiles": {str(q): float(value) for q, value in zip(quantiles, np.mean(cuts, axis=0), strict=True)}}


def paper_gaps(evaluator: Evaluator, gaps: list[list[Any]], seeds: list[int], small: float) -> list[dict[str, Any]]:
    """Every paired difference the article reports (``[first, second, number of seeds]``), with its differences
    seed by seed; ``small`` marks the ones whose main-metric difference is below that threshold in absolute value."""
    out = []
    for first, second, n_seeds in gaps:
        entry = evaluator.gap(first, second, seeds[:n_seeds])
        difference = entry["keys"][MAIN]["difference"]
        entry["small"] = bool(abs(difference) < small)
        entry["within_tolerance"] = None if entry["tolerance"] is None else bool(abs(difference) <= entry["tolerance"])
        out.append(entry)
    return out


def costs(metas: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Duration, epochs and peak memory of the runs of the control models, from what each saved with its scores."""
    out = {}
    for model, meta in metas.items():
        runs = meta["runs"]
        mean = lambda name, runs=runs: float(np.mean([run[name] for run in runs.values()])) if all(name in run for run in runs.values()) else None
        out[model] = {"seeds": sorted(int(seed) for seed in runs), "hyperparameters": meta["hyperparameters"],
                      "hyperparameters_from": meta.get("hyperparameters_from"),
                      "seconds": float(sum(run["seconds"] for run in runs.values())), "run_seconds": mean("seconds"),
                      "epochs_run": mean("epochs_run"), "best_epoch": mean("best_epoch"),
                      "epoch_seconds": mean("epoch_seconds"), "peak_gpu_mib": mean("peak_gpu_mib"),
                      "message_edges_per_batch": mean("message_edges_per_batch")}
    return out


def analyse(evaluator: Evaluator, cfg: dict[str, Any], names: dict[str, str], article_models: list[str], seeds: list[int],
            eleventh: list[tuple[str, str]], flags: dict[int, np.ndarray] | None,
            sampled: dict[int, np.ndarray] | None = None) -> dict[str, Any]:
    """Every number of the report. ``names`` maps the roles of the analyses (``gat``, ``gat_plain``, ``mlp``,
    ``mlp_plain``, ``gat_cited``, ``gat_cited_noedge``, ``gat_citing``, ``mlp_cited``, ``mlp_citing``, and
    ``gat_cited_alone`` once control 5 is trained) to saved models; ``article_models`` are the models the article
    reports; ``eleventh`` the pairs (eleven features, ten); ``flags`` and ``sampled`` what ``control-reach`` measured
    for control 3 and for control 5. With the roles ``base`` and ``base_plain`` (the network with zero hops, with and
    without the counts), control 6: the decomposition at equal architecture."""
    test = evaluator.sets["test"]
    chance = {f"auc_pr/{name}": float(test.y[test.subset(c)].mean()) for c, name in enumerate(CATEGORY_KEYS)}
    chance[MAIN] = float(np.mean(list(chance.values())))
    split = lambda roles: {role: names[role] for role in roles}
    out: dict[str, Any] = {"split": "test", "level": evaluator.level, "small_gap": cfg["small_gap"], "seeds": list(seeds),
                           "chance": chance, "names": names}
    out["decomposition"] = decomposition(evaluator, split(("gat", "gat_plain", "mlp", "mlp_plain")))
    out["decomposition"]["equal"] = evaluator.gap(names["mlp"], names["gat_plain"], out["decomposition"]["seeds"])
    out["architecture"] = None
    if "base" in names:
        out["architecture"] = architecture(evaluator, {"gat": names["gat"], "gat_plain": names["gat_plain"],
                                                       "mlp": names["base"], "mlp_plain": names["base_plain"]})
    out["one_end"] = one_end(evaluator, split(("gat_cited", "gat_cited_noedge", "gat_citing", "mlp_cited", "mlp_citing")))
    out["one_end"]["reach"] = None if flags is None else reach(flags, test)
    varying = {role: names[role] for role in ("gat_citing", "mlp_citing", "gat")}
    out["one_end"]["score_spread"] = {
        role: score_spread([evaluator.scores[model][seed]["test"] for seed in out["one_end"]["seeds"]], test)
        for role, model in varying.items()}
    out["neighbourhood"] = None
    if "gat_cited_alone" in names:
        out["neighbourhood"] = neighbourhood(evaluator, names["gat_cited_alone"], names["mlp_cited"], names["gat_cited_noedge"],
                                             cfg["neighbourhood_rule"]["threshold"], sampled)
    out["feature_gaps"] = feature_gaps(evaluator, cfg.get("feature_gaps", []))
    out["eleventh"] = [evaluator.gap(first, second, common_seeds(evaluator, [first, second])) for first, second in eleventh]
    out["models"] = {model: evaluator.entry(model) for model in article_models}
    out["paper_gaps"] = paper_gaps(evaluator, cfg["gaps"], seeds, cfg["small_gap"])
    return out
