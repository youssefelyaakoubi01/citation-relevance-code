"""Subgroup analyses of phase 10: the saved scores, evaluated on parts of the test split.

Nothing is trained. A subgroup is a set of edges of the **main set** of the test split, selected by a
flag column of ``edges_labeled`` (``citing_non_english``, ``cited_non_english``, ``cited_retracted``)
or by the ``shares_author`` feature. A negative belongs to the subgroup of **its own** cited paper,
not to that of the reference it replaces: the prevalence of a subgroup is therefore not the 15 % of
the construction, and AUC-PR values of two subgroups are only comparable next to their prevalences.

Rules
-----
* Metrics stay **inside a thematic category**. A category of a subgroup is measured only when it
  holds at least ``min_count`` real references and ``min_count`` negatives; below that, only the
  counts and the distribution of the scores are given, without any metric or interval.
* The main metric (mean of the three AUC-PR) exists only when the three categories are measured.
* Intervals and gaps use the paired bootstrap on the citing articles, with the draws of the whole
  test split restricted to the subgroup (``EvalSet.restrict`` keeps the article numbers).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from citation_relevance.eval.metrics import (
    CATEGORY_KEYS,
    CHUNK,
    EvalSet,
    average_precision,
    compare,
    interval,
    roc_auc,
)
from citation_relevance.features.edge_features import MAIN_SET

FLAGS = ("citing_non_english", "cited_non_english", "cited_retracted")   # columns of edges_labeled, never labels
SHARED_AUTHOR = "shares_author"                                            # column of edge_features
REPORTED = ("auc_pr", "auc_roc")
ALL = "all"                                                                # every edge of a subgroup, categories pooled

# (model, scores of each seed, edges, categories to measure) -> bootstrap samples of every metric key
Sampler = Callable[[str, list[np.ndarray], EvalSet, tuple[str, ...]], dict[str, np.ndarray]]


def load_flags(labels_dir: Path, features_dir: Path) -> pd.DataFrame:
    """One row per labeled edge, in the order of ``edges_labeled``: the flag columns, the shared author and
    the main set. The two files must describe the same edges in the same order."""
    keys = ["citing_id", "cited_id"]
    labeled = pq.read_table(labels_dir / "edges_labeled.parquet", columns=[*keys, *FLAGS]).to_pandas()
    features = pq.read_table(features_dir / "edge_features.parquet", columns=[*keys, SHARED_AUTHOR, MAIN_SET]).to_pandas()
    if len(labeled) != len(features) or any((labeled[key].to_numpy() != features[key].to_numpy()).any() for key in keys):
        raise ValueError("edges_labeled et edge_features ne décrivent pas les mêmes arêtes dans le même ordre")
    return pd.DataFrame({**{name: labeled[name].to_numpy(dtype=bool) for name in FLAGS},
                         SHARED_AUTHOR: features[SHARED_AUTHOR].to_numpy(dtype=bool),
                         MAIN_SET: features[MAIN_SET].to_numpy(dtype=bool)})


# ====================================================================== sizes and the threshold
def _count(y: np.ndarray) -> dict[str, Any]:
    negatives = int(y.sum())
    return {"references": len(y) - negatives, "negatives": negatives,
            "prevalence": negatives / len(y) if len(y) else None}


def counts(data: EvalSet) -> dict[str, Any]:
    """Real references, negatives and prevalence of a set of edges, per thematic category and over the three;
    number of citing articles; edges whose category is unknown are counted apart and never measured."""
    known = data.category >= 0
    return {"articles": len(np.unique(data.article)),
            "categories": {name: _count(data.y[data.subset(c)]) for c, name in enumerate(CATEGORY_KEYS)},
            "total": _count(data.y[known]), "uncategorized": int((~known).sum())}


def eligible(size: dict[str, Any], min_count: int) -> tuple[str, ...]:
    """The categories with enough real references and enough negatives to be measured."""
    return tuple(name for name in CATEGORY_KEYS
                 if min(size["categories"][name]["references"], size["categories"][name]["negatives"]) >= min_count)


# ====================================================================== metrics of a subgroup
def evaluate_subgroup(scores: list[np.ndarray], data: EvalSet, categories: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Mean and standard deviation over the seeds of AUC-PR and AUC-ROC in the given categories; their mean over
    the categories (the main metric, for AUC-PR) only when the three are given."""
    values: dict[str, list[float]] = {}
    for c, name in enumerate(CATEGORY_KEYS):
        if name not in categories:
            continue
        idx = data.subset(c)
        values[f"auc_pr/{name}"] = [float(average_precision(data.y[idx], score[idx])[0]) for score in scores]
        values[f"auc_roc/{name}"] = [float(roc_auc(data.y[idx], score[idx])[0]) for score in scores]
    if tuple(categories) == CATEGORY_KEYS:
        for metric in REPORTED:
            values[f"{metric}/mean"] = np.mean([values[f"{metric}/{name}"] for name in CATEGORY_KEYS], axis=0).tolist()
    return {key: {"mean": float(np.mean(v)), "std": float(np.std(v)) if len(v) > 1 else None} for key, v in values.items()}


def mean_score(scores: list[np.ndarray]) -> np.ndarray:
    """Score of every edge averaged over the seeds of a model."""
    return np.mean(scores, axis=0)


def describe(values: np.ndarray, quantiles: list[float]) -> dict[str, Any]:
    """Count, mean and quantiles of a set of scores."""
    if not len(values):
        return {"n": 0, "mean": None, "quantiles": {str(q): None for q in quantiles}}
    return {"n": len(values), "mean": float(values.mean()),
            "quantiles": {str(q): float(v) for q, v in zip(quantiles, np.quantile(values, quantiles), strict=True)}}


def score_distribution(score: np.ndarray, y: np.ndarray, quantiles: list[float]) -> dict[str, dict[str, Any]]:
    """Count, mean and quantiles of a score among the real references and among the negatives."""
    return {"references": describe(score[y == 0], quantiles), "negatives": describe(score[y == 1], quantiles)}


def analyse_group(data: EvalSet, scores: dict[str, list[np.ndarray]], pairs: list[tuple[str, str]], sampler: Sampler,
                  min_count: int, quantiles: list[float], level: float) -> dict[str, Any]:
    """Everything reported for one subgroup: sizes, measured categories, chance level, metrics of every model with
    their intervals, paired gaps, and the distribution of the scores where the threshold forbids a metric.

    ``scores[model]`` holds one array per seed, aligned with ``data``; ``pairs`` are the (a, b) gaps a - b.
    """
    size = counts(data)
    kept = eligible(size, min_count)
    complete = kept == CATEGORY_KEYS
    chance = {f"auc_pr/{name}": size["categories"][name]["prevalence"] for name in kept}
    if complete:
        chance["auc_pr/mean"] = float(np.mean(list(chance.values())))
    block: dict[str, Any] = {"counts": size, "eligible": list(kept), "complete": complete, "chance": chance,
                             "models": {}, "gaps": {}, "distributions": {}}
    if kept:
        samples = {}
        for model, by_seed in scores.items():
            metrics = evaluate_subgroup(by_seed, data, kept)
            samples[model] = sampler(model, by_seed, data, kept)
            for key, value in metrics.items():
                if not np.isfinite(samples[model][key]).all():
                    raise ValueError(f"{model}, {key} : un tirage du bootstrap n'a pas les deux classes")
                value["low"], value["high"] = interval(samples[model][key], level)
            block["models"][model] = metrics
        for a, b in pairs:
            block["gaps"][f"{a}_minus_{b}"] = {key: compare(samples[a][key], samples[b][key], level)
                                               for key in block["models"][a]}
    averaged = {model: mean_score(by_seed) for model, by_seed in scores.items()}
    for c, name in enumerate(CATEGORY_KEYS):
        if name not in kept:
            idx = data.subset(c)
            block["distributions"][name] = {model: score_distribution(score[idx], data.y[idx], quantiles)
                                            for model, score in averaged.items()}
    if not kept:
        block["distributions"][ALL] = {model: score_distribution(score, data.y, quantiles) for model, score in averaged.items()}
    return block


# ====================================================================== scores of the real references of a group
def _gap_terms(weights: np.ndarray, score: np.ndarray, group: np.ndarray, other: np.ndarray,
               category: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every row of weights: mean score of the group, mean score of the others, and mean score of the others
    with the categories weighted as in the group (a category absent from the group weighs nothing)."""
    weighted = weights * score
    group_weight = weights[:, group].sum(axis=1)
    group_mean = weighted[:, group].sum(axis=1) / group_weight
    other_mean = weighted[:, other].sum(axis=1) / weights[:, other].sum(axis=1)
    standardized = np.zeros(len(weights))
    for c in np.unique(category[group]):
        in_group, in_other = group & (category == c), other & (category == c)
        share = weights[:, in_group].sum(axis=1) / group_weight
        mean = weighted[:, in_other].sum(axis=1) / weights[:, in_other].sum(axis=1)
        standardized += np.where(share > 0, share * mean, 0.0)
    return group_mean, other_mean, standardized


def score_gap(score: np.ndarray, data: EvalSet, group: np.ndarray, draws: np.ndarray, level: float) -> dict[str, Any]:
    """Mean score of the **real references** of ``group`` minus that of the other real references of ``data``.

    ``raw`` compares the two means as they are; ``standardized`` first gives the other references the mix of
    thematic categories of the group, since scores differ between categories. Intervals: the same bootstrap
    draws of citing articles as everywhere else. Negatives are ignored.
    """
    real = data.y == 0
    s, category, article = score[real], data.category[real], data.article[real]
    inside, outside = group[real], ~group[real]
    point = _gap_terms(np.ones((1, len(s))), s, inside, outside, category)
    pieces = [_gap_terms(draws[start:start + CHUNK][:, article].astype(np.float64), s, inside, outside, category)
              for start in range(0, len(draws), CHUNK)]
    group_mean, other_mean, standardized = (np.concatenate(part) for part in zip(*pieces, strict=True))
    if not (np.isfinite(group_mean).all() and np.isfinite(other_mean).all() and np.isfinite(standardized).all()):
        raise ValueError("un tirage du bootstrap ne contient aucune vraie référence du groupe ou des autres")

    def gap(reference: np.ndarray, value: float) -> dict[str, Any]:
        low, high = interval(group_mean - reference, level)
        return {"difference": float(point[0][0] - value), "low": low, "high": high, "excludes_zero": bool(low > 0 or high < 0)}

    return {"n_group": int(inside.sum()), "n_other": int(outside.sum()), "mean_group": float(point[0][0]),
            "mean_other": float(point[1][0]), "mean_other_standardized": float(point[2][0]),
            "raw": gap(other_mean, float(point[1][0])), "standardized": gap(standardized, float(point[2][0]))}


def flagged_share(scores: list[np.ndarray], thresholds: list[dict[str, float]], data: EvalSet, mask: np.ndarray) -> float | None:
    """Share of the edges of ``mask`` whose score reaches the F1 threshold of their category (chosen on the
    validation split), averaged over the seeds; edges of unknown category are left out."""
    selected = mask & (data.category >= 0)
    if not selected.any():
        return None
    category = data.category[selected]
    shares = [float((score[selected] >= np.array([threshold[name] for name in CATEGORY_KEYS])[category]).mean())
              for score, threshold in zip(scores, thresholds, strict=True)]
    return float(np.mean(shares))
