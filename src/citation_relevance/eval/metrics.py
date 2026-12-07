"""Evaluation shared by every model.

Conventions
-----------
* The class to detect is the **irrelevant reference** (label 0): ``y = 1 - label`` and a score is a
  probability (or any increasing score) of irrelevance.
* Every metric is computed **inside a thematic category**: the negatives of a type against the
  positives of the same category only. ``mean`` is the average of the three categories.
* The **main metric** is the mean of the three AUC-PR (``MAIN``).

Metrics: AUC-ROC, AUC-PR, F1 at a threshold chosen on the validation split (one per category), and
the precision among the k most suspect references of each article (k = its number of negatives).

Confidence intervals come from a **paired bootstrap on the citing articles**: articles are drawn
with replacement (all the references of an article stay together) and the same draws are used for
every model, so two models can be compared on identical resamples. ``bootstrap(..., workers=n)`` spreads
the draws over several processes; the pieces are added in the order of the single-process version, so
the result is the same to the last bit.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import precision_recall_curve

from citation_relevance.data.labels import NEG_TYPES

CATEGORY_KEYS = NEG_TYPES                      # a category is named after the type of negative it holds
METRICS = ("auc_pr", "auc_roc", "f1", "precision_at_k")
MAIN = "auc_pr/mean"
CHUNK = 100                                    # bootstrap draws handled at once


@dataclass
class EvalSet:
    """The edges to score of one split, in the order of ``rows``."""

    rows: np.ndarray       # row of each edge in ``edges_labeled``
    y: np.ndarray          # 1 for an irrelevant reference (label 0), 0 for a real one
    category: np.ndarray   # index of the thematic category, -1 when unknown
    article: np.ndarray    # index of the citing article, 0 .. n_articles - 1
    n_articles: int

    def subset(self, category: int) -> np.ndarray:
        return np.flatnonzero(self.category == category)

    def restrict(self, mask: np.ndarray) -> EvalSet:
        """The edges selected by ``mask``; articles keep their numbers, so bootstrap draws stay paired."""
        return EvalSet(rows=self.rows[mask], y=self.y[mask], category=self.category[mask], article=self.article[mask],
                       n_articles=self.n_articles)


# ====================================================================== ranking metrics, weighted
def _curves(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative true and false positives at every distinct score, highest scores first.

    ``weights`` is None, a vector, or a (draws, n) matrix; the outputs have a leading ``draws`` axis.
    """
    order = np.argsort(-score, kind="stable")
    y_sorted, s_sorted = y[order].astype(np.float64), score[order]
    ends = np.r_[np.flatnonzero(s_sorted[1:] != s_sorted[:-1]), len(s_sorted) - 1]   # last edge of each tie
    w = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights)[:, order].astype(np.float64)
    tp = np.cumsum(w * y_sorted, axis=1)[:, ends]
    fp = np.cumsum(w * (1 - y_sorted), axis=1)[:, ends]
    return tp, fp, ends


def _areas(tp: np.ndarray, fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(AUC-PR, AUC-ROC) from the cumulative counts at every distinct score."""
    precision = tp / np.maximum(tp + fp, 1e-300)
    tpr, fpr = tp / tp[:, -1:], fp / fp[:, -1:]
    previous = np.concatenate([np.zeros((len(tpr), 1)), tpr[:, :-1]], axis=1)
    return ((tpr - previous) * precision).sum(axis=1), (np.diff(fpr, axis=1, prepend=0) * (tpr + previous) / 2).sum(axis=1)


def average_precision(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Area under the precision-recall curve (step-wise, ties handled together); one value per row of weights."""
    tp, fp, _ = _curves(y, score, weights)
    return _areas(tp, fp)[0]


def roc_auc(y: np.ndarray, score: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    tp, fp, _ = _curves(y, score, weights)
    return _areas(tp, fp)[1]


def f1_at(y: np.ndarray, score: np.ndarray, threshold: float, weights: np.ndarray | None = None) -> np.ndarray:
    w = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights).astype(np.float64)
    predicted = score >= threshold
    tp = (w * (predicted & (y == 1))).sum(axis=1)
    fp = (w * (predicted & (y == 0))).sum(axis=1)
    fn = (w * (~predicted & (y == 1))).sum(axis=1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-300)


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold that maximizes the F1 of the irrelevant class; to be called on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-300)
    return float(thresholds[int(np.argmax(f1))])


def precision_at_k_per_article(y: np.ndarray, score: np.ndarray, article: np.ndarray, n_articles: int,
                               seed: int = 0) -> np.ndarray:
    """For each article, the share of irrelevant references among its k most suspect ones (k = its number of
    irrelevant references); NaN for an article without any. Tied scores are ordered by a seeded draw."""
    tie = np.random.default_rng(seed).random(len(y))
    order = np.lexsort((tie, -score, article))
    a, hit = article[order], y[order]
    start = np.flatnonzero(np.diff(a, prepend=-1))
    rank = np.arange(len(a)) - np.repeat(start, np.diff(np.append(start, len(a))))
    k = np.bincount(article, weights=y, minlength=n_articles)
    found = np.bincount(a, weights=hit * (rank < k[a]), minlength=n_articles)
    return np.divide(found, k, out=np.full(n_articles, np.nan), where=k > 0)


# ====================================================================== per-category evaluation
def choose_thresholds(score: np.ndarray, val: EvalSet) -> dict[str, float]:
    """One F1 threshold per category, from the validation split."""
    return {name: best_f1_threshold(val.y[idx], score[idx])
            for c, name in enumerate(CATEGORY_KEYS) for idx in [val.subset(c)]}


def evaluate(score: np.ndarray, data: EvalSet, thresholds: dict[str, float] | None = None, seed: int = 0) -> dict[str, float]:
    """Every metric in every category and their mean, as ``{"auc_pr/facile": ..., "auc_pr/mean": ...}``.

    Without thresholds, F1 is left out (used during training, where only ranking metrics are needed).
    """
    out: dict[str, float] = {}
    for c, name in enumerate(CATEGORY_KEYS):
        idx = data.subset(c)
        y, s = data.y[idx], score[idx]
        out[f"auc_pr/{name}"] = float(average_precision(y, s)[0])
        out[f"auc_roc/{name}"] = float(roc_auc(y, s)[0])
        if thresholds is not None:
            out[f"f1/{name}"] = float(f1_at(y, s, thresholds[name])[0])
        per_article = precision_at_k_per_article(y, s, data.article[idx], data.n_articles, seed)
        out[f"precision_at_k/{name}"] = float(np.nanmean(per_article))
    for metric in METRICS:
        values = [out[f"{metric}/{name}"] for name in CATEGORY_KEYS if f"{metric}/{name}" in out]
        if values:
            out[f"{metric}/mean"] = float(np.mean(values))
    return out


def main_metric(score: np.ndarray, data: EvalSet) -> float:
    """Mean of the three AUC-PR: the metric used for early stopping and for every selection."""
    return float(np.mean([average_precision(data.y[idx], score[idx])[0]
                          for c in range(len(CATEGORY_KEYS)) for idx in [data.subset(c)]]))


# ====================================================================== paired bootstrap on citing articles
def article_draws(n_articles: int, n_draws: int, seed: int) -> np.ndarray:
    """How many times each article is drawn, for every bootstrap draw: shape (n_draws, n_articles).

    The same call gives the same draws: every model evaluated on a split sees identical resamples.
    """
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_articles, np.full(n_articles, 1 / n_articles), size=n_draws).astype(np.int16)


def _bootstrap_piece(y: np.ndarray, s: np.ndarray, article: np.ndarray, threshold: float, per_article: np.ndarray,
                     draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(AUC-PR, AUC-ROC, F1, precision at k) of one category and one seed, for a few draws."""
    weights = draws[:, article]                             # an edge weighs as many times as its article was drawn
    auc_pr, auc_roc = _areas(*_curves(y, s, weights)[:2])   # one pass for both areas
    has_negative = ~np.isnan(per_article)
    counts = draws[:, has_negative].astype(np.float64)
    return auc_pr, auc_roc, f1_at(y, s, threshold, weights), (counts * per_article[has_negative]).sum(axis=1) / counts.sum(axis=1)


def bootstrap(scores: list[np.ndarray], data: EvalSet, thresholds: list[dict[str, float]], draws: np.ndarray,
              seed: int = 0, workers: int = 1, categories: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Bootstrap distribution of every metric: for each draw, the metric averaged over the seeds of the model.

    ``scores`` and ``thresholds`` hold one entry per seed. Returns ``{metric key: array of n_draws values}``.
    With ``workers`` above 1 the pieces (category, seed, chunk of draws) are computed in several processes
    and added in the same order as with one process: the result is identical.

    ``categories`` keeps only some categories (a subgroup may be too small in the others); the mean over the
    categories is then left out unless all of them are kept, since it would no longer be the same quantity.
    """
    kept = CATEGORY_KEYS if categories is None else tuple(name for name in CATEGORY_KEYS if name in categories)
    out = {f"{m}/{name}": np.zeros(len(draws)) for m in METRICS for name in kept}
    pieces = []                                              # (category name, slice of draws, arguments)
    for c, name in enumerate(CATEGORY_KEYS):
        if name not in kept:
            continue
        idx = data.subset(c)
        y, article = data.y[idx], data.article[idx]
        for score, threshold in zip(scores, thresholds, strict=True):
            s = score[idx]
            per_article = precision_at_k_per_article(y, s, article, data.n_articles, seed)
            for start in range(0, len(draws), CHUNK):
                part = slice(start, start + CHUNK)
                pieces.append((name, part, (y, s, article, threshold[name], per_article, draws[part])))
    if workers > 1:
        # fork: the workers only run numpy code and need nothing re-imported
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
            results = list(pool.map(_bootstrap_piece, *zip(*[args for _, _, args in pieces], strict=True), chunksize=4))
    else:
        results = [_bootstrap_piece(*args) for _, _, args in pieces]
    for (name, part, _), values in zip(pieces, results, strict=True):       # same order of additions in both cases
        for metric, value in zip(METRICS, values, strict=True):
            out[f"{metric}/{name}"][part] += value
    for values in out.values():
        values /= len(scores)
    if kept == CATEGORY_KEYS:
        for metric in METRICS:
            out[f"{metric}/mean"] = np.mean([out[f"{metric}/{name}"] for name in CATEGORY_KEYS], axis=0)
    return out


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    low, high = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(low), float(high)


def compare(samples_a: np.ndarray, samples_b: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Difference a - b on the same bootstrap draws: mean, interval, and whether the interval excludes zero."""
    difference = samples_a - samples_b
    low, high = interval(difference, level)
    return {"difference": float(difference.mean()), "low": low, "high": high, "excludes_zero": bool(low > 0 or high < 0)}
