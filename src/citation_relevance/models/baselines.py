"""Reference models without a graph: cosine threshold, logistic regression, gradient boosting.

Logistic regression and gradient boosting are trained with the ten features of phase 4, then with
the eleven (``cited_in_degree`` added). They are trained on the train edges of the main set; their
small grids are selected on the validation edges of the main set with the main metric; the test
split is only scored once, with the selected configuration. Every edge of val and test gets a score.
"""

from __future__ import annotations

import itertools
import logging
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from citation_relevance.models.common import ModelData, load_model_data, save_model_scores
from citation_relevance.utils.config import ROOT, load_config
from citation_relevance.utils.seed import set_seed

logger = logging.getLogger("baselines")


def fit_logistic(data: ModelData, columns: list[int], params: dict, seed: int = 0) -> Any:
    train = data.fit_rows
    return LogisticRegression(C=params["C"], max_iter=2000, random_state=seed).fit(data.x[train][:, columns], data.y[train])


def fit_boosting(data: ModelData, columns: list[int], params: dict, seed: int = 0) -> Any:
    train = data.fit_rows
    model = HistGradientBoostingClassifier(learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
                                           max_iter=params["max_iter"], early_stopping=False, random_state=seed)
    return model.fit(data.x[train][:, columns], data.y[train])


def predict(model: Any, data: ModelData, columns: list[int], split: str) -> np.ndarray:
    return model.predict_proba(data.x[data.rows[split]][:, columns])[:, 1]


def grid(space: dict[str, list]) -> list[dict]:
    return [dict(zip(space, values, strict=True)) for values in itertools.product(*space.values())]


def select(fit: Any, space: dict[str, list], data: ModelData, columns: list[int]) -> tuple[dict, list[dict]]:
    """Best configuration of a grid on the validation edges of the main set (main metric); ``data`` must not
    hold the test."""
    assert "test" not in data.sets, "the selection must not see the test split"
    trials = []
    for params in grid(space):
        start = time.time()
        value = data.selection_metric(predict(fit(data, columns, params), data, columns, "val"))
        trials.append({"params": params, "val_main_metric": value, "seconds": round(time.time() - start, 1)})
        logger.info("%s %s : %.4f", fit.__name__, params, value)
    best = max(trials, key=lambda t: t["val_main_metric"])
    return best["params"], trials


def run(cfg_all: dict) -> None:
    cfg = cfg_all["baselines"]
    set_seed(cfg_all["seeds"][0])
    search_data = load_model_data(cfg_all, eval_splits=("val",))      # what the grids see
    data = load_model_data(cfg_all)                                   # val and test, for the final scores
    names = data.feature_names

    cosine = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                           columns=["cosine_similarity"]).column("cosine_similarity").to_numpy()
    scores = {0: {split: np.clip(1 - cosine[data.rows[split]], 0, 1) for split in ("val", "test")}}
    save_model_scores(cfg_all, "cosine_threshold", scores, data,
                      {"inputs": ["cosine_similarity"], "score": "1 - cosine", "hyperparameters": {}, "configurations_tried": 0})

    for n in cfg["feature_counts"]:
        columns = list(range(n))
        for label, fit, space, seeds in (("logistic_regression", fit_logistic, cfg["logistic_regression"], [cfg_all["seeds"][0]]),
                                         ("gradient_boosting", fit_boosting, cfg["gradient_boosting"], cfg_all["seeds"])):
            start = time.time()
            params, trials = select(fit, space, search_data, columns)
            scores = {}
            for seed in seeds:
                model = fit(data, columns, params, seed)
                scores[seed] = {split: predict(model, data, columns, split) for split in ("val", "test")}
            save_model_scores(cfg_all, f"{label}_{n}", scores, data,
                              {"inputs": names[:n], "hyperparameters": params, "selection": trials,
                               "configurations_tried": len(trials), "seconds": round(time.time() - start, 1)})
            logger.info("%s_%d : %s, %d graine(s), %.0f s", label, n, params, len(seeds), time.time() - start)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
