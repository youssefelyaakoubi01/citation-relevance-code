"""Attention weight as a detector, seed by seed -> ``<scores_dir>/paper/attention_detectors.json``.

    uv run python -m citation_relevance.paper.attention        (make paper-attention, detached)

For every model of ``paper.attention.models`` and every seed that saved its attention: the AUC-ROC and the AUC-PR,
by category, of the relative attention of the citing paper on each reference read as a detector (a high weight
means a substituted reference), next to those of the score of the same seed; and the Spearman correlation of the
relative attention between every pair of seeds. Test split of the main set. Nothing is trained or resampled.

The relative attention is the one of the reports of phases 7 and 8: share of the reference among the messages the
citing paper receives from its references, times the number of references (1 = uniform attention). The reports
only keep means over the seeds; the article needs every seed, because the detector varies a lot between seeds.
"""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.eval.metrics import CATEGORY_KEYS, evaluate
from citation_relevance.eval.scores import load_eval_sets, load_scores
from citation_relevance.features.edge_features import MAIN_SET
from citation_relevance.models.gat import attention_file, load_attention
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("paper.attention")

SPLIT = "test"
KEPT = ("auc_roc", "auc_pr")
ROC_KEYS = tuple(f"auc_roc/{name}" for name in CATEGORY_KEYS)


def comparison_seeds(cfg: dict[str, Any]) -> list[int]:
    """The seeds every model has: those of the depth ablations."""
    return list(cfg["seeds"][:cfg["gat"]["depth_seeds"]])


def ranking_metrics(score: np.ndarray, data: Any) -> dict[str, float]:
    return {key: value for key, value in evaluate(score, data).items() if key.split("/")[0] in KEPT}


def rank_correlations(values: dict[int, np.ndarray]) -> dict[str, float]:
    """Spearman correlation of the relative attention between every pair of seeds, as ``{"0-1": ...}``:
    the Pearson correlation of the ranks, ties given their mean rank."""
    ranks = {seed: pd.Series(array).rank().to_numpy() for seed, array in values.items()}
    return {f"{a}-{b}": float(np.corrcoef(ranks[a], ranks[b])[0, 1]) for a, b in combinations(sorted(ranks), 2)}


def spread(per_seed: dict[str, dict[str, float]], key: str, seeds: list[int] | None = None) -> dict[str, Any]:
    """Mean, smallest and largest value of a metric over the seeds of a model (over ``seeds`` when given)."""
    kept = sorted(int(seed) for seed in per_seed if seeds is None or int(seed) in seeds)
    if seeds is not None and kept != sorted(seeds):
        raise ValueError(f"seeds {seeds} asked, {kept} saved")
    values = [per_seed[str(seed)][key] for seed in kept]
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values)), "seeds": kept}


def pairs_spread(pairs: dict[str, float], seeds: list[int] | None = None) -> dict[str, float]:
    """Smallest, largest and mean correlation between two seeds (both among ``seeds`` when given)."""
    kept = [value for name, value in pairs.items()
            if seeds is None or all(int(seed) in seeds for seed in name.split("-"))]
    return {"min": float(min(kept)), "max": float(max(kept)), "mean": float(np.mean(kept))}


def detectors(cfg: dict[str, Any]) -> dict[str, Any]:
    directory = ROOT / cfg["evaluation"]["scores_dir"]
    sets = load_eval_sets(ROOT / cfg["features"]["labels_dir"])   # both splits: a score file holds them all
    main = pq.read_table(ROOT / cfg["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    mask = main[sets[SPLIT].rows]
    data = sets[SPLIT].restrict(mask)
    models = {}
    for model in cfg["paper"]["attention"]["models"]:
        attention = load_attention(attention_file(cfg, model), sets[SPLIT].rows, SPLIT)
        scores, _ = load_scores(directory, model, sets)
        seeds = sorted(attention)
        if seeds != sorted(scores):
            raise ValueError(f"{model}: attention saved for the seeds {seeds}, scores for {sorted(scores)}")
        relative = {seed: (attention[seed]["share"] * attention[seed]["n_references"])[mask] for seed in seeds}
        models[model] = {
            "seeds": seeds,
            "attention": {str(seed): ranking_metrics(relative[seed], data) for seed in seeds},
            "score": {str(seed): ranking_metrics(scores[seed][SPLIT][mask], data) for seed in seeds},
            "rank_correlation": rank_correlations(relative),
        }
        logger.info("%s, %d seeds: attention %s ; score %s ; correlation between seeds from %.3f to %.3f", model, len(seeds),
                    " / ".join(f"{spread(models[model]['attention'], key)['mean']:.3f}" for key in ROC_KEYS),
                    " / ".join(f"{spread(models[model]['score'], key)['mean']:.3f}" for key in ROC_KEYS),
                    *[pairs_spread(models[model]["rank_correlation"])[bound] for bound in ("min", "max")])
    return {"generated": now(), "split": SPLIT, "edges": int(mask.sum()), "set": "main set",
            "detector": "relative attention of the citing paper on the reference (share among its references x number "
                        "of references), last layer, mean of the heads; a high value is read as a substituted reference",
            "comparison_seeds": comparison_seeds(cfg), "models": models}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    path = ROOT / cfg["evaluation"]["scores_dir"] / cfg["paper"]["attention"]["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, detectors(cfg))
    logger.info("written: %s", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
