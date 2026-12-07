"""Data shared by the graph-free models: supervised edges, normalized features, evaluation sets.

**Main set.** An edge is supervised and evaluated only when its cited paper has at least one other
visible citer (``in_main_set``; same rule for both labels). A model trains on ``fit_rows`` (train
edges of the main set), is selected and gets its F1 thresholds on the validation edges of the main
set (``selection_metric``, ``main_sets``), and still scores **every** edge of val and test
(``rows``, ``sets``): the saved scores cover the edges outside the main set too.

``load_model_data(cfg, eval_splits=("val",))`` is what a hyper-parameter search must use: the test
split is not built, and the features of the test edges are replaced by NaN, so that any accidental
use of the test during a search shows up at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from citation_relevance.eval.metrics import CATEGORY_KEYS, EvalSet, choose_thresholds, main_metric
from citation_relevance.eval.scores import EVAL_SPLITS, load_eval_sets, save_scores
from citation_relevance.features.edge_features import MAIN_SET_RULE
from citation_relevance.graph.build import LEVELS, load_store
from citation_relevance.utils.config import ROOT


@dataclass
class ModelData:
    x: np.ndarray                      # normalized features of every supervised edge (float32, eleven columns)
    y: np.ndarray                      # 1 for an irrelevant reference
    index: np.ndarray                  # (2, n) positions of the citing and cited papers
    rows: dict[str, np.ndarray]        # every edge of each available split: what a model scores
    sets: dict[str, EvalSet]           # every edge of the requested evaluation splits (format of the saved scores)
    feature_names: list[str]
    main: np.ndarray | None = None     # per edge: in the main set (None: every edge is)
    main_sets: dict[str, EvalSet] = field(init=False)   # the evaluation sets restricted to the main set

    def __post_init__(self) -> None:
        if self.main is None:
            self.main = np.ones(len(self.y), dtype=bool)
        self.main_sets = {split: data.restrict(self.main[data.rows]) for split, data in self.sets.items()}

    def columns(self, names: list[str]) -> list[int]:
        return [self.feature_names.index(name) for name in names]

    @property
    def fit_rows(self) -> np.ndarray:
        """The edges a model is trained on: the train edges of the main set."""
        return self.rows["train"][self.main[self.rows["train"]]]

    def main_scores(self, score: np.ndarray, split: str) -> np.ndarray:
        """From the scores of every edge of a split to those of its main set."""
        return score[self.main[self.rows[split]]]

    def selection_metric(self, score: np.ndarray, split: str = "val") -> float:
        """Main metric of the scores of a split (given for every edge), computed on its main set only."""
        return main_metric(self.main_scores(score, split), self.main_sets[split])


def load_model_data(cfg_all: dict, eval_splits: tuple[str, ...] = EVAL_SPLITS) -> ModelData:
    store = load_store(ROOT / cfg_all["graph"]["out_dir"])
    sup = store["supervised"]
    split = sup["split"].numpy()
    x = sup["attr"].numpy().copy()
    rows = {name: np.flatnonzero(split == LEVELS[name]) for name in ("train", *eval_splits)}
    for name in EVAL_SPLITS:
        if name not in eval_splits:
            x[split == LEVELS[name]] = np.nan          # not requested: unusable on purpose
    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"], eval_splits)
    for name in eval_splits:
        assert np.array_equal(sets[name].rows, rows[name]), "edges_labeled and the graph store are not aligned"
    return ModelData(x=x, y=(1 - sup["label"].numpy()).astype(np.float32), index=sup["index"].numpy(), rows=rows,
                     sets=sets, feature_names=list(store["feature_names"]), main=sup["in_main_set"].numpy().astype(bool))


def cited_years(tables: Path, data: ModelData) -> np.ndarray:
    """Publication year of the cited paper of every supervised edge, standardized with the train edges only."""
    papers = pq.read_table(tables / "papers.parquet", columns=["paper_id", "publication_year"]).to_pandas()
    year = papers.sort_values("paper_id").publication_year.to_numpy(dtype=np.float64)[data.index[1]]
    train = year[data.rows["train"]]
    return ((year - np.nanmean(train)) / np.nanstd(train)).astype(np.float32)


def save_model_scores(cfg_all: dict, model: str, scores: dict[int, dict[str, np.ndarray]], data: ModelData, meta: dict) -> None:
    """Scores of every edge in the common format, with the F1 thresholds chosen on the validation edges of the
    main set for every seed."""
    thresholds = {str(seed): choose_thresholds(data.main_scores(by_split["val"], "val"), data.main_sets["val"])
                  for seed, by_split in scores.items()}
    supervised = {"train": len(data.fit_rows), **{split: len(part.rows) for split, part in data.main_sets.items()}}
    save_scores(ROOT / cfg_all["evaluation"]["scores_dir"], model, scores, data.sets,
                {**meta, "thresholds": thresholds, "categories": list(CATEGORY_KEYS), "seeds": sorted(scores),
                 "supervised_on": "main_set", "main_set_rule": MAIN_SET_RULE, "supervised_edges": supervised,
                 "scored_edges": {split: len(part.rows) for split, part in data.sets.items()}})
