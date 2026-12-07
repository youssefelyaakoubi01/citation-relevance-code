"""Common format of the scores of a model, and the edges they refer to.

``<scores dir>/<model>.parquet`` has one row per (edge, seed): ``edge_row`` (row of the edge in
``edges_labeled``), ``split`` (``val`` or ``test``), ``seed``, ``score`` (probability that the
reference is irrelevant). ``<model>.json`` holds what produced them: hyper-parameters, thresholds
chosen on validation, duration, search budget. Every model of phases 6 to 10 uses this format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from citation_relevance.data.labels import CATEGORIES
from citation_relevance.eval.metrics import EvalSet

EVAL_SPLITS = ("val", "test")


def load_eval_sets(labels_dir: Path, splits: tuple[str, ...] = EVAL_SPLITS) -> dict[str, EvalSet]:
    """The edges of the given splits, with what the metrics need. Only the requested splits are built."""
    labeled = pq.read_table(labels_dir / "edges_labeled.parquet",
                            columns=["citing_id", "label", "split", "thematic_category"]).to_pandas()
    category = labeled.thematic_category.map({name: i for i, name in enumerate(CATEGORIES)}).fillna(-1).to_numpy(dtype=np.int64)
    out = {}
    for split in splits:
        rows = np.flatnonzero((labeled.split == split).to_numpy())
        article, uniques = pd.factorize(labeled.citing_id.iloc[rows])
        out[split] = EvalSet(rows=rows, y=1 - labeled.label.to_numpy()[rows], category=category[rows],
                             article=article.astype(np.int64), n_articles=len(uniques))
    return out


def save_scores(directory: Path, model: str, scores: dict[int, dict[str, np.ndarray]], sets: dict[str, EvalSet],
                meta: dict[str, Any]) -> Path:
    """``scores[seed][split]`` is aligned with ``sets[split].rows``; every seed must cover val and test."""
    frames = []
    for seed, by_split in sorted(scores.items()):
        if set(by_split) != set(EVAL_SPLITS):
            raise ValueError(f"{model}, graine {seed} : les scores doivent couvrir {EVAL_SPLITS}, reçu {sorted(by_split)}")
        for split in EVAL_SPLITS:
            values = np.asarray(by_split[split], dtype=np.float32)
            if len(values) != len(sets[split].rows) or not np.isfinite(values).all():
                raise ValueError(f"{model}, graine {seed}, {split} : scores incomplets ou non finis")
            frames.append(pd.DataFrame({"edge_row": sets[split].rows.astype(np.int32), "split": split,
                                        "seed": np.int8(seed), "score": values}))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{model}.parquet"
    pq.write_table(pa.Table.from_pandas(pd.concat(frames, ignore_index=True), preserve_index=False), path, compression="zstd")
    (directory / f"{model}.json").write_text(json.dumps({"model": model, **meta}, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_scores(directory: Path, model: str, sets: dict[str, EvalSet]) -> tuple[dict[int, dict[str, np.ndarray]], dict]:
    """Scores as ``{seed: {split: array aligned with sets[split].rows}}`` and the metadata; checks completeness."""
    frame = pq.read_table(directory / f"{model}.parquet").to_pandas()
    out: dict[int, dict[str, np.ndarray]] = {}
    for (seed, split), part in frame.groupby(["seed", "split"]):
        part = part.set_index("edge_row").score.reindex(sets[split].rows)
        if part.isna().any() or len(part) != len(sets[split].rows):
            raise ValueError(f"{model}, graine {seed}, {split} : il manque des arêtes")
        out.setdefault(int(seed), {})[split] = part.to_numpy(dtype=np.float64)
    for seed, by_split in out.items():
        if set(by_split) != set(EVAL_SPLITS):
            raise ValueError(f"{model}, graine {seed} : split manquant")
    meta = json.loads((directory / f"{model}.json").read_text(encoding="utf-8"))
    return out, meta


def available_models(directory: Path) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.parquet"))
