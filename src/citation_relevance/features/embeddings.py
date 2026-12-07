"""SPECTER2 embeddings of the papers (title + abstract), cached on disk and resumable.

Text of a paper: ``title [SEP] abstract``, or the title alone when there is no abstract. The vector
is the [CLS] output of ``allenai/specter2_base`` with the ``proximity`` adapter ``allenai/specter2``.

The cache (``features.embeddings_dir``) holds ``embeddings.npy`` (one row per paper, in the order of
``paper_ids.npy``), ``done.npy`` (rows already computed) and ``meta.json``. A run only computes the
rows that are not done, so an interrupted run resumes where it stopped.

This module runs in the dedicated environment ``envs/specter2`` (the ``adapters`` library needs an
older ``transformers`` than the project environment): ``make embeddings-env`` then ``make embeddings-bg``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("embeddings")

TEXT_FORMAT = "title [SEP] abstract, title alone without abstract"


class OutOfMemory(RuntimeError):
    """The batch does not fit in memory; the caller retries with a smaller one."""


def paper_text(title: str | None, abstract: str | None, sep: str) -> str:
    """Title and abstract joined by the separator token; the title alone when there is no abstract."""
    # a missing value can come as None or as NaN, depending on the pandas version
    title = title.strip() if isinstance(title, str) else ""
    abstract = abstract.strip() if isinstance(abstract, str) else ""
    return f"{title}{sep}{abstract}" if abstract else title


class EmbeddingCache:
    """Embeddings on disk, one row per paper, with the mask of the rows already computed."""

    def __init__(self, directory: Path, paper_ids: Sequence[str], dim: int, meta: dict[str, Any]) -> None:
        self.directory = directory
        self.ids = np.asarray(paper_ids, dtype=str)
        self.meta = {**meta, "n": len(self.ids), "dim": dim}
        directory.mkdir(parents=True, exist_ok=True)
        emb, ids, meta_file = (directory / name for name in ("embeddings.npy", "paper_ids.npy", "meta.json"))
        self._done_file = directory / "done.npy"
        if meta_file.exists():
            saved = json.loads(meta_file.read_text(encoding="utf-8"))
            if saved != self.meta or not np.array_equal(np.load(ids), self.ids):
                raise SystemExit(f"{directory} contient les embeddings d'un autre modèle ou d'autres articles. "
                                 "Changer features.embeddings_dir ou supprimer ce dossier.")
            self.vectors = np.load(emb, mmap_mode="r+")
            self.done = np.load(self._done_file)
        else:
            self.vectors = np.lib.format.open_memmap(emb, mode="w+", dtype=np.float32, shape=(len(self.ids), dim))
            self.done = np.zeros(len(self.ids), dtype=bool)
            np.save(ids, self.ids)
            self.save()
            meta_file.write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    def pending(self) -> np.ndarray:
        return np.flatnonzero(~self.done)

    def write(self, rows: np.ndarray, vectors: np.ndarray) -> None:
        self.vectors[rows] = vectors
        self.done[rows] = True

    def save(self) -> None:
        """Flush the vectors first, then the mask: a row is marked done only once its vector is on disk."""
        self.vectors.flush()
        tmp = self._done_file.with_suffix(".tmp.npy")
        np.save(tmp, self.done)
        os.replace(tmp, self._done_file)


def encode_all(cache: EmbeddingCache, texts: Sequence[str], encode: Callable[[list[str]], np.ndarray],
               batch_size: int, save_every: int = 200) -> dict[str, Any]:
    """Compute the pending rows, longest texts first; the batch is halved when it does not fit in memory."""
    pending = cache.pending()
    pending = pending[np.argsort([-len(texts[i]) for i in pending], kind="stable")]
    stats = {"computed": 0, "skipped": int(cache.done.sum()), "batch_size": batch_size, "memory_errors": 0}
    start, position, batches = time.time(), 0, 0
    try:
        while position < len(pending):
            rows = pending[position:position + batch_size]
            try:
                vectors = encode([texts[i] for i in rows])
            except OutOfMemory:
                stats["memory_errors"] += 1
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                stats["batch_size"] = batch_size
                logger.warning("mémoire insuffisante : lot réduit à %d", batch_size)
                continue
            cache.write(rows, vectors)
            position += len(rows)
            stats["computed"] += len(rows)
            batches += 1
            if batches % save_every == 0:
                cache.save()
                rate = stats["computed"] / (time.time() - start)
                logger.info("%d/%d textes, %.0f textes/s, reste ~%.0f min", position, len(pending), rate,
                            (len(pending) - position) / rate / 60)
    finally:
        cache.save()
    stats["seconds"] = round(time.time() - start, 1)
    return stats


class Specter2Encoder:
    """``allenai/specter2_base`` with the proximity adapter; returns the [CLS] vectors as float32."""

    def __init__(self, model_name: str, adapter: str, max_length: int, device: str) -> None:
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        self.torch = torch
        self.device, self.max_length = device, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoAdapterModel.from_pretrained(model_name)
        model.load_adapter(adapter, source="hf", load_as="proximity", set_active=True)
        model.set_active_adapters("proximity")
        self.model = model.to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.sep = self.tokenizer.sep_token
        self.dim = int(model.config.hidden_size)

    def __call__(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        try:
            with torch.inference_mode():
                enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                                     return_tensors="pt", return_token_type_ids=False).to(self.device)
                return self.model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
        except torch.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise OutOfMemory(str(exc)) from None


def load_embeddings(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """(paper ids, vectors) of a complete cache; fails when rows are missing."""
    done = np.load(directory / "done.npy")
    if not done.all():
        raise SystemExit(f"{directory} : {int((~done).sum())} embeddings manquants ; relancer `make embeddings-bg`.")
    return np.load(directory / "paper_ids.npy"), np.load(directory / "embeddings.npy", mmap_mode="r")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="run on CPU (about 16 hours) instead of stopping without GPU")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import torch

    cfg = load_config()["features"]
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("Aucun GPU disponible. Relancer avec --cpu pour accepter un calcul d'environ 16 heures.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = Specter2Encoder(cfg["embedding_model"], cfg["embedding_adapter"], cfg["max_length"], device)
    papers = pq.read_table(ROOT / cfg["tables_dir"] / "papers.parquet",
                           columns=["paper_id", "title", "abstract"]).to_pandas().sort_values("paper_id")
    texts = [paper_text(t, a, encoder.sep) for t, a in zip(papers.title, papers.abstract, strict=True)]
    meta = {"model": cfg["embedding_model"], "adapter": cfg["embedding_adapter"], "max_length": cfg["max_length"],
            "pooling": "cls", "text": TEXT_FORMAT}
    cache = EmbeddingCache(ROOT / cfg["embeddings_dir"], papers.paper_id.to_numpy(), encoder.dim, meta)
    logger.info("%d articles, %d déjà faits, périphérique %s", len(texts), int(cache.done.sum()), device)
    stats = encode_all(cache, texts, encoder, cfg["batch_size"])
    print(f"embeddings : {stats['computed']} calculés, {stats['skipped']} déjà en cache, {stats['seconds']} s, "
          f"{stats['memory_errors']} erreur(s) mémoire, lot final {stats['batch_size']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
