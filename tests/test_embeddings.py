"""Tests of the embedding cache with a fake encoder, and sanity checks on the real cache."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from citation_relevance.features.embeddings import (
    EmbeddingCache,
    OutOfMemory,
    encode_all,
    load_embeddings,
    paper_text,
)
from citation_relevance.utils.config import ROOT, load_config

META = {"model": "fake", "adapter": "none", "max_length": 8, "pooling": "cls", "text": "t"}
DIM = 4


def vector(text):
    digest = hashlib.sha256(text.encode()).digest()
    return np.frombuffer(digest[:DIM * 4], dtype=np.uint32).astype(np.float32) / 2**32


class FakeEncoder:
    """Deterministic vectors; can fail after a number of calls or refuse batches that are too large."""

    def __init__(self, fail_after=None, max_batch=None):
        self.calls, self.fail_after, self.max_batch = [], fail_after, max_batch

    def __call__(self, texts):
        if self.max_batch is not None and len(texts) > self.max_batch:
            raise OutOfMemory("batch too large")
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise KeyboardInterrupt
        self.calls.append(list(texts))
        return np.stack([vector(t) for t in texts])


TEXTS = [f"text {'x' * (i % 7)} {i}" for i in range(23)]
IDS = [f"W{i:03d}" for i in range(23)]


def test_text_is_title_sep_abstract_or_the_title_alone():
    assert paper_text(" A title ", " An abstract. ", "[SEP]") == "A title[SEP]An abstract."
    assert paper_text("A title", None, "[SEP]") == "A title"
    assert paper_text("A title", float("nan"), "[SEP]") == "A title"   # missing value read as NaN
    assert paper_text("A title", "  ", "[SEP]") == "A title"
    assert paper_text(None, "An abstract.", "[SEP]") == "[SEP]An abstract."


def test_rows_follow_the_identifiers_whatever_the_processing_order(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb", IDS, DIM, META)
    encoder = FakeEncoder()
    stats = encode_all(cache, TEXTS, encoder, batch_size=4)
    assert stats["computed"] == 23 and stats["skipped"] == 0 and cache.done.all()
    lengths = [len(t) for batch in encoder.calls for t in batch]
    assert lengths == sorted(lengths, reverse=True)                      # longest texts first
    ids, vectors = load_embeddings(tmp_path / "emb")
    assert ids.tolist() == IDS
    assert np.allclose(vectors, np.stack([vector(t) for t in TEXTS]))   # row i is the vector of text i


def test_an_interrupted_run_resumes_without_recomputing_or_leaving_a_gap(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb", IDS, DIM, META)
    first = FakeEncoder(fail_after=3)
    with pytest.raises(KeyboardInterrupt):
        encode_all(cache, TEXTS, first, batch_size=4, save_every=1)
    done_before = {t for batch in first.calls for t in batch}
    assert len(done_before) == 12
    with pytest.raises(SystemExit):
        load_embeddings(tmp_path / "emb")                                # incomplete cache is refused

    cache = EmbeddingCache(tmp_path / "emb", IDS, DIM, META)             # a new process
    assert int(cache.done.sum()) == 12
    second = FakeEncoder()
    stats = encode_all(cache, TEXTS, second, batch_size=4)
    done_after = [t for batch in second.calls for t in batch]
    assert stats == {**stats, "computed": 11, "skipped": 12}
    assert not (set(done_after) & done_before) and len(done_after) == 11
    _, vectors = load_embeddings(tmp_path / "emb")
    assert np.allclose(vectors, np.stack([vector(t) for t in TEXTS]))

    third = FakeEncoder()
    assert encode_all(EmbeddingCache(tmp_path / "emb", IDS, DIM, META), TEXTS, third, 4)["computed"] == 0
    assert third.calls == []


def test_batch_is_halved_when_memory_runs_out(tmp_path):
    cache = EmbeddingCache(tmp_path / "emb", IDS, DIM, META)
    encoder = FakeEncoder(max_batch=2)
    stats = encode_all(cache, TEXTS, encoder, batch_size=8)
    assert stats["memory_errors"] == 2 and stats["batch_size"] == 2      # 8 -> 4 -> 2
    assert max(len(batch) for batch in encoder.calls) == 2 and cache.done.all()
    with pytest.raises(OutOfMemory):
        encode_all(EmbeddingCache(tmp_path / "other", IDS, DIM, META), TEXTS, FakeEncoder(max_batch=0), 4)


def test_cache_of_another_model_or_other_papers_is_refused(tmp_path):
    EmbeddingCache(tmp_path / "emb", IDS, DIM, META)
    with pytest.raises(SystemExit):
        EmbeddingCache(tmp_path / "emb", IDS, DIM, {**META, "model": "another"})
    with pytest.raises(SystemExit):
        EmbeddingCache(tmp_path / "emb", [*IDS[:-1], "W999"], DIM, META)
    assert json.loads((tmp_path / "emb" / "meta.json").read_text())["n"] == 23


# ------------------------------------------------------------------ the real cache
CFG = load_config()["features"]
CACHE = ROOT / CFG["embeddings_dir"]
complete = (CACHE / "done.npy").exists() and bool(np.load(CACHE / "done.npy").all())
real = pytest.mark.skipif(not complete, reason="embeddings not computed on this machine")


@real
def test_real_cache_is_complete_and_follows_the_papers():
    ids, vectors = load_embeddings(CACHE)
    papers = pq.read_table(ROOT / CFG["tables_dir"] / "papers.parquet", columns=["paper_id"]).column("paper_id")
    assert ids.tolist() == sorted(papers.to_pylist()) and vectors.shape == (len(ids), 768)
    meta = json.loads((CACHE / "meta.json").read_text())
    assert meta["model"] == CFG["embedding_model"] and meta["adapter"] == CFG["embedding_adapter"]
    sample = np.asarray(vectors[np.random.default_rng(0).choice(len(ids), 20000, replace=False)])
    assert np.isfinite(sample).all() and (np.linalg.norm(sample, axis=1) > 0).all()


@real
def test_real_references_are_closer_than_random_pairs():
    ids, vectors = load_embeddings(CACHE)
    position = {pid: i for i, pid in enumerate(ids.tolist())}
    labels = ROOT / CFG["labels_dir"] / "edges_labeled.parquet"
    edges = pq.read_table(labels, columns=["citing_id", "cited_id", "label"]).to_pandas()
    edges = edges[edges.label == 1].sample(3000, random_state=0)
    a = np.asarray(vectors[[position[i] for i in edges.citing_id]], dtype=np.float64)
    c = np.asarray(vectors[[position[i] for i in edges.cited_id]], dtype=np.float64)
    cosine = lambda x, y: (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    shuffled = c[np.random.default_rng(0).permutation(len(c))]
    assert cosine(a, c).mean() > cosine(a, shuffled).mean() + 0.02
