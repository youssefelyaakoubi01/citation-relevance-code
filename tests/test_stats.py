"""Tests of the statistics on a small graph whose answers are known by hand."""

import pandas as pd

from citation_relevance.data.stats import (
    node_edge_counts,
    pct,
    quantiles,
    reference_counts,
    retracted_summary,
    self_citation_edges,
)

# W1, W2 are corpus articles; W10..W13 are cited works. W12 is retracted, W13 has no author.
PAPERS = pd.DataFrame({
    "paper_id": ["W1", "W2", "W10", "W11", "W12", "W13"],
    "publication_year": [2020, 2021, 2015, 2018, 2019, 2010],
    "n_references_raw": [5, 3, 0, 0, 0, 0],
    "cited_by_count": [7, 0, 100, 3, 9, 1],
    "is_retracted": [False, False, False, False, True, False],
    "in_corpus": [True, True, False, False, False, False],
})
CITES = pd.DataFrame({
    "citing_id": ["W1", "W1", "W1", "W1", "W2", "W2", "W10"],
    "cited_id": ["W10", "W11", "W12", "W13", "W1", "W12", "W11"],
    "citing_in_corpus": [True, True, True, True, True, True, False],
})
WRITTEN_BY = pd.DataFrame({
    "paper_id": ["W1", "W1", "W2", "W10", "W10", "W11", "W12"],
    "author_id": ["A1", "A2", "A2", "A2", "A9", "A8", "A1"],
})


def test_node_and_edge_counts_by_type():
    tables = {"papers": PAPERS, "cites": CITES, "written_by": WRITTEN_BY,
              "authors": pd.DataFrame({"author_id": ["A1", "A2", "A8", "A9"]}),
              "institutions": pd.DataFrame({"institution_id": ["I1"]}), "sources": pd.DataFrame({"source_id": []}),
              "topics": pd.DataFrame({"topic_id": ["T1", "T2"]}), "affiliated_with": pd.DataFrame({"paper_id": ["W1"]}),
              "has_topic": pd.DataFrame({"paper_id": ["W1", "W2", "W10"]}), "published_in": pd.DataFrame({"paper_id": []})}
    nodes, edges = node_edge_counts(tables)
    assert nodes == {"papers_corpus": 2, "papers_cited": 4, "authors": 4, "institutions": 1, "sources": 0, "topics": 2}
    assert edges == {"cites_target": 6, "cites_context": 1, "written_by": 7, "affiliated_with": 1, "has_topic": 3,
                     "published_in": 0}


def test_reference_counts_per_corpus_article():
    refs = reference_counts(PAPERS, CITES).set_index("paper_id")
    assert list(refs.index) == ["W1", "W2"]  # corpus articles only; the context edge of W10 is not counted
    assert refs.loc["W1", ["raw", "kept", "year"]].tolist() == [5, 4, 2020]
    assert refs.loc["W2", ["raw", "kept"]].tolist() == [3, 2]
    no_edges = reference_counts(PAPERS, CITES[CITES.citing_id != "W2"]).set_index("paper_id")
    assert no_edges.loc["W2", "kept"] == 0


def test_self_citations_need_a_shared_author():
    target = CITES[CITES.citing_in_corpus]
    out = self_citation_edges(target, WRITTEN_BY).set_index(["citing_id", "cited_id"])
    assert len(out) == len(target)
    # W1 (A1, A2) cites W10 (A2, A9) and W12 (A1): self-citations. W2 (A2) cites W1 (A1, A2): self-citation.
    assert out.is_self.to_dict() == {("W1", "W10"): True, ("W1", "W11"): False, ("W1", "W12"): True,
                                     ("W1", "W13"): False, ("W2", "W1"): True, ("W2", "W12"): False}
    # W13 has no author: the edge cannot be judged and is left out of the denominator
    assert out.comparable.to_dict()[("W1", "W13")] is False and out.comparable.sum() == 5
    assert out[out.comparable].is_self.mean() == 3 / 5


def test_two_shared_authors_count_once():
    written = pd.DataFrame({"paper_id": ["W1", "W1", "W10", "W10"], "author_id": ["A1", "A2", "A1", "A2"]})
    target = pd.DataFrame({"citing_id": ["W1"], "cited_id": ["W10"]})
    out = self_citation_edges(target, written)
    assert len(out) == 1 and bool(out.is_self.iloc[0])


def test_retracted_works_cited_by_the_corpus():
    out = retracted_summary(PAPERS, CITES)
    assert out["retracted_cited_works"] == 1 and out["edges"] == 2 and out["citing_articles"] == 2
    assert out["retracted_in_corpus"] == 0
    assert out["edges_by_citing_year"] == {2020: 1, 2021: 1}
    # a retracted work cited only by a non-corpus paper does not count
    context_only = CITES.assign(citing_in_corpus=False)
    assert retracted_summary(PAPERS, context_only)["edges"] == 0


def test_quantiles_and_formats():
    q = quantiles(pd.Series(range(1, 102)))
    assert q["median"] == 51 and q["min"] == 1 and q["max"] == 101 and q["mean"] == 51
    assert pct(0.0712) == "7,1 %" and pct(0.5, 0) == "50 %"
