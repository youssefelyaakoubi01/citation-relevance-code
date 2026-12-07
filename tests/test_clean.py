"""Tests of the cleaning on small synthetic JSONL files, and integrity checks on the real tables."""

import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from citation_relevance.data.clean import (
    SCHEMAS,
    build_tables,
    normalize_doi,
    normalize_title,
    reconstruct_abstract,
)
from citation_relevance.utils.config import ROOT, load_config

URL = "https://openalex.org/"
LONG = {f"w{i}": [i] for i in range(60)}  # a 60-word abstract
SHORT = {f"w{i}": [i] for i in range(10)}
AUTO = "auto"  # a title of its own for every work


def work(n, title=AUTO, abstract=LONG, year=2020, authors=("A1",), refs=(), doi=None, cited_by=0, source="S1",
         topics=("T1",), institutions=("I1",), retracted=False):
    return {
        "id": URL + f"W{n}", "doi": doi, "title": f"Paper number {n}" if title is AUTO else title,
        "publication_year": year,
        "abstract_inverted_index": abstract, "referenced_works": [URL + f"W{r}" for r in refs],
        "authorships": [{"author_position": "first" if i == 0 else "last", "is_corresponding": i == 0,
                         "author": {"id": URL + a, "display_name": f"Author {a}", "orcid": None},
                         "institutions": [{"id": URL + inst, "display_name": f"Inst {inst}", "ror": None,
                                           "country_code": "MA", "type": "education"} for inst in institutions]}
                        for i, a in enumerate(authors)],
        "primary_location": {"is_oa": True, "version": "publishedVersion",
                             "source": {"id": URL + source, "display_name": f"Source {source}", "type": "journal",
                                        "issn_l": None, "is_oa": False, "host_organization_name": None}}
        if source else None,
        "topics": [{"id": URL + t, "display_name": f"Topic {t}", "score": 0.9 - 0.1 * i,
                    "subfield": {"id": URL + "subfields/1702", "display_name": "Artificial Intelligence"},
                    "field": {"id": URL + "fields/17", "display_name": "Computer Science"},
                    "domain": {"id": URL + "domains/3", "display_name": "Physical Sciences"}}
                   for i, t in enumerate(topics)],
        "cited_by_count": cited_by, "is_retracted": retracted, "language": "en", "type": "article",
    }


def run(tmp_path, corpus, cited, hidden=(), name="out"):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    (raw / "works.jsonl").write_text("".join(json.dumps(r) + "\n" for r in corpus))
    (raw / "cited_works.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cited))
    (raw / "cited_hidden_by_default.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in hidden))
    out = tmp_path / "processed" / name
    summary = build_tables(raw, out, min_words=50)
    return {t: pq.read_table(out / f"{t}.parquet").to_pandas() for t in SCHEMAS}, summary


def nonzero(counters):
    return {k: v for k, v in counters.items() if v}


def edges(tables):
    return sorted(zip(tables["cites"].citing_id, tables["cites"].cited_id, tables["cites"].citing_in_corpus,
                      strict=True))


# ------------------------------------------------------------------ text helpers
def test_abstract_is_rebuilt_in_word_order():
    inverted = {"relevance": [3], "Detecting": [0], "of": [2, 5], "the": [1], "references": [4], "papers": [6]}
    assert reconstruct_abstract(inverted) == "Detecting the of relevance references of papers"
    assert reconstruct_abstract(None) == "" and reconstruct_abstract({}) == ""
    assert reconstruct_abstract({"a\n": [0], " b ": [1]}) == "a b"


def test_title_and_doi_normalization():
    assert normalize_title("  Déjà-vu:  A   SURVEY (2nd ed.) ") == "deja vu a survey 2nd ed"
    assert normalize_title(None) == ""
    assert normalize_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert normalize_doi("http://dx.doi.org/10.1/x") == "10.1/x" and normalize_doi(None) == ""


# ------------------------------------------------------------------ filters
def test_filters_apply_as_decided(tmp_path):
    corpus = [work(1, refs=(10, 11, 12)), work(2, title=" "), work(3, abstract=SHORT), work(4, abstract=None)]
    cited = [work(10, abstract=None), work(11, abstract=SHORT), work(12, title=None)]
    tables, summary = run(tmp_path, corpus, cited)
    papers = tables["papers"].set_index("paper_id")
    # corpus: no title and abstracts under 50 words go; cited: only the missing title goes
    assert sorted(papers.index) == ["W1", "W10", "W11"]
    assert summary["removed"] == {"corpus": {"no_title": 1, "short_abstract": 2}, "cited": {"no_title": 1}}
    assert summary["kept"] == {"corpus": 1, "cited": 2}
    assert papers.loc["W1", "abstract_n_words"] == 60 and papers.loc["W1", "in_corpus"]
    assert pd.isna(papers.loc["W10", "abstract"]) and papers.loc["W10", "abstract_n_words"] == 0
    assert papers.loc["W11", "abstract_n_words"] == 10 and not papers.loc["W11", "in_corpus"]
    assert papers.loc["W1", "n_references_raw"] == 3
    assert edges(tables) == [("W1", "W10", True), ("W1", "W11", True)]
    assert nonzero(summary["edges"]["target"]) == {"raw": 3, "kept": 2, "lost_cited_removed": 1}
    assert set(summary["edges"]["context"]) == set(summary["edges"]["target"])


def test_citation_needs_metadata_on_both_ends(tmp_path):
    corpus = [work(1, refs=(10, 99, 2)), work(2, abstract=SHORT, refs=(10, 11))]
    cited = [work(10, refs=(11, 1, 77)), work(11)]
    tables, summary = run(tmp_path, corpus, cited)
    # W99 was never downloaded, W2 is removed: their edges disappear, and so do the edges W2 made
    assert edges(tables) == [("W1", "W10", True), ("W10", "W1", False), ("W10", "W11", False)]
    assert nonzero(summary["edges"]["target"]) == {"raw": 5, "kept": 1, "lost_cited_no_metadata": 1,
                                                   "lost_cited_removed": 1, "lost_citing_removed": 2}
    assert nonzero(summary["edges"]["context"]) == {"raw": 3, "kept": 2, "lost_cited_no_metadata": 1}


# ------------------------------------------------------------------ duplicates
def test_duplicates_are_merged_and_citations_redirected(tmp_path):
    corpus = [work(1, refs=(10, 11, 20, 21)), work(2, title="Same Paper", authors=("A7", "A8"), refs=(1,))]
    cited = [
        work(10, doi="https://doi.org/10.1/X", cited_by=5),
        work(11, doi="https://doi.org/10.1/x", cited_by=50),          # same DOI as W10, more cited: kept
        work(20, title="same paper!", authors=("A8",), cited_by=999),  # same title, year and an author as W2
        work(21, title="Same paper", authors=("A9",)),                  # same title and year, no shared author
        work(22, title="Same paper", authors=("A8",), year=2019),       # shared author but another year
    ]
    tables, summary = run(tmp_path, corpus, cited)
    assert sorted(tables["papers"].paper_id) == ["W1", "W11", "W2", "W21", "W22"]
    assert summary["removed"]["cited"] == {"duplicate": 2}
    assert summary["duplicates_merged_by_rule"] == {"same_doi": 1, "same_title_year_author": 1}
    assert summary["same_title_shared_author_other_year_not_merged"] == 1
    # W10 -> W11 (repeated edge dropped), W20 -> W2 (the corpus article wins although W20 is more cited)
    assert edges(tables) == [("W1", "W11", True), ("W1", "W2", True), ("W1", "W21", True), ("W2", "W1", True)]
    assert summary["edges"]["target"]["redirected"] == 2
    assert summary["edges"]["target"]["lost_repeated_after_merge"] == 1


def test_generic_titles_are_not_merged(tmp_path):
    cited = [work(10 + i, title="Introduction", authors=(f"A{i}",)) for i in range(4)]
    tables, summary = run(tmp_path, [work(1, refs=range(10, 14))], cited)
    assert len(tables["papers"]) == 5 and "duplicate" not in summary["removed"]["cited"]


def test_self_loop_created_by_a_merge_is_dropped(tmp_path):
    corpus = [work(1, title="Paper", authors=("A1",), refs=(10,))]
    cited = [work(10, title="paper", authors=("A1",))]  # the cited record is the corpus article itself
    tables, summary = run(tmp_path, corpus, cited)
    assert list(tables["papers"].paper_id) == ["W1"] and len(tables["cites"]) == 0
    assert summary["edges"]["target"]["lost_self_loop"] == 1


# ------------------------------------------------------------------ tables
def test_node_and_link_tables(tmp_path):
    corpus = [work(1, authors=("A1", "A2", "A1"), refs=(10,), topics=("T1", "T2"), institutions=("I1", "I2"))]
    cited = [work(10, authors=("A2",), source=None, topics=(), institutions=())]
    tables, summary = run(tmp_path, corpus, cited, hidden=["W10"])
    assert sorted(tables["authors"].author_id) == ["A1", "A2"]
    assert sorted(tables["institutions"].institution_id) == ["I1", "I2"]
    assert list(tables["sources"].source_id) == ["S1"] and list(tables["topics"].topic_id) == ["T1", "T2"]
    assert tables["topics"].iloc[0].to_dict() == {
        "topic_id": "T1", "display_name": "Topic T1", "subfield_id": "1702",
        "subfield_name": "Artificial Intelligence", "field_id": "17", "field_name": "Computer Science",
        "domain_id": "3", "domain_name": "Physical Sciences"}
    written = tables["written_by"]
    # the author listed twice on W1 gives one row; positions follow the order of the authorship list
    assert list(zip(written.paper_id, written.author_id, written.position, written.author_position,
                    strict=True)) == [("W1", "A1", 0, "first"), ("W1", "A2", 1, "last"), ("W10", "A2", 0, "first")]
    assert len(tables["affiliated_with"]) == 4  # 2 authors x 2 institutions on W1, none on W10
    assert list(tables["published_in"].paper_id) == ["W1"]
    assert list(zip(tables["has_topic"].topic_id, tables["has_topic"]["rank"], strict=True)) == [("T1", 0), ("T2", 1)]
    hidden = tables["papers"].set_index("paper_id").hidden_by_default
    assert hidden["W10"] and not hidden["W1"]
    assert summary["rows"] == {name: len(table) for name, table in tables.items()}


def test_two_runs_give_identical_tables(tmp_path):
    corpus = [work(n, authors=(f"A{n}", "A1"), refs=(10, 11, 3 - n)) for n in (2, 1)]
    cited = [work(11, refs=(10,)), work(10)]
    first, _ = run(tmp_path, corpus, cited, name="a")
    run(tmp_path, list(reversed(corpus)), list(reversed(cited)), name="b")  # input order does not matter
    for name in SCHEMAS:
        a = pq.read_table(tmp_path / "processed" / "a" / f"{name}.parquet")
        assert a.equals(pq.read_table(tmp_path / "processed" / "b" / f"{name}.parquet")), name
        assert a.schema.equals(SCHEMAS[name]), name
    assert list(first["papers"].paper_id) == sorted(first["papers"].paper_id)
    assert not (tmp_path / "processed" / "a.tmp").exists()


# ------------------------------------------------------------------ the real tables
PROCESSED = ROOT / load_config()["cleaning"]["out_dir"]
real = pytest.mark.skipif(not (PROCESSED / "papers.parquet").exists(), reason="tables not built on this machine")


@real
def test_real_tables_keys_and_filters():
    def column(table, name):
        return pq.read_table(PROCESSED / f"{table}.parquet", columns=[name]).column(name).to_pandas()

    keys = {"papers": "paper_id", "authors": "author_id", "sources": "source_id", "topics": "topic_id",
            "institutions": "institution_id"}
    ids = {table: column(table, key) for table, key in keys.items()}
    for table, values in ids.items():
        assert values.is_unique and values.notna().all(), table
    links = {"cites": [("citing_id", "papers"), ("cited_id", "papers")],
             "written_by": [("paper_id", "papers"), ("author_id", "authors")],
             "published_in": [("paper_id", "papers"), ("source_id", "sources")],
             "has_topic": [("paper_id", "papers"), ("topic_id", "topics")],
             "affiliated_with": [("paper_id", "papers"), ("author_id", "authors"),
                                 ("institution_id", "institutions")]}
    for table, foreign in links.items():
        for name, target in foreign:
            assert column(table, name).isin(set(ids[target])).all(), f"{table}.{name}"

    papers = pq.read_table(PROCESSED / "papers.parquet",
                           columns=["paper_id", "title", "abstract_n_words", "in_corpus"]).to_pandas()
    assert (papers.title.str.strip().str.len() > 0).all()
    minimum = load_config()["cleaning"]["min_abstract_words"]
    assert (papers.loc[papers.in_corpus, "abstract_n_words"] >= minimum).all()

    cites = pq.read_table(PROCESSED / "cites.parquet").to_pandas()
    assert (cites.citing_id != cites.cited_id).all()
    assert not cites.duplicated(["citing_id", "cited_id"]).any()
    corpus = set(papers.loc[papers.in_corpus, "paper_id"])
    assert (cites.citing_id.isin(corpus) == cites.citing_in_corpus).all()
