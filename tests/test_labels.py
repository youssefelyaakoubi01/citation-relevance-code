"""One test per constraint of the labeled edges, run on a synthetic graph and on the real files."""

import copy
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from synthetic import make_tables

from citation_relevance.data.clean import normalize_title
from citation_relevance.data.labels import (
    CATEGORIES,
    LEVELS,
    NEG_TYPES,
    NO_YEAR,
    Papers,
    build_labels,
    citation_percentile,
    class_edges,
    load_papers,
    rank_classes,
    round_half_up,
    shares_author,
    split_of,
    thematic_category,
    window,
    year_steps,
)
from citation_relevance.utils.config import ROOT, load_config

CFG = load_config()["labels"]
OUTPUTS = ("edges_labeled", "held_out_references", "graph_edges", "paper_citation_rank")


# ====================================================================== what the tests look at
@dataclass
class Data:
    name: str
    cfg: dict
    p: Papers
    labeled: pd.DataFrame      # with the positions a (citing) and c (cited)
    held: pd.DataFrame         # with the positions a, r (reference) and c (its replacement)
    graph: pd.DataFrame
    cites: pd.DataFrame        # real citations, with a and c
    summary: dict
    titles: pd.Series

    @property
    def neg(self):
        return self.labeled[self.labeled.label == 0]

    @property
    def pos(self):
        return self.labeled[self.labeled.label == 1]


def load(name, tables, out, cfg):
    p = load_papers(tables, class_edges(cfg))
    read = lambda f: pq.read_table(out / f"{f}.parquet").to_pandas()
    labeled, held, graph = read("edges_labeled"), read("held_out_references"), read("graph_edges")
    cites = pq.read_table(tables / "cites.parquet").to_pandas()
    labeled["a"], labeled["c"] = p.index_of(labeled.citing_id), p.index_of(labeled.cited_id)
    held["a"], held["r"], held["c"] = (p.index_of(held[k]) for k in ("citing_id", "cited_id", "replaced_by"))
    cites["a"], cites["c"] = p.index_of(cites.citing_id), p.index_of(cites.cited_id)
    titles = pq.read_table(tables / "papers.parquet", columns=["paper_id", "title"]).to_pandas().set_index("paper_id").title
    return Data(name, cfg, p, labeled, held, graph, cites,
                json.loads((out / "labels_summary.json").read_text()), titles)


@pytest.fixture(scope="module", params=["synthetic", "real"])
def data(request, tmp_path_factory):
    if request.param == "synthetic":
        root = tmp_path_factory.mktemp("labels")
        make_tables(root / "tables")
        cfg = copy.deepcopy(CFG)
        build_labels(root / "tables", root / "processed" / "labels", cfg)
        return load("synthetic", root / "tables", root / "processed" / "labels", cfg)
    out = ROOT / CFG["out_dir"]
    if not (out / "edges_labeled.parquet").exists():
        pytest.skip("labels not built on this machine")
    return load("real", ROOT / CFG["tables_dir"], out, CFG)


def pairs(frame, n, a="a", c="c"):
    return frame[a].to_numpy() * n + frame[c].to_numpy()


# ====================================================================== constraints
def test_positives_are_real_citations_dated_and_not_after_the_citing_article(data):
    p, n = data.p, len(data.p.ids)
    real = data.cites[data.cites.citing_in_corpus]
    assert np.isin(pairs(data.pos, n), pairs(real, n)).all()
    assert (p.year[data.pos.c] != NO_YEAR).all()
    assert (p.year[data.pos.c] <= p.year[data.pos.a]).all()
    assert p.in_corpus[data.labeled.a].all()


def test_negatives_are_never_cited_by_the_article_nor_the_article_itself(data):
    n = len(data.p.ids)
    assert len(data.neg) > 0
    assert not np.isin(pairs(data.neg, n), pairs(data.cites, n)).any()  # includes held-out and context citations
    assert (data.neg.a != data.neg.c).all()


def test_negatives_are_never_another_version_of_a_cited_work(data):
    """Independent check from the titles and the authors: same normalized title and a shared author."""
    p = data.p
    key = data.titles.reindex(p.ids).map(normalize_title).to_numpy()
    real = data.cites[data.cites.citing_in_corpus].groupby("a").c.apply(list)
    neg = data.neg if len(data.neg) < 30000 else data.neg.sample(30000, random_state=0)
    for a, c in zip(neg.a.tolist(), neg.c.tolist(), strict=True):
        mine = set(p.authors(c).tolist())
        for r in [*real[a], a]:
            if key[r] and key[r] == key[c]:
                assert not (mine & set(p.authors(r).tolist())), (p.ids[a], p.ids[c], p.ids[r])


def test_negatives_are_published_the_same_year_or_before(data):
    p = data.p
    assert (p.year[data.neg.c] != NO_YEAR).all()
    assert (p.year[data.neg.c] <= p.year[data.neg.a]).all()


def test_fifteen_percent_of_each_reference_list_is_replaced(data):
    p, cfg = data.p, data.cfg
    real = data.cites[data.cites.citing_in_corpus]
    eligible = real[(p.year[real.c] != NO_YEAR) & (p.year[real.c] <= p.year[real.a])]
    n_refs = eligible.groupby("a").size()
    # a reference without a thematic category (cited work without a topic) is never set aside
    removable = eligible[thematic_category(p, eligible.a.to_numpy(), eligible.c.to_numpy()) >= 0].groupby("a").size()
    wanted = n_refs.map(lambda v: round_half_up(cfg["negative_share"] * v))
    wanted = np.minimum(wanted, removable.reindex(n_refs.index, fill_value=0))
    n_neg = data.neg.groupby("a").size().reindex(n_refs.index, fill_value=0)
    n_pos = data.pos.groupby("a").size().reindex(n_refs.index, fill_value=0)
    n_held = data.held.groupby("a").size().reindex(n_refs.index, fill_value=0)
    not_replaced = sum(v.get("non_remplacee", 0) for v in data.summary["relaxation"].values())
    assert (n_neg <= wanted).all() and int((wanted - n_neg).sum()) == not_replaced
    assert (n_held == n_neg).all()                    # one reference set aside per negative
    assert (n_pos + n_held == n_refs).all()           # every eligible reference is a positive or set aside
    assert not_replaced <= 0.001 * len(data.neg)
    assert abs(len(data.neg) / len(eligible) - cfg["negative_share"]) < 0.01


def test_each_type_follows_its_definition(data):
    p, neg = data.p, data.neg
    assert set(neg.neg_type) == set(NEG_TYPES) and data.pos.neg_type.isna().all()
    a, c, kind = neg.a.to_numpy(), neg.c.to_numpy(), neg.neg_type.to_numpy()
    same_topic, same_subfield = p.topic[a] == p.topic[c], p.subfield[a] == p.subfield[c]
    assert (p.topic[c] >= 0).all()
    assert (~same_subfield)[kind == "facile"].all()                    # another subfield
    assert (same_subfield & ~same_topic)[kind == "dur"].all()          # same subfield, another topic
    assert same_topic[kind == "tres_dur"].all()                        # same topic


def test_a_negative_inherits_the_category_of_the_reference_it_replaces(data):
    p, held = data.p, data.held
    of_reference = thematic_category(p, held.a.to_numpy(), held.r.to_numpy())
    of_negative = thematic_category(p, held.a.to_numpy(), held.c.to_numpy())
    assert (of_reference >= 0).all() and (of_reference == of_negative).all()    # never relaxed
    assert (held.neg_type.to_numpy() == np.array(NEG_TYPES, dtype=object)[of_negative]).all()
    # the column of the labeled edges is the category of the pair, for positives and negatives alike
    expected = thematic_category(p, data.labeled.a.to_numpy(), data.labeled.c.to_numpy())
    column = data.labeled.thematic_category.map({name: i for i, name in enumerate(CATEGORIES)}).fillna(-1)
    assert (column.to_numpy() == expected).all()
    assert data.neg.thematic_category.notna().all()
    # so the types come in the proportions of the real references, article by article
    per_article = data.neg.groupby(["a", "neg_type"]).size()
    removed = held.groupby(["a", "neg_type"]).size()
    assert per_article.equals(removed.reindex(per_article.index))


def test_matching_respects_the_recorded_relaxation_level(data):
    p, cfg, held = data.p, data.cfg, data.held
    r, c, a = held.r.to_numpy(), held.c.to_numpy(), held.a.to_numpy()
    level = held.relaxation.map({name: i for i, name in enumerate(LEVELS)}).to_numpy()
    assert (p.has_abstract[r] == p.has_abstract[c]).all()            # never relaxed
    assert (p.year[c] <= p.year[a]).all()                             # never relaxed
    class_gap, year_gap = np.abs(p.rank_class[r] - p.rank_class[c]), np.abs(p.year[r] - p.year[c])
    assert (class_gap[level == 0] == 0).all() and (class_gap[level <= 3] <= 1).all()
    assert (year_gap[level <= 1] <= cfg["year_window"]).all()
    assert (year_gap[level == 2] <= cfg["year_window_relaxed"]).all()
    # the level stored with the negative is the one stored with the reference it replaces
    merged = data.neg.merge(held, left_on=["citing_id", "cited_id"], right_on=["citing_id", "replaced_by"])
    assert len(merged) == len(data.neg) == len(held)
    assert (merged.relaxation_x == merged.relaxation_y).all() and (merged.neg_type_x == merged.neg_type_y).all()
    assert data.pos.relaxation.isna().all()


def test_shared_author_and_same_source_follow_the_replaced_reference(data):
    p, neg, held = data.p, data.neg, data.held
    same_source = lambda a, c: (p.source[a] >= 0) & (p.source[a] == p.source[c])
    a, c, r = held.a.to_numpy(), held.c.to_numpy(), held.r.to_numpy()
    neg_author, ref_author = shares_author(p, a, c), shares_author(p, a, r)
    neg_source, ref_source = same_source(a, c), same_source(a, r)
    assert not (neg_author & ~ref_author).any()      # never a shared author when the reference had none
    assert not (neg_source & ~ref_source).any()      # never the source of the article when the reference was elsewhere
    assert neg_author.sum() > 0 and neg_source.sum() > 0
    # the two columns of the labeled edges say exactly that
    assert (neg.neg_shares_author.to_numpy(dtype=bool) == shares_author(p, neg.a.to_numpy(), neg.c.to_numpy())).all()
    assert (neg.neg_same_source.to_numpy(dtype=bool) == same_source(neg.a.to_numpy(), neg.c.to_numpy())).all()
    assert data.pos.neg_shares_author.isna().all() and data.pos.neg_same_source.isna().all()
    for kind, counts in data.summary["attributes"].items():
        mine = held.neg_type.to_numpy() == kind
        assert counts.get("negative_shares_author", 0) == neg_author[mine].sum()
        assert counts.get("negative_same_source", 0) == neg_source[mine].sum()
        assert counts.get("negatives", 0) == mine.sum()


def test_cited_by_a_reference_matches_its_definition(data):
    """Recomputed edge by edge on the observed graph, for a sample of articles."""
    labeled = data.labeled
    articles = pd.Series(labeled.citing_id.unique()).sample(min(150, labeled.citing_id.nunique()), random_state=0)
    sample = labeled[labeled.citing_id.isin(set(articles))]
    lists = data.graph[data.graph.citing_id.isin(set(articles))].groupby("citing_id").cited_id.apply(set)
    needed = set().union(*lists)
    cited_by = data.graph[data.graph.citing_id.isin(needed)].groupby("citing_id").cited_id.apply(set).to_dict()
    for a, c, flag in zip(sample.citing_id, sample.cited_id, sample.cited_by_a_reference, strict=True):
        assert flag == any(c in cited_by.get(r, ()) for r in lists[a] if r != c), (a, c)
    assert labeled.cited_by_a_reference.dtype == bool


def test_held_out_references_are_in_neither_the_labels_nor_the_graph(data):
    n = len(data.p.ids)
    held = pairs(data.held, n, "a", "r")
    graph = data.p.index_of(data.graph.citing_id) * n + data.p.index_of(data.graph.cited_id)
    assert len(held) > 0
    assert not np.isin(held, pairs(data.labeled, n)).any()
    assert not np.isin(held, graph).any()
    assert np.isin(held, pairs(data.cites[data.cites.citing_in_corpus], n)).all()  # they are real citations
    assert "label" not in data.graph.columns and "neg_type" not in data.graph.columns


def test_graph_holds_every_other_edge_once(data):
    n = len(data.p.ids)
    graph = data.p.index_of(data.graph.citing_id) * n + data.p.index_of(data.graph.cited_id)
    assert len(np.unique(graph)) == len(graph)
    supervised = data.graph.role.to_numpy() == "supervisee"
    assert set(graph[supervised]) == set(pairs(data.labeled, n))
    expected_context = np.setdiff1d(pairs(data.cites, n), np.r_[pairs(data.pos, n), pairs(data.held, n, "a", "r")])
    assert set(graph[~supervised]) == set(expected_context.tolist())


def test_citations_to_later_or_undated_works_are_context_only(data):
    p, n = data.p, len(data.p.ids)
    real = data.cites[data.cites.citing_in_corpus]
    undatable = real[(p.year[real.c] == NO_YEAR) | (p.year[real.c] > p.year[real.a])]
    assert len(undatable) > 0
    assert not np.isin(pairs(undatable, n), pairs(data.labeled, n)).any()
    graph = data.graph.assign(key=data.p.index_of(data.graph.citing_id) * n + data.p.index_of(data.graph.cited_id))
    assert (graph[graph.key.isin(pairs(undatable, n))].role == "contexte").all()
    moved = data.summary["moved_to_context"]
    assert moved["cited_after_citing"] + moved["cited_without_year"] == len(undatable)


def test_split_follows_the_year_of_the_citing_article(data):
    labeled, splits = data.labeled, data.cfg["splits"]
    assert (labeled.groupby("citing_id").split.nunique() == 1).all()   # all the references of an article together
    for name, (first, last) in splits.items():
        years = labeled.loc[labeled.split == name, "citing_year"]
        assert len(years) > 0 and years.between(first, last).all(), name
    assert (labeled.citing_year.to_numpy() == data.p.year[labeled.a]).all()
    assert (data.held.split.to_numpy() == split_of(data.p.year[data.held.a], splits)).all()


def test_edge_visibility_follows_the_year_of_its_citing_paper(data):
    graph, splits = data.graph, data.cfg["splits"]
    year = data.p.year[data.p.index_of(graph.citing_id)]
    first = min(v[0] for v in splits.values())
    expected = np.full(len(graph), "test", dtype=object)       # unknown year, or later than every split
    expected[(year != NO_YEAR) & (year <= splits["train"][1])] = "train"
    expected[(year >= splits["val"][0]) & (year <= splits["val"][1])] = "val"
    assert first == splits["train"][0]
    assert (graph.visible_from.to_numpy() == expected).all()
    supervised = graph[graph.role == "supervisee"].merge(data.labeled, on=["citing_id", "cited_id"])
    assert (supervised.visible_from == supervised.split).all()


def test_no_duplicate_edge_and_flag_columns_match_papers(data):
    p, labeled = data.p, data.labeled
    assert not labeled.duplicated(["citing_id", "cited_id"]).any()
    assert (labeled.citing_non_english.to_numpy() == p.non_english[labeled.a]).all()
    assert (labeled.cited_non_english.to_numpy() == p.non_english[labeled.c]).all()
    assert (labeled.cited_retracted.to_numpy() == p.retracted[labeled.c]).all()
    assert set(labeled.label.unique()) == {0, 1}
    assert labeled.cited_retracted.any() and labeled.citing_non_english.any()  # flagged, and both labels keep them
    assert set(labeled.loc[labeled.cited_retracted, "label"]) <= {0, 1}


def test_citation_percentile_is_a_rank_within_the_publication_year(data):
    rank = pq.read_table(ROOT / data.cfg["out_dir"] / "paper_citation_rank.parquet").to_pandas() \
        if data.name == "real" else None
    p = data.p
    known = ~np.isnan(p.percentile)
    assert (known == (p.year != NO_YEAR)).all()
    assert (p.percentile[known] > 0).all() and (p.percentile[known] <= 1).all()
    edges = class_edges(data.cfg)
    assert (p.rank_class[known] >= 0).all() and (p.rank_class[known] <= len(edges)).all()
    assert (p.rank_class[known] == rank_classes(p.percentile[known], edges)).all()
    if rank is not None:
        assert np.allclose(rank.set_index("paper_id").citation_percentile.reindex(p.ids).to_numpy()[known],
                           p.percentile[known])


# ====================================================================== unit tests
def test_percentile_rank_by_year():
    year = pd.Series([2020, 2020, 2020, 2020, 2021, 2021, None])
    out = citation_percentile(year, pd.Series([0, 10, 10, 50, 7, 3, 99]))
    assert out.tolist()[:6] == [0.25, 0.625, 0.625, 1.0, 1.0, 0.5] and np.isnan(out[6])


def test_rank_classes_are_finer_at_the_top():
    edges = class_edges({"rank_uniform_classes": 20, "rank_top_edges": [0.975, 0.99, 0.995, 0.999]})
    assert len(edges) == 23 and (np.diff(edges) > 0).all()
    values = np.array([0.03, 0.05, 0.051, 0.95, 0.96, 0.98, 0.992, 0.997, 0.9995, 1.0, np.nan])
    assert rank_classes(values, edges).tolist() == [0, 0, 1, 18, 19, 20, 21, 22, 23, 23, -1]


def test_rounding_and_relaxation_windows():
    assert [round_half_up(0.15 * n) for n in (3, 4, 10, 30, 31, 100)] == [0, 1, 2, 5, 5, 15]
    cfg = {"rank_uniform_classes": 20, "rank_top_edges": [0.975, 0.99, 0.995, 0.999], "year_window": 2,
           "year_window_relaxed": 4}
    assert window(0, 7, 2015, 2020, cfg) == (range(7, 8), 2013, 2017)
    assert window(0, 7, 2019, 2020, cfg) == (range(7, 8), 2017, 2020)      # never after the citing article
    assert window(1, 0, 2015, 2020, cfg) == (range(2), 2013, 2017)
    assert window(1, 23, 2015, 2020, cfg) == (range(22, 24), 2013, 2017)
    assert window(2, 7, 2015, 2020, cfg) == (range(6, 9), 2011, 2019)
    classes, low, high = window(3, 7, 2015, 2020, cfg)
    assert classes == range(6, 9) and low < 1500 and high == 2020
    assert window(4, 7, 2015, 2020, cfg)[0] == range(24) and window(4, 7, 2015, 2020, cfg)[2] == 2020
    # inside a level the nearest years come first, and the window never passes the citing article
    assert year_steps(0, cfg) == [0, 1, 2] and year_steps(1, cfg) == [0, 1, 2]
    assert year_steps(2, cfg) == [3, 4] and year_steps(3, cfg) == [None] and year_steps(4, cfg) == [None]
    assert window(0, 7, 2015, 2020, cfg, half_width=0) == (range(7, 8), 2015, 2015)
    assert window(1, 7, 2020, 2020, cfg, half_width=1) == (range(6, 9), 2019, 2020)
    assert window(2, 7, 2015, 2020, cfg, half_width=3) == (range(6, 9), 2012, 2018)


def test_split_of_years():
    splits = {"train": [2017, 2022], "val": [2023, 2023], "test": [2024, 2026]}
    years = np.array([2010, 2017, 2022, 2023, 2024, 2026, 2027, NO_YEAR])
    assert split_of(years, splits).tolist() == ["train", "train", "train", "val", "test", "test", "test", "test"]


def test_same_seed_same_files_and_another_seed_another_draw(tmp_path):
    make_tables(tmp_path / "tables", n_corpus=60, n_cited=900)
    cfg = copy.deepcopy(CFG)
    for name in ("a", "b"):
        build_labels(tmp_path / "tables", tmp_path / "processed" / name, cfg)
    build_labels(tmp_path / "tables", tmp_path / "processed" / "c", {**cfg, "seed": 1})
    read = lambda run, f: pq.read_table(tmp_path / "processed" / run / f"{f}.parquet")
    for f in OUTPUTS:
        assert read("a", f).equals(read("b", f)), f
    assert not read("a", "edges_labeled").equals(read("c", "edges_labeled"))
    assert read("a", "paper_citation_rank").equals(read("c", "paper_citation_rank"))
    assert not (tmp_path / "processed" / "a.tmp").exists()
