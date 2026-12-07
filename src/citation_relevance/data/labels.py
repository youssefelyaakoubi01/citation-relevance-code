"""Labeled edges: real citations (label 1) and injected negatives (label 0).

For every corpus article, 15 % of the eligible references are set aside and each one is replaced
by a paper the article does not cite. A negative inherits the thematic category of the reference it
replaces, and its type follows from it:

* ``facile``    the cited work is in another subfield than the citing article;
* ``dur``       same subfield, another primary topic;
* ``tres_dur``  same primary topic.

Every negative is published the same year as the citing article or before, is never a paper the
article really cites nor another version of one (same normalized title and a shared author), and is
matched to the reference it replaces on: the thematic category, the class of its citation
percentile rank within its publication year, its publication year (the nearest years are tried
first inside the allowed window), and whether it has an abstract.
When no candidate exists the rank and the year are relaxed step by step (``LEVELS``); the category,
the abstract and the "not after the citing article" constraints are never relaxed.

A negative shares an author with the citing article, or is in its source, when the reference it
replaces did (as far as candidates exist), and never otherwise.

Outputs (``labels.out_dir``): ``edges_labeled``, ``held_out_references``, ``graph_edges`` (the
observed graph: no held-out reference, no label), ``paper_citation_rank``, ``labels_summary.json``.
"""

from __future__ import annotations

import logging
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from citation_relevance.data.clean import UnionFind, normalize_title
from citation_relevance.data.extract import write_json_atomic
from citation_relevance.utils.config import ROOT, load_config
from citation_relevance.utils.seed import set_seed

logger = logging.getLogger("labels")

NEG_TYPES = ("facile", "dur", "tres_dur")
# thematic category of a (citing, cited) pair; a negative of type NEG_TYPES[i] has category CATEGORIES[i]
CATEGORIES = ("autre_sous_domaine", "meme_sous_domaine_autre_topic", "meme_topic")
LEVELS = ("exact", "classes_voisines", "annees_4", "annee_libre", "classe_libre")
STEERED_LEVELS = 3  # draws steered towards a shared author or the same source stop before "annee_libre"
NO_YEAR = -1


# ====================================================================== tables as arrays
@dataclass
class Papers:
    """Columns of ``papers`` and of its links as arrays indexed by the position of the paper."""

    ids: np.ndarray
    year: np.ndarray        # NO_YEAR when unknown
    percentile: np.ndarray  # citation percentile rank within the publication year, NaN without a year
    rank_class: np.ndarray  # class of the percentile, -1 without a year
    has_abstract: np.ndarray
    topic: np.ndarray       # code of the primary topic, -1 when none
    subfield: np.ndarray
    source: np.ndarray
    version: np.ndarray     # papers that are versions of the same work share this value
    in_corpus: np.ndarray
    non_english: np.ndarray
    retracted: np.ndarray
    doc_type: np.ndarray
    author_start: np.ndarray  # authors of paper i: author_codes[author_start[i]:author_start[i + 1]]
    author_codes: np.ndarray
    works_start: np.ndarray   # papers of author a: works[works_start[a]:works_start[a + 1]]
    works: np.ndarray

    def index_of(self, paper_ids: pd.Series | np.ndarray) -> np.ndarray:
        return pd.Index(self.ids).get_indexer(paper_ids)

    def authors(self, i: int) -> np.ndarray:
        return self.author_codes[self.author_start[i]:self.author_start[i + 1]]

    def works_of(self, author: int) -> np.ndarray:
        return self.works[self.works_start[author]:self.works_start[author + 1]]


def citation_percentile(year: pd.Series, cited_by_count: pd.Series) -> pd.Series:
    """Percentile rank of ``cited_by_count`` among the papers of the same publication year, in (0, 1]."""
    return cited_by_count.groupby(year).rank(pct=True, method="average")


def class_edges(cfg: dict) -> np.ndarray:
    """Upper bounds of the rank classes: equal classes, and a finer cut of the top where real references pile up."""
    n = cfg["rank_uniform_classes"]
    return np.array([k / n for k in range(1, n)] + list(cfg["rank_top_edges"]))


def rank_classes(percentile: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Class of each percentile (-1 when unknown); class i holds the values in (edges[i-1], edges[i]]."""
    return np.where(np.isnan(percentile), -1, np.searchsorted(edges, np.nan_to_num(percentile), side="left"))


def thematic_category(p: Papers, citing: np.ndarray, cited: np.ndarray) -> np.ndarray:
    """Index in CATEGORIES of each pair, -1 when a primary topic is unknown."""
    out = np.where(p.topic[citing] == p.topic[cited], 2, np.where(p.subfield[citing] == p.subfield[cited], 1, 0))
    return np.where((p.topic[citing] < 0) | (p.topic[cited] < 0), -1, out)


def csr(rows: np.ndarray, values: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Group ``values`` by row: (start offsets of length n_rows + 1, values sorted by row)."""
    order = np.lexsort((values, rows))
    start = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=start[1:])
    return start, values[order]


def version_groups(titles: pd.Series, papers_authors: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Papers with the same normalized title and at least one shared author get the same group number."""
    start, codes = papers_authors
    keys = titles.map(normalize_title).to_numpy()
    by_title: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        if key:
            by_title[key].append(i)
    groups = UnionFind()
    for members in by_title.values():
        if len(members) < 2:
            continue
        author_sets = [set(codes[start[i]:start[i + 1]].tolist()) for i in members]
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if author_sets[a] & author_sets[b]:
                    groups.union(members[a], members[b])
    version = np.arange(len(keys), dtype=np.int64)
    for i in groups.parent:
        version[i] = groups.find(i)
    return version


def load_papers(tables: Path, edges: np.ndarray) -> Papers:
    read = lambda name, cols: pq.read_table(tables / f"{name}.parquet", columns=cols).to_pandas()
    papers = read("papers", ["paper_id", "title", "abstract_n_words", "publication_year", "language", "type",
                             "cited_by_count", "is_retracted", "in_corpus"]).sort_values("paper_id", ignore_index=True)
    n = len(papers)
    position = pd.Series(np.arange(n), index=papers.paper_id)

    primary = read("has_topic", ["paper_id", "topic_id", "rank"]).query("rank == 0")
    primary = primary.merge(read("topics", ["topic_id", "subfield_id"]), on="topic_id")
    source = read("published_in", ["paper_id", "source_id"]).drop_duplicates("paper_id")

    def codes(frame: pd.DataFrame, column: str) -> np.ndarray:
        out = np.full(n, -1, dtype=np.int64)
        out[position.loc[frame.paper_id].to_numpy()] = pd.factorize(frame[column], sort=True)[0]
        return out

    written = read("written_by", ["paper_id", "author_id"]).drop_duplicates()
    paper_pos = position.loc[written.paper_id].to_numpy()
    author_code = pd.factorize(written.author_id, sort=True)[0]
    author_start, author_codes = csr(paper_pos, author_code, n)
    works_start, works = csr(author_code, paper_pos, int(author_code.max()) + 1 if len(author_code) else 0)

    year = papers.publication_year
    percentile = citation_percentile(year, papers.cited_by_count).to_numpy(dtype=float)
    rank_class = rank_classes(percentile, edges).astype(np.int64)
    language = papers.language
    return Papers(
        ids=papers.paper_id.to_numpy(dtype=object),
        year=year.fillna(NO_YEAR).to_numpy(dtype=np.int64),
        percentile=percentile, rank_class=rank_class,
        has_abstract=(papers.abstract_n_words > 0).to_numpy(),
        topic=codes(primary, "topic_id"), subfield=codes(primary, "subfield_id"), source=codes(source, "source_id"),
        version=version_groups(papers.title, (author_start, author_codes)),
        in_corpus=papers.in_corpus.to_numpy(dtype=bool),
        non_english=(language.notna() & (language != "en")).to_numpy(dtype=bool),
        retracted=papers.is_retracted.to_numpy(dtype=bool),
        doc_type=papers["type"].fillna("inconnu").to_numpy(dtype=object),
        author_start=author_start, author_codes=author_codes, works_start=works_start, works=works,
    )


def shares_author(p: Papers, citing: np.ndarray, cited: np.ndarray) -> np.ndarray:
    """True where the two papers have at least one author in common."""
    out = np.zeros(len(citing), dtype=bool)
    cache: dict[int, set] = {}
    for k, (a, c) in enumerate(zip(citing.tolist(), cited.tolist(), strict=True)):
        if a not in cache:
            cache[a] = set(p.authors(a).tolist())
        mine = cache[a]
        out[k] = bool(mine) and any(x in mine for x in p.authors(c).tolist())
    return out


def split_of(years: np.ndarray, splits: dict[str, list[int]], unknown: str = "test") -> np.ndarray:
    """Split of each year; a year outside every range, or unknown, gets ``unknown``."""
    out = np.full(len(years), unknown, dtype=object)
    for name, (first, last) in splits.items():
        out[(years >= first) & (years <= last)] = name
    first_year = min(first for first, _ in splits.values())
    out[(years != NO_YEAR) & (years < first_year)] = next(iter(splits))  # older than the first split: visible from it
    return out


# ====================================================================== candidate index
class CandidateIndex:
    """Candidates grouped by (group, abstract, rank class) and sorted by year, for range queries."""

    def __init__(self, p: Papers, group: np.ndarray, n_classes: int) -> None:
        self.n_classes = n_classes
        candidates = np.flatnonzero((group >= 0) & (p.year != NO_YEAR) & (p.rank_class >= 0) & (p.topic >= 0))
        key = (group[candidates] * 2 + p.has_abstract[candidates]) * n_classes + p.rank_class[candidates]
        order = np.lexsort((candidates, p.year[candidates], key))
        self.items = candidates[order]
        self.years = p.year[candidates][order]
        unique, start = np.unique(key[order], return_index=True)
        end = np.append(start[1:], len(order))
        self.slices = {int(u): (int(s), int(e)) for u, s, e in zip(unique, start, end, strict=True)}

    def ranges(self, group: int, has_abstract: bool, classes: range, low: int, high: int) -> list[tuple[int, int]]:
        out = []
        for rank_class in classes:
            found = self.slices.get((group * 2 + int(has_abstract)) * self.n_classes + rank_class)
            if found:
                s, e = found
                left = s + int(np.searchsorted(self.years[s:e], low, "left"))
                right = s + int(np.searchsorted(self.years[s:e], high, "right"))
                if right > left:
                    out.append((left, right))
        return out

    def draw(self, rng: np.random.Generator, ranges: list[tuple[int, int]], valid: Any) -> int | None:
        """A uniformly drawn valid candidate of the ranges, or None."""
        total = sum(r - s for s, r in ranges)
        if total == 0:
            return None
        if total > 64:
            for _ in range(40):
                j = int(rng.integers(total))
                for s, r in ranges:
                    if j < r - s:
                        candidate = int(self.items[s + j])
                        break
                    j -= r - s
                if valid(candidate):
                    return candidate
            if total > 20000:
                return None
        pool = [c for s, r in ranges for c in self.items[s:r].tolist() if valid(c)]
        return pool[int(rng.integers(len(pool)))] if pool else None


def window(level: int, rank_class: int, year: int, citing_year: int, cfg: dict,
           half_width: int | None = None) -> tuple[range, int, int]:
    """Rank classes and publication years allowed at a relaxation level; never after the citing article.

    ``half_width`` narrows the year window of the level (see ``year_steps``).
    """
    n = len(class_edges(cfg)) + 1
    near = range(max(0, rank_class - 1), min(n, rank_class + 2))
    if level >= 3:
        return (near if level == 3 else range(n)), -10**6, citing_year
    width = (cfg["year_window"] if level < 2 else cfg["year_window_relaxed"]) if half_width is None else half_width
    classes = range(rank_class, rank_class + 1) if level == 0 else near
    return classes, year - width, min(citing_year, year + width)


def year_steps(level: int, cfg: dict) -> list[int | None]:
    """Year half-widths tried in turn inside a level: the nearest publication years first."""
    if level < 2:
        return list(range(cfg["year_window"] + 1))
    if level == 2:
        return list(range(cfg["year_window"] + 1, cfg["year_window_relaxed"] + 1))
    return [None]


# ====================================================================== construction
class Article:
    """One citing article during the draws: its attributes, what it may not receive, what it already got."""

    def __init__(self, p: Papers, article: int, real_references: np.ndarray) -> None:
        self.p = p
        self.year, self.topic, self.subfield, self.source = (
            int(x[article]) for x in (p.year, p.topic, p.subfield, p.source))
        # a paper really cited, the article itself, or another version of either, is never a candidate
        self.forbidden = set(p.version[real_references].tolist()) | {int(p.version[article])}
        self.chosen: set[int] = set()
        self.authors = set(p.authors(article).tolist())
        self._coauthored: np.ndarray | None = None

    def shares_author(self, c: int) -> bool:
        return bool(self.authors) and any(a in self.authors for a in self.p.authors(c).tolist())

    def same_source(self, c: int) -> bool:
        return self.source >= 0 and int(self.p.source[c]) == self.source

    def category(self, c: int) -> int:
        p = self.p
        if int(p.topic[c]) == self.topic:
            return 2
        return 1 if int(p.subfield[c]) == self.subfield else 0

    def valid(self, c: int, category: int, author: bool, source: bool) -> bool:
        """The candidate is allowed, has the wanted category, and shares an author / the source exactly as wanted."""
        if c in self.chosen or int(self.p.version[c]) in self.forbidden:
            return False
        return (self.category(c) == category and self.same_source(c) == source
                and self.shares_author(c) == author)

    def coauthored(self) -> np.ndarray:
        """Other works of the authors of the article that can be candidates."""
        if self._coauthored is None:
            p = self.p
            works = np.unique(np.concatenate([p.works_of(a) for a in sorted(self.authors)]))
            self._coauthored = works[(p.year[works] != NO_YEAR) & (p.rank_class[works] >= 0) & (p.topic[works] >= 0)]
        return self._coauthored


def round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


def build_labels(tables: Path, out_dir: Path, cfg: dict) -> dict:
    """Build the labeled edges and the observed graph from the cleaned tables; returns the summary."""
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    edges = class_edges(cfg)
    n_classes = len(edges) + 1
    p = load_papers(tables, edges)
    n = len(p.ids)
    logger.info("%d articles chargés, %d groupes de versions", n, n - len(np.unique(p.version)))

    cites = pq.read_table(tables / "cites.parquet").to_pandas()
    citing, cited = p.index_of(cites.citing_id), p.index_of(cites.cited_id)
    from_corpus = cites.citing_in_corpus.to_numpy(dtype=bool)
    datable = (p.year[cited] != NO_YEAR) & (p.year[cited] <= p.year[citing])
    eligible = from_corpus & datable
    category = thematic_category(p, citing, cited)
    summary: dict[str, Any] = {
        "target_edges": int(from_corpus.sum()), "eligible_edges": int(eligible.sum()),
        "eligible_without_topic": int((eligible & (category < 0)).sum()),
        "moved_to_context": {"cited_after_citing": int((from_corpus & (p.year[cited] != NO_YEAR) & ~datable).sum()),
                             "cited_without_year": int((from_corpus & (p.year[cited] == NO_YEAR)).sum())},
    }
    article_split = split_of(p.year, cfg["splits"])

    single = np.zeros(n, dtype=np.int64)
    pools = {"all": CandidateIndex(p, single, n_classes), "subfield": CandidateIndex(p, p.subfield, n_classes),
             "topic": CandidateIndex(p, p.topic, n_classes), "source": CandidateIndex(p, p.source, n_classes)}

    # inside a level the nearest publication years are tried first
    all_steps = [(lv, width) for lv in range(len(LEVELS)) for width in year_steps(lv, cfg)]
    steered_steps = [(lv, width) for lv, width in all_steps if lv < STEERED_LEVELS]

    # references of every corpus article: all real ones (never candidates) and the eligible ones
    order = np.lexsort((cited, citing))
    order = order[from_corpus[order]]
    bounds = np.flatnonzero(np.diff(citing[order], prepend=-1, append=-1))
    relaxations: dict[str, Counter] = {t: Counter() for t in NEG_TYPES}
    attributes = {t: Counter() for t in NEG_TYPES}             # shared author / same source: wanted and obtained
    positives: list[tuple[int, int]] = []
    negatives: list[tuple[int, int, int, int]] = []           # citing, negative, category, level
    held_out: list[tuple[int, int, int, int, int]] = []       # citing, reference, replaced by, category, level

    for b in range(len(bounds) - 1):
        rows = order[bounds[b]:bounds[b + 1]]
        article = int(citing[rows[0]])
        real = cited[rows]
        keep = eligible[rows]
        refs, ref_category = real[keep], category[rows][keep]
        # a reference whose category is unknown (no primary topic) is never set aside
        removable = np.flatnonzero(ref_category >= 0)
        k = min(round_half_up(cfg["negative_share"] * len(refs)), len(removable))
        removed = set(rng.choice(removable, size=k, replace=False).tolist()) if k else set()
        positives += [(article, int(r)) for i, r in enumerate(refs) if i not in removed]
        if not removed:
            continue

        ctx = Article(p, article, real)
        for slot in sorted(removed):
            ref, cat = int(refs[slot]), int(ref_category[slot])
            kind = NEG_TYPES[cat]
            ref_class, ref_year, ref_abstract = int(p.rank_class[ref]), int(p.year[ref]), bool(p.has_abstract[ref])
            ref_author, ref_source = ctx.shares_author(ref), ctx.same_source(ref)
            attributes[kind]["reference_shares_author"] += ref_author
            attributes[kind]["reference_same_source"] += ref_source
            pick, level = None, -1

            if ref_author:   # another work of the authors of the article, in the source of the article if the reference was
                works = ctx.coauthored()
                for source in dict.fromkeys((ref_source, False)):
                    accept = partial(ctx.valid, category=cat, author=True, source=source)
                    for lv, width in steered_steps:
                        classes, low, high = window(lv, ref_class, ref_year, ctx.year, cfg, width)
                        ok = ((p.has_abstract[works] == ref_abstract) & (p.year[works] >= low) & (p.year[works] <= high)
                              & (p.rank_class[works] >= classes.start) & (p.rank_class[works] < classes.stop))
                        pool = [c for c in works[ok].tolist() if accept(c)]
                        if pool:
                            pick, level = pool[int(rng.integers(len(pool)))], lv
                            break
                    if pick is not None:
                        break

            if pick is None and ref_source:   # a paper of the source of the article
                accept = partial(ctx.valid, category=cat, author=False, source=True)
                for lv, width in steered_steps:
                    classes, low, high = window(lv, ref_class, ref_year, ctx.year, cfg, width)
                    found = pools["source"].ranges(ctx.source, ref_abstract, classes, low, high)
                    pick = pools["source"].draw(rng, found, accept)
                    if pick is not None:
                        level = lv
                        break

            if pick is None:   # ordinary draw in the category: no shared author, another source
                accept = partial(ctx.valid, category=cat, author=False, source=False)
                name, group = (("all", 0), ("subfield", ctx.subfield), ("topic", ctx.topic))[cat]
                for lv, width in all_steps:
                    classes, low, high = window(lv, ref_class, ref_year, ctx.year, cfg, width)
                    pick = pools[name].draw(rng, pools[name].ranges(group, ref_abstract, classes, low, high), accept)
                    if pick is not None:
                        level = lv
                        break

            if pick is None:  # no candidate at any level: the reference stays a positive
                positives.append((article, ref))
                relaxations[kind]["non_remplacee"] += 1
                continue
            ctx.chosen.add(pick)
            negatives.append((article, pick, cat, level))
            held_out.append((article, ref, pick, cat, level))
            relaxations[kind][LEVELS[level]] += 1
            attributes[kind]["negatives"] += 1
            attributes[kind]["negative_shares_author"] += ctx.shares_author(pick)
            attributes[kind]["negative_same_source"] += ctx.same_source(pick)

    logger.info("%d positifs, %d négatifs", len(positives), len(negatives))
    summary["relaxation"] = {t: dict(c) for t, c in relaxations.items()}
    summary["attributes"] = {t: dict(c) for t, c in attributes.items()}

    # ---- labeled edges
    pos = np.array(positives, dtype=np.int64).reshape(-1, 2)
    neg = np.array([(a, c) for a, c, _, _ in negatives], dtype=np.int64).reshape(-1, 2)
    e_citing, e_cited = np.concatenate([pos[:, 0], neg[:, 0]]), np.concatenate([pos[:, 1], neg[:, 1]])
    n_pos, n_neg = len(pos), len(neg)
    neg_shares = shares_author(p, neg[:, 0], neg[:, 1])
    neg_source = (p.source[neg[:, 0]] >= 0) & (p.source[neg[:, 0]] == p.source[neg[:, 1]])
    edge_category = thematic_category(p, e_citing, e_cited)
    labeled = pd.DataFrame({
        "citing_id": p.ids[e_citing], "cited_id": p.ids[e_cited],
        "label": np.r_[np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)],
        "thematic_category": [CATEGORIES[c] if c >= 0 else None for c in edge_category.tolist()],
        "neg_type": [None] * n_pos + [NEG_TYPES[c] for _, _, c, _ in negatives],
        "split": article_split[e_citing], "citing_year": p.year[e_citing].astype(np.int32),
        "relaxation": [None] * n_pos + [LEVELS[lv] for _, _, _, lv in negatives],
        "neg_shares_author": pd.array([None] * n_pos + neg_shares.tolist(), dtype="boolean"),
        "neg_same_source": pd.array([None] * n_pos + neg_source.tolist(), dtype="boolean"),
        "citing_non_english": p.non_english[e_citing], "cited_non_english": p.non_english[e_cited],
        "cited_retracted": p.retracted[e_cited],
    })

    # ---- observed graph: supervised edges and context edges; the held-out references are absent
    other = ~eligible   # citations between cited works, and corpus citations that cannot be classified
    g_citing, g_cited = np.concatenate([e_citing, citing[other]]), np.concatenate([e_cited, cited[other]])
    graph = pd.DataFrame({
        "citing_id": p.ids[g_citing], "cited_id": p.ids[g_cited],
        "role": np.r_[np.full(len(e_citing), "supervisee", dtype=object), np.full(int(other.sum()), "contexte", dtype=object)],
        "visible_from": split_of(p.year[g_citing], cfg["splits"]),
    })

    # ---- cited by at least one other visible reference of the article (two-step neighbour)
    visible = from_corpus[np.flatnonzero(other)]
    a_refs = pd.DataFrame({"a": np.concatenate([e_citing, citing[other][visible]]),
                           "r": np.concatenate([e_cited, cited[other][visible]])})
    two_steps = a_refs.merge(pd.DataFrame({"r": g_citing, "c": g_cited}), on="r")
    reached = np.unique(two_steps.a.to_numpy() * n + two_steps.c.to_numpy())
    labeled.insert(10, "cited_by_a_reference", np.isin(e_citing * n + e_cited, reached))

    h = np.array([(a, r, c, lv) for a, r, c, _, lv in held_out], dtype=np.int64).reshape(-1, 4)  # c: the negative
    held = pd.DataFrame({
        "citing_id": p.ids[h[:, 0]], "cited_id": p.ids[h[:, 1]], "replaced_by": p.ids[h[:, 2]],
        "neg_type": [NEG_TYPES[c] for *_, c, _ in held_out], "relaxation": [LEVELS[lv] for lv in h[:, 3]],
        "split": article_split[h[:, 0]],
    })
    rank = pd.DataFrame({"paper_id": p.ids, "citation_percentile": p.percentile})

    # ---- write
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, frame, keys in (("edges_labeled", labeled, ["citing_id", "cited_id"]),
                              ("held_out_references", held, ["citing_id", "cited_id"]),
                              ("graph_edges", graph, ["citing_id", "cited_id"]),
                              ("paper_citation_rank", rank, ["paper_id"])):
        frame = frame.sort_values(keys, ignore_index=True)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), tmp / f"{name}.parquet", compression="zstd")
    counts = labeled.assign(kind=labeled.neg_type.fillna("positif")).groupby(["split", "kind"]).size()
    summary.update({
        "seed": cfg["seed"], "negative_share": cfg["negative_share"],
        "counts": {f"{s}/{k}": int(v) for (s, k), v in counts.items()},
        "articles": {s: int(v) for s, v in labeled.groupby("split").citing_id.nunique().items()},
        "held_out": len(held), "graph_edges": {k: int(v) for k, v in graph.role.value_counts().items()},
    })
    write_json_atomic(tmp / "labels_summary.json", summary)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()["labels"]
    out_dir = (ROOT / cfg["out_dir"]).resolve()
    if (ROOT / "data" / "processed").resolve() not in out_dir.parents:
        raise SystemExit("labels.out_dir doit être un sous-dossier de data/processed (il est remplacé à chaque run)")
    summary = build_labels(ROOT / cfg["tables_dir"], out_dir, cfg)
    for key, value in summary["counts"].items():
        print(f"{key:22s} {value:>9,}".replace(",", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
