"""Cleaning of the raw pilot data into normalized Parquet tables.

Rules, in this order:

1. abstracts are rebuilt from ``abstract_inverted_index``;
2. works without a title are removed (corpus articles and cited works);
3. corpus articles whose abstract has fewer than ``cleaning.min_abstract_words`` words are removed
   (the filter is not applied to cited works: a column gives the length of their abstract);
4. duplicates are merged: same DOI, or same normalized title + same year + at least one shared author;
   citations to a merged work are redirected to the work that is kept;
5. a citation is kept only when both ends are in ``papers``; self-loops and repeated edges are dropped.

Node tables: ``papers``, ``authors``, ``sources``, ``topics``, ``institutions``.
Link tables: ``cites``, ``written_by``, ``published_in``, ``has_topic``, ``affiliated_with``.
``cites`` holds every citation between known papers; ``citing_in_corpus`` marks the edges to classify.

Two streaming passes over the JSONL files: the first one decides which works are kept, the second
one writes the tables. Rows are sorted by key, so two runs on the same input give identical tables.
"""

from __future__ import annotations

import logging
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyalex
import pyarrow as pa
import pyarrow.parquet as pq

from citation_relevance.data.extract import read_ids, read_jsonl, short_id, write_json_atomic
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("clean")

RAW_FILES = (("works.jsonl", True), ("cited_works.jsonl", False))  # (file, records are corpus articles)
BATCH_ROWS = 100_000
# "target" edges are made by corpus articles (the ones to classify), "context" edges by cited works
EDGE_COUNTERS = ("raw", "kept", "redirected", "lost_citing_removed", "lost_cited_no_metadata", "lost_cited_removed",
                 "lost_self_loop", "lost_repeated_after_merge")

SCHEMAS: dict[str, pa.Schema] = {
    "papers": pa.schema([
        ("paper_id", pa.string()), ("doi", pa.string()), ("title", pa.string()), ("abstract", pa.string()),
        ("abstract_n_words", pa.int32()), ("publication_year", pa.int32()), ("language", pa.string()),
        ("type", pa.string()), ("cited_by_count", pa.int64()), ("is_retracted", pa.bool_()),
        ("n_references_raw", pa.int32()), ("in_corpus", pa.bool_()), ("hidden_by_default", pa.bool_()),
    ]),
    "authors": pa.schema([("author_id", pa.string()), ("display_name", pa.string()), ("orcid", pa.string())]),
    "sources": pa.schema([
        ("source_id", pa.string()), ("display_name", pa.string()), ("type", pa.string()), ("issn_l", pa.string()),
        ("is_oa", pa.bool_()), ("host_organization_name", pa.string()),
    ]),
    "topics": pa.schema([
        ("topic_id", pa.string()), ("display_name", pa.string()), ("subfield_id", pa.string()),
        ("subfield_name", pa.string()), ("field_id", pa.string()), ("field_name", pa.string()),
        ("domain_id", pa.string()), ("domain_name", pa.string()),
    ]),
    "institutions": pa.schema([
        ("institution_id", pa.string()), ("display_name", pa.string()), ("ror", pa.string()),
        ("country_code", pa.string()), ("type", pa.string()),
    ]),
    "cites": pa.schema([("citing_id", pa.string()), ("cited_id", pa.string()), ("citing_in_corpus", pa.bool_())]),
    "written_by": pa.schema([
        ("paper_id", pa.string()), ("author_id", pa.string()), ("position", pa.int32()),
        ("author_position", pa.string()), ("is_corresponding", pa.bool_()),
    ]),
    "published_in": pa.schema([
        ("paper_id", pa.string()), ("source_id", pa.string()), ("is_oa", pa.bool_()), ("version", pa.string()),
    ]),
    "has_topic": pa.schema([
        ("paper_id", pa.string()), ("topic_id", pa.string()), ("rank", pa.int32()), ("score", pa.float64()),
    ]),
    "affiliated_with": pa.schema([
        ("paper_id", pa.string()), ("author_id", pa.string()), ("institution_id", pa.string()),
    ]),
}
SORT_KEYS = {
    "papers": ["paper_id"], "authors": ["author_id"], "sources": ["source_id"], "topics": ["topic_id"],
    "institutions": ["institution_id"], "cites": ["citing_id", "cited_id"], "written_by": ["paper_id", "position"],
    "published_in": ["paper_id"], "has_topic": ["paper_id", "rank"],
    "affiliated_with": ["paper_id", "author_id", "institution_id"],
}


# ====================================================================== text helpers
def reconstruct_abstract(inverted_index: dict | None) -> str:
    """Abstract text from the OpenAlex inverted index; empty string when there is none."""
    return " ".join((pyalex.invert_abstract(inverted_index) or "").split()) if inverted_index else ""


def normalize_title(title: str | None) -> str:
    """Lower-case letters and digits separated by single spaces, accents removed."""
    text = unicodedata.normalize("NFKD", title or "").casefold()
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", text).strip()


def normalize_doi(doi: str | None) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip().lower())


def author_ids(record: dict) -> list[str]:
    """Author identifiers in order of appearance, each once."""
    seen: dict[str, None] = {}
    for authorship in record.get("authorships") or []:
        author = authorship.get("author") or {}
        if author.get("id"):
            seen.setdefault(short_id(author["id"]))
    return list(seen)


def number(openalex_id: str) -> int:
    digits = re.sub(r"\D", "", openalex_id)
    return int(digits) if digits else 0


# ====================================================================== pass 1: what is kept
def iter_records(raw_dir: Path) -> Iterator[tuple[dict, bool]]:
    for name, in_corpus in RAW_FILES:
        for record in read_jsonl(raw_dir / name):
            yield record, in_corpus


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def decide(raw_dir: Path, min_words: int) -> tuple[set[str], dict[str, str], set[str], dict]:
    """First pass: the works kept, the redirection of merged duplicates, every identifier read, the counts."""
    all_ids: set[str] = set()
    removed: dict[str, Counter] = {"corpus": Counter(), "cited": Counter()}
    read: Counter = Counter()
    info: dict[str, tuple] = {}  # id -> (in_corpus, n_words, cited_by_count, doi, title key, year, authors)
    for record, in_corpus in iter_records(raw_dir):
        side = "corpus" if in_corpus else "cited"
        read[side] += 1
        pid = short_id(record["id"])
        if pid in all_ids:  # the same identifier twice
            removed[side]["same_id"] += 1
            continue
        all_ids.add(pid)
        title = (record.get("title") or "").strip()
        n_words = len(reconstruct_abstract(record.get("abstract_inverted_index")).split())
        if not title:
            removed[side]["no_title"] += 1
        elif in_corpus and n_words < min_words:
            removed[side]["short_abstract"] += 1
        else:
            info[pid] = (in_corpus, n_words, record.get("cited_by_count") or 0, normalize_doi(record.get("doi")),
                         normalize_title(title), record.get("publication_year"), frozenset(author_ids(record)))

    # ---- duplicates
    groups = UnionFind()
    merged_by: Counter = Counter()
    by_doi: dict[str, list[str]] = defaultdict(list)
    by_title_year: dict[tuple, list[str]] = defaultdict(list)
    by_title: dict[str, list[str]] = defaultdict(list)
    for pid, (_, _, _, doi, title_key, year, _) in info.items():
        if doi:
            by_doi[doi].append(pid)
        if title_key:
            by_title[title_key].append(pid)
            if year is not None:
                by_title_year[(title_key, year)].append(pid)
    for ids in by_doi.values():
        for other in ids[1:]:
            merged_by["same_doi"] += groups.union(ids[0], other)
    for ids in by_title_year.values():
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if info[a][6] & info[b][6]:
                    merged_by["same_title_year_author"] += groups.union(a, b)
    members: dict[str, list[str]] = defaultdict(list)
    for pid in groups.parent:
        members[groups.find(pid)].append(pid)
    redirect: dict[str, str] = {}
    for ids in members.values():
        if len(ids) < 2:
            continue
        # keep: a corpus article, then one with an abstract, then the most cited, then the smallest identifier
        keep = min(ids, key=lambda p: (not info[p][0], info[p][1] == 0, -info[p][2], number(p)))
        for pid in ids:
            if pid != keep:
                redirect[pid] = keep
                removed["corpus" if info[pid][0] else "cited"]["duplicate"] += 1
    kept = set(info) - set(redirect)

    # same title and a shared author but different years (preprint and published version): counted, not merged
    unmerged_pairs = 0
    for ids in by_title.values():
        ids = [p for p in ids if p in kept]
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                unmerged_pairs += bool(info[a][5] != info[b][5] and info[a][6] & info[b][6])

    counts = {
        "read": dict(read),
        "removed": {side: dict(c) for side, c in removed.items()},
        "duplicates_merged_by_rule": dict(merged_by),
        "same_title_shared_author_other_year_not_merged": unmerged_pairs,
        "kept": {"corpus": sum(info[p][0] for p in kept), "cited": sum(not info[p][0] for p in kept)},
    }
    return kept, redirect, all_ids, counts


# ====================================================================== pass 2: tables
class TableBuilder:
    """Collects rows as compact Arrow batches; ``write`` sorts them by key and saves one Parquet file."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.schema = SCHEMAS[name]
        self.rows: list[tuple] = []
        self.batches: list[pa.Table] = []
        self.n = 0

    def add(self, *row: Any) -> None:
        self.rows.append(row)
        if len(self.rows) >= BATCH_ROWS:
            self._flush()

    def _flush(self) -> None:
        if self.rows:
            columns = list(zip(*self.rows, strict=True))
            arrays = [pa.array(col, type=field.type) for col, field in zip(columns, self.schema, strict=True)]
            self.batches.append(pa.Table.from_arrays(arrays, schema=self.schema))
            self.n += len(self.rows)
            self.rows = []

    def write(self, out_dir: Path) -> int:
        self._flush()
        table = pa.concat_tables(self.batches) if self.batches else self.schema.empty_table()
        table = table.sort_by([(key, "ascending") for key in SORT_KEYS[self.name]])
        pq.write_table(table, out_dir / f"{self.name}.parquet", compression="zstd")
        return table.num_rows


def write_tables(raw_dir: Path, out_dir: Path, kept: set[str], redirect: dict[str, str],
                 all_ids: set[str]) -> dict:
    """Second pass: one row per kept paper and per link; returns row counts and the accounting of edges."""
    hidden = read_ids(raw_dir / "cited_hidden_by_default.jsonl")
    tables = {name: TableBuilder(name) for name in SCHEMAS}
    authors: dict[str, tuple] = {}
    sources: dict[str, tuple] = {}
    topics: dict[str, tuple] = {}
    institutions: dict[str, tuple] = {}
    edges = {kind: dict.fromkeys(EDGE_COUNTERS, 0) for kind in ("target", "context")}
    written: set[str] = set()

    for record, in_corpus in iter_records(raw_dir):
        pid = short_id(record["id"])
        references = [short_id(r) for r in record.get("referenced_works") or []]
        kind = edges["target" if in_corpus else "context"]
        if pid not in kept or pid in written:
            if in_corpus and pid not in written:
                kind["raw"] += len(references)
                kind["lost_citing_removed"] += len(references)
            continue
        written.add(pid)
        abstract = reconstruct_abstract(record.get("abstract_inverted_index"))
        tables["papers"].add(
            pid, normalize_doi(record.get("doi")) or None, record["title"].strip(), abstract or None,
            len(abstract.split()), record.get("publication_year"), record.get("language"), record.get("type"),
            record.get("cited_by_count") or 0, bool(record.get("is_retracted")), len(references), in_corpus,
            pid in hidden,
        )

        # ---- citations
        kind["raw"] += len(references)
        seen: set[str] = set()
        for ref in references:
            target = redirect.get(ref, ref)
            if target not in kept:
                kind["lost_cited_removed" if ref in all_ids else "lost_cited_no_metadata"] += 1
            elif target == pid:
                kind["lost_self_loop"] += 1
            elif target in seen:
                kind["lost_repeated_after_merge"] += 1
            else:
                seen.add(target)
                kind["kept"] += 1
                kind["redirected"] += target != ref
                tables["cites"].add(pid, target, in_corpus)

        # ---- authors and institutions
        done_authors: set[str] = set()
        done_affiliations: set[tuple] = set()
        for position, authorship in enumerate(record.get("authorships") or []):
            author = authorship.get("author") or {}
            if not author.get("id"):
                continue
            aid = short_id(author["id"])
            authors.setdefault(aid, (author.get("display_name"), author.get("orcid")))
            if aid not in done_authors:
                done_authors.add(aid)
                tables["written_by"].add(pid, aid, position, authorship.get("author_position"),
                                         bool(authorship.get("is_corresponding")))
            for institution in authorship.get("institutions") or []:
                if not institution.get("id"):
                    continue
                iid = short_id(institution["id"])
                institutions.setdefault(iid, (institution.get("display_name"), institution.get("ror"),
                                              institution.get("country_code"), institution.get("type")))
                if (aid, iid) not in done_affiliations:
                    done_affiliations.add((aid, iid))
                    tables["affiliated_with"].add(pid, aid, iid)

        # ---- source
        location = record.get("primary_location") or {}
        source = location.get("source") or {}
        if source.get("id"):
            sid = short_id(source["id"])
            sources.setdefault(sid, (source.get("display_name"), source.get("type"), source.get("issn_l"),
                                     source.get("is_oa"), source.get("host_organization_name")))
            tables["published_in"].add(pid, sid, location.get("is_oa"), location.get("version"))

        # ---- topics
        done_topics: set[str] = set()
        for rank, topic in enumerate(record.get("topics") or []):
            if not topic.get("id") or short_id(topic["id"]) in done_topics:
                continue
            tid = short_id(topic["id"])
            done_topics.add(tid)
            levels = [topic.get(level) or {} for level in ("subfield", "field", "domain")]
            topics.setdefault(tid, (topic.get("display_name"),
                                    *[x for lv in levels for x in (short_id(lv["id"]) if lv.get("id") else None,
                                                                   lv.get("display_name"))]))
            tables["has_topic"].add(pid, tid, rank, topic.get("score"))

    for name, entities in (("authors", authors), ("sources", sources), ("topics", topics),
                           ("institutions", institutions)):
        for key, values in entities.items():
            tables[name].add(key, *values)
    rows = {name: builder.write(out_dir) for name, builder in tables.items()}
    return {"rows": rows, "edges": edges}


def build_tables(raw_dir: Path, out_dir: Path, min_words: int) -> dict:
    """Clean ``raw_dir`` into Parquet tables under ``out_dir``; returns the cleaning summary."""
    kept, redirect, all_ids, summary = decide(raw_dir, min_words)
    logger.info("pass 1 : %d travaux gardés, %d doublons fusionnés", len(kept), len(redirect))
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    summary.update(write_tables(raw_dir, tmp, kept, redirect, all_ids))
    summary["min_abstract_words"] = min_words
    write_json_atomic(tmp / "cleaning_summary.json", summary)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    logger.info("pass 2 : tables écrites dans %s", out_dir)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()["cleaning"]
    out_dir = (ROOT / cfg["out_dir"]).resolve()
    if (ROOT / "data" / "processed").resolve() not in out_dir.parents:
        raise SystemExit("cleaning.out_dir doit être un sous-dossier de data/processed (il est remplacé à chaque run)")
    summary = build_tables(ROOT / cfg["raw_dir"], out_dir, cfg["min_abstract_words"])
    for name, n in summary["rows"].items():
        print(f"{name:16s} {n:>10,}".replace(",", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
