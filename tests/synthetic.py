"""A small synthetic world shared by the tests: tables in the format of ``data/processed/pilot``."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from citation_relevance.data.clean import SCHEMAS


def write(tables, name, frame):
    for column in SCHEMAS[name].names:
        if column not in frame:
            frame[column] = None
    pq.write_table(pa.Table.from_pandas(frame[SCHEMAS[name].names], schema=SCHEMAS[name], preserve_index=False),
                   tables / f"{name}.parquet")


def make_tables(tables, seed=0, n_corpus=120, n_cited=2500):
    """A small world: 3 subfields, 8 topics, 6 sources, corpus articles in subfield 1702 over 2017-2026."""
    rng = np.random.default_rng(seed)
    tables.mkdir(parents=True)
    topic_subfield = {"T1": "1702", "T2": "1702", "T3": "1702", "T4": "1702", "T5": "1707", "T6": "1707",
                      "T7": "2600", "T8": "2600"}
    words = lambda n: " ".join(["mot"] * n)
    rows, topics, sources, written, cites = [], [], [], [], []

    def add(pid, year, in_corpus, topic, source, authors, n_words, cited_by, title=None, retracted=False):
        rows.append({"paper_id": pid, "title": title or f"Paper {pid}", "abstract": words(n_words) or None,
                     "abstract_n_words": n_words, "publication_year": year, "language": "en" if rng.random() > .1 else "fr",
                     "type": "article" if rng.random() > .2 else "book", "cited_by_count": int(cited_by),
                     "is_retracted": retracted, "n_references_raw": 0, "in_corpus": in_corpus,
                     "hidden_by_default": False})
        if topic:
            topics.append({"paper_id": pid, "topic_id": topic, "rank": 0, "score": 0.9})
        if source:
            sources.append({"paper_id": pid, "source_id": source})
        written.extend({"paper_id": pid, "author_id": a, "position": i} for i, a in enumerate(dict.fromkeys(authors)))

    for i in range(n_corpus):
        add(f"W{1000 + i}", 2017 + i % 10, True, f"T{1 + rng.integers(4)}", f"S{1 + rng.integers(6)}" if i % 9 else None,
            [f"A{1 + rng.integers(80)}" for _ in range(3)], 60, rng.integers(0, 50))
    for j in range(n_cited):
        add(f"W{5000 + j}", None if rng.random() < .03 else int(rng.integers(2005, 2027)), False,
            None if rng.random() < .02 else f"T{1 + rng.integers(8)}", f"S{1 + rng.integers(6)}" if rng.random() > .1 else None,
            [f"A{1 + rng.integers(400)}" for _ in range(rng.integers(0, 4))], 0 if rng.random() < .25 else 80,
            np.exp(rng.normal(3, 2)), retracted=rng.random() < .01)
    # two versions of the same work (same title, shared author, other year) and a same-title work by someone else
    add("W9001", 2010, False, "T1", "S1", ["A1", "A500"], 80, 40, title="A study of things")
    add("W9002", 2011, False, "T1", "S2", ["A500"], 80, 60, title="A Study of Things")
    add("W9003", 2011, False, "T1", "S2", ["A501"], 80, 60, title="A study of things")

    cited_ids = [r["paper_id"] for r in rows if not r["in_corpus"]]
    for i in range(n_corpus):
        citing = f"W{1000 + i}"
        refs = set(rng.choice(cited_ids, size=int(rng.integers(8, 45)), replace=False).tolist())
        refs |= {f"W{1000 + k}" for k in rng.integers(0, n_corpus, 3) if k != i}
        if i == 0:
            refs.add("W9001")
        cites.extend({"citing_id": citing, "cited_id": r, "citing_in_corpus": True} for r in sorted(refs))
    for pid in cited_ids:
        for r in set(rng.choice(cited_ids, size=int(rng.integers(0, 12)), replace=False).tolist()) - {pid}:
            cites.append({"citing_id": pid, "cited_id": r, "citing_in_corpus": False})

    write(tables, "papers", pd.DataFrame(rows))
    write(tables, "has_topic", pd.DataFrame(topics))
    write(tables, "topics", pd.DataFrame({"topic_id": list(topic_subfield), "subfield_id": list(topic_subfield.values()),
                                          "field_id": ["17" if s != "2600" else "26" for s in topic_subfield.values()]}))
    write(tables, "published_in", pd.DataFrame(sources))
    write(tables, "written_by", pd.DataFrame(written))
    written_frame = pd.DataFrame(written)
    author_ids = sorted(written_frame.author_id.unique())
    write(tables, "authors", pd.DataFrame({"author_id": author_ids, "display_name": [f"Author {a}" for a in author_ids]}))
    source_ids = sorted({s["source_id"] for s in sources})
    write(tables, "sources", pd.DataFrame({"source_id": source_ids, "display_name": source_ids,
                                           "type": ["journal" if i % 2 else "conference" for i in range(len(source_ids))]}))
    institutions = [f"I{i}" for i in range(1, 31)]
    write(tables, "institutions", pd.DataFrame({"institution_id": institutions, "display_name": institutions,
                                                "country_code": ["MA" if i % 3 else "FR" for i in range(30)],
                                                "type": "education"}))
    # each authorship is affiliated with zero to two institutions
    affiliations = [{"paper_id": row.paper_id, "author_id": row.author_id, "institution_id": inst}
                    for row in written_frame.itertuples()
                    for inst in set(rng.choice(institutions, size=int(rng.integers(0, 3)), replace=False).tolist())]
    write(tables, "affiliated_with", pd.DataFrame(affiliations))
    write(tables, "cites", pd.DataFrame(cites))
