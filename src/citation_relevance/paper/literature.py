"""Literature search of the article (phase R4): inventory, candidates and screening of the exported records.

The raw material is a set of Scopus exports (one CSV file per query, under ``paper.literature.raw``, ignored by
git) and a list of identifiers given by the author (``paper.literature.candidates``). The content of the exports
is data: it is counted, printed for reading and never interpreted. Only derived files are written under
``paper.literature.dir``:

    inventory.json, inventory.md   records per file, duplicates between files, records without a DOI, years
    candidates.json                records of the given identifiers, fetched from Crossref or arXiv
    screening.csv                  one row per record: decision, class and reason (written by the person who screens)
    detection_studies.csv          every record of query A classified as detection, with method and origin of anomalies

    python -I -m citation_relevance.paper.literature all               # candidates, inventory, then batches
    python -I -m citation_relevance.paper.literature batches           # reading files only, under the raw folder
    python -I -m citation_relevance.paper.literature screening <decisions.tsv> ... [--detection <file.tsv>]
    python -I -m citation_relevance.paper.literature check

The decisions of the screening are taken by reading titles and abstracts; this module only joins them to the
records and checks that every record has one. The requests of ``candidates`` carry an identifier and a generic
client name, nothing else.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from citation_relevance.paper import references
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("literature")

DECISIONS = ("retenu", "contexte", "écarté")
CLASSES = ("détection", "contexte bibliométrique", "hors sujet")   # query A only
DETECTION = CLASSES[0]
CANDIDATES = "candidats"       # name of the list of given identifiers, next to the queries
ARXIV_DOI = references.ARXIV_DOI
ARXIV_PAUSE = references.ARXIV_PAUSE
SCREENING_COLUMNS = ["query", "id", "doi", "year", "title", "source", "type", "decision", "class", "reason",
                     "duplicate_of", "retracted"]
DETECTION_COLUMNS = ["query", "id", "doi", "year", "authors", "title", "source", "decision", "reason", "method",
                     "anomalies", "validation"]


def settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    return (config or load_config())["paper"]["literature"]


def read_export(path: Path, query: str) -> list[dict[str, str]]:
    """Records of one exported file, with the fields this module uses."""
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{"query": query, "id": row["EID"].strip(), "doi": row["DOI"].strip().lower(),
             "year": row["Year"].strip(), "title": references.clean(row["Title"]),
             "authors": references.clean(row["Authors"]), "source": references.clean(row["Source title"]),
             "type": row["Document Type"].strip(), "stage": row["Publication Stage"].strip(),
             "open_access": row["Open Access"].strip(), "abstract": references.clean(row["Abstract"]),
             "keywords": references.clean(row["Author Keywords"]),
             "retracted": "oui" if is_retracted(row["Title"], row["Document Type"]) else ""} for row in rows]


def is_retracted(title: str, kind: str) -> bool:
    """A record that the export itself marks as retracted or as a notice of retraction."""
    title, kind = title.strip().lower(), kind.strip().lower()
    # a title that only speaks of retracted papers is not a retracted record
    return title.startswith(("retracted article", "retracted:", "retracted chapter", "withdrawn")) or kind == "retracted"


def load_exports(config: dict[str, Any] | None = None) -> dict[str, list[dict[str, str]]]:
    """Records of every query, in the order of the exports."""
    conf = settings(config)
    exports = {}
    for query, spec in conf["queries"].items():
        files = sorted((ROOT / conf["raw"]).glob(spec["file"] + "*.csv"))
        if len(files) != 1:
            raise FileNotFoundError(f"query {query}: {len(files)} file(s) named {spec['file']}*.csv in {conf['raw']}")
        exports[query] = read_export(files[0], query)
    return exports


def identity(record: dict[str, str]) -> str:
    """What two records of one work share: the DOI, else the normalised title with the year."""
    return record["doi"] or f"{references.normalise(record['title'])}|{record['year']}"


def duplicates(groups: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    """Works present more than once, within a list or between two lists."""
    seen: dict[str, list[dict[str, str]]] = {}
    for records in groups.values():
        for record in records:
            seen.setdefault(identity(record), []).append(record)
    return [{"identity": key, "title": found[0]["title"], "records": [{"query": r["query"], "id": r["id"]} for r in found]}
            for key, found in seen.items() if len(found) > 1]


def inventory(groups: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Counts of the records: per list, without a DOI, per year, marked as retracted, and the duplicates."""
    lists = {}
    for name, records in groups.items():
        years = Counter(record["year"] or "sans année" for record in records)
        lists[name] = {"records": len(records), "without_doi": sum(not r["doi"] for r in records),
                       "without_abstract": sum(len(r["abstract"]) < 50 for r in records),
                       "marked_retracted": [r["id"] for r in records if r["retracted"]],
                       "years": dict(sorted(years.items())),
                       "types": dict(Counter(r["type"] for r in records).most_common())}
    found = duplicates(groups)
    pairs = Counter()
    for work in found:
        names = sorted({r["query"] for r in work["records"]})
        pairs["+".join(names) if len(names) > 1 else f"{names[0]} (dans la liste)"] += 1
    return {"lists": lists, "duplicates": found, "duplicates_by_lists": dict(sorted(pairs.items())),
            "total_records": sum(len(r) for r in groups.values()),
            "distinct_works": len({identity(r) for records in groups.values() for r in records})}


def inventory_markdown(found: dict[str, Any], config: dict[str, Any]) -> str:
    """The inventory as a short report, every number read in ``found``."""
    conf = settings(config)
    topics = {name: spec["topic"] for name, spec in conf["queries"].items()} | {CANDIDATES: "identifiants donnés par l'auteur"}
    years = sorted({year for entry in found["lists"].values() for year in entry["years"]})
    lines = ["# Recherche bibliographique : inventaire", "",
             "Écrit par `citation_relevance.paper.literature` à partir des exports Scopus (`" + conf["raw"] + "`, non suivis"
             " par git) et de `candidates.json`. L'attribution des fichiers aux requêtes est celle de `configs/config.yaml`, confirmée par l'auteur le 2026-12-02.", "",
             "| Liste | Sujet | Notices | Sans DOI | Marquées rétractées |", "|---|---|---:|---:|---:|"]
    for name, entry in found["lists"].items():
        lines.append(f"| {name} | {topics.get(name, '')} | {entry['records']} | {entry['without_doi']} | "
                     f"{len(entry['marked_retracted'])} |")
    lines += ["", f"Total : {found['total_records']} notices, {found['distinct_works']} travaux distincts.", "",
              "## Doublons", ""]
    if found["duplicates"]:
        lines += ["| Listes | Travaux en double |", "|---|---:|"]
        lines += [f"| {names} | {count} |" for names, count in found["duplicates_by_lists"].items()]
        lines += ["", "| Titre | Notices |", "|---|---|"]
        lines += [f"| {work['title'][:110]} | {', '.join(r['query'] + ':' + r['id'] for r in work['records'])} |"
                  for work in found["duplicates"]]
    else:
        lines.append("Aucun travail n'apparaît deux fois.")
    lines += ["", "## Répartition par année", "", "| Année | " + " | ".join(found["lists"]) + " |",
              "|---|" + "---:|" * len(found["lists"])]
    lines += [f"| {year} | " + " | ".join(str(entry["years"].get(year, 0)) for entry in found["lists"].values()) + " |"
              for year in years]
    return "\n".join([*lines, ""])


# ---------------------------------------------------------------- candidates given by the author


def candidate(identifier: str, get: references.Get = references.http_get) -> dict[str, Any]:
    """Record of one given identifier, with its abstract and what the service says of later notices."""
    identifier = identifier.lower()
    if identifier.startswith(ARXIV_DOI):      # a DOI of DataCite: the record is the one of arXiv
        number = identifier.removeprefix(ARXIV_DOI)
        answer = get(references.ARXIV.format(urllib.parse.quote(number)))
        record = references.from_arxiv(number, lambda _: answer)
        entry = ET.fromstring(answer).find("a:entry", references.ATOM)
        extra = {field: references.clean(entry.findtext(f"{{http://arxiv.org/schemas/atom}}{field}") or "")
                 for field in ("journal_ref", "doi", "comment")}
        return record | {"abstract": references.clean(entry.findtext("a:summary", "", references.ATOM)), "arxiv_fields": extra}
    answer = get(references.CROSSREF.format(urllib.parse.quote(identifier)))
    record = references.from_crossref(identifier, lambda _: answer)
    message = json.loads(answer)["message"]
    notices = {field: message[field] for field in ("update-to", "updated-by", "relation", "subtype") if message.get(field)}
    return record | {"abstract": references.clean(message.get("abstract") or ""), "notices": notices,
                     "licenses": sorted({item.get("URL", "") for item in message.get("license") or []})}


def fetch_candidates(identifiers: list[str], known: dict[str, Any], get: references.Get = references.http_get,
                     pause: float = references.PAUSE) -> dict[str, Any]:
    """Records of the identifiers; one that does not answer is kept with its error, never guessed."""
    records = {}
    for identifier in identifiers:
        identifier = identifier.lower()
        if identifier in known and "error" not in known[identifier]:
            records[identifier] = known[identifier]
            continue
        try:
            records[identifier] = candidate(identifier, get)
            logger.info("found   %-34s %s (%s)", identifier, records[identifier]["title"][:60], records[identifier]["year"])
        except Exception as error:   # noqa: BLE001 - every failure is reported with its identifier
            records[identifier] = {"error": f"{type(error).__name__}: {error}"}
            logger.error("FAILED  %s: %s", identifier, records[identifier]["error"])
        time.sleep(ARXIV_PAUSE if identifier.startswith(ARXIV_DOI) else pause)
    return records


def candidate_rows(records: dict[str, Any]) -> list[dict[str, str]]:
    """The fetched candidates in the form of exported records."""
    rows = []
    for identifier, record in records.items():
        if "error" in record:
            rows.append({"query": CANDIDATES, "id": identifier, "doi": identifier, "year": "", "title": "", "authors": "",
                         "source": "", "type": "non trouvé", "abstract": "", "retracted": "", "keywords": "",
                         "open_access": "", "stage": ""})
            continue
        authors = "; ".join(references.person(author) for author in record["authors"])
        rows.append({"query": CANDIDATES, "id": identifier, "doi": identifier, "year": str(record["year"]),
                     "title": record["title"], "authors": authors, "source": record["venue"] or record["source"],
                     "type": record["type"], "abstract": record.get("abstract", ""), "keywords": "", "stage": "",
                     "open_access": "", "retracted": "oui" if is_retracted(record["title"], "") else ""})
    return rows


def load_groups(config: dict[str, Any] | None = None) -> dict[str, list[dict[str, str]]]:
    """The exported records and, when they are fetched, the candidates."""
    conf = settings(config)
    groups = load_exports(config)
    stored = ROOT / conf["dir"] / "candidates.json"
    if stored.is_file():
        groups[CANDIDATES] = candidate_rows(json.loads(stored.read_text(encoding="utf-8")))
    return groups


# ---------------------------------------------------------------- reading and screening


def reading_text(records: list[dict[str, str]], first: int) -> str:
    """Titles and abstracts of a batch of records, for the person who screens."""
    blocks = []
    for number, r in enumerate(records, start=first):
        blocks.append(f"### {number}. {r['id']} | {r['year']} | {r['type']} | {r['source']} | doi: {r['doi'] or '-'}"
                      f" | OA: {r['open_access'] or '-'}\nTITLE: {r['title']}\nAUTHORS: {r['authors']}\n"
                      f"ABSTRACT: {r['abstract'] or '(none)'}\nKEYWORDS: {r['keywords'] or '-'}\n")
    return "\n".join(blocks)


def write_batches(groups: dict[str, list[dict[str, str]]], folder: Path, size: int) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, records in groups.items():
        for start in range(0, len(records), size):
            path = folder / f"{name}_{start // size + 1:02d}.txt"
            path.write_text(reading_text(records[start:start + size], start + 1), encoding="utf-8")
            written.append(path)
    return written


def read_decisions(paths: list[Path], columns: list[str]) -> dict[str, dict[str, str]]:
    """Rows of tab-separated files without a header: an identifier, then ``columns``."""
    rows: dict[str, dict[str, str]] = {}
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip() or line.startswith("#"):
                continue
            cells = [cell.strip() for cell in line.split("\t")]
            if len(cells) != len(columns) + 1:
                raise ValueError(f"{path.name}:{number}: {len(cells)} cells for {len(columns) + 1}")
            if cells[0] in rows:
                raise ValueError(f"{path.name}:{number}: {cells[0]} is decided twice")
            rows[cells[0]] = dict(zip(columns, cells[1:], strict=True))
    return rows


def screening_rows(groups: dict[str, list[dict[str, str]]], decisions: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    """One row per record with its decision. A record already met under the same DOI or title names it. A record
    that two lists hold under the same identifier is decided once per list: ``<list>:<identifier>`` comes first."""
    first: dict[str, str] = {}
    rows = []
    for records in groups.values():
        for r in records:
            decided = decisions.get(f"{r['query']}:{r['id']}") or decisions.get(r["id"], {})
            here = f"{r['query']}:{r['id']}"
            original = first.setdefault(identity(r), here)
            rows.append({"query": r["query"], "id": r["id"], "doi": r["doi"], "year": r["year"], "title": r["title"],
                         "source": r["source"], "type": r["type"], "decision": decided.get("decision", ""),
                         "class": decided.get("class", ""), "reason": decided.get("reason", ""),
                         "duplicate_of": "" if original == here else original, "retracted": r["retracted"]})
    return rows


def screening_problems(rows: list[dict[str, str]], groups: dict[str, list[dict[str, str]]] | None = None) -> list[str]:
    """What is wrong in a screening: a record without a decision, an unknown value, a missing reason or class."""
    problems = []
    for row in rows:
        where = f"{row['query']}:{row['id']}"
        if row["decision"] not in DECISIONS:
            problems.append(f"{where}: decision {row['decision']!r} is not one of {DECISIONS}")
        if not row["reason"]:
            problems.append(f"{where}: no reason")
        if row["query"] == "A" and row["class"] not in CLASSES:
            problems.append(f"{where}: class {row['class']!r} is not one of {CLASSES}")
        if row["query"] != "A" and row["class"] not in ("", *CLASSES):
            problems.append(f"{where}: unknown class {row['class']!r}")
    if groups is not None:
        expected = [r["id"] for records in groups.values() for r in records]
        found = [row["id"] for row in rows]
        if sorted(expected) != sorted(found):
            missing, extra = set(expected) - set(found), set(found) - set(expected)
            problems.append(f"records without a row: {sorted(missing)[:5]} ; rows without a record: {sorted(extra)[:5]}")
    return problems


def detection_rows(groups: dict[str, list[dict[str, str]]], rows: list[dict[str, str]],
                   described: dict[str, dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    """Every record classified as detection, retained or not, with the method and the origin of the anomalies as
    its abstract states them. A record of this class without a description is a problem."""
    records = {r["id"]: r for group in groups.values() for r in group}
    found, problems = [], []
    for row in rows:
        if row["class"] != DETECTION:
            continue
        description = described.get(row["id"])
        if description is None or not all(description.values()):
            problems.append(f"{row['query']}:{row['id']}: detection record without method, anomalies or validation")
            description = {"method": "", "anomalies": "", "validation": ""}
        found.append({"query": row["query"], "id": row["id"], "doi": row["doi"], "year": row["year"],
                      "authors": records[row["id"]]["authors"], "title": row["title"], "source": row["source"],
                      "decision": row["decision"], "reason": row["reason"], **description})
    problems += [f"{key}: described but not classified as detection" for key in described
                 if key not in {row["id"] for row in found}]
    return found, problems


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def screening_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Counts of the decisions, per list, and of the classes of query A."""
    lists: dict[str, Counter] = {}
    for row in rows:
        lists.setdefault(row["query"], Counter())[row["decision"]] += 1
    classes = Counter(row["class"] for row in rows if row["query"] == "A")
    return {"decisions": {name: dict(count) for name, count in lists.items()}, "classes_of_A": dict(classes),
            "detection_records": sum(row["class"] == DETECTION for row in rows)}


# ---------------------------------------------------------------- facts taken from the works that were read

FACT_NAME = re.compile(r"Lit[A-Za-z]+")
FACTS_HEADER = ("% Written by citation_relevance.paper.build from paper/literature/facts.yaml: numbers stated by the works that\n"
                "% the article cites, each with the place of the text where it was read (paper/literature/notes/<key>.md).\n"
                "% Do not edit.\n")


def load_facts(path: Path) -> dict[str, dict[str, str]]:
    """Facts of the literature: macro name -> {value, key, where}. An absent file holds no fact."""
    if not path.is_file():
        return {}
    return {name: {field: str(value) for field, value in (fact or {}).items()}
            for name, fact in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items()}


def digits(text: str) -> str:
    """A text whose numbers are written without a separator of thousands, to compare two spellings of a number."""
    return re.sub(r"(?<=\d)(?:\\,|[,\u2009\u202f\u00a0 ])(?=\d{3}\b)", "", text)


def note_path(notes: Path, key: str) -> Path:
    return notes / f"{key}.md"


def fact_problems(facts: dict[str, dict[str, str]], records: dict[str, Any], notes: Path) -> list[str]:
    """A fact needs a letters-only name, a verified reference read in full, a place, and a note that holds it."""
    found = []
    for name, fact in facts.items():
        if not FACT_NAME.fullmatch(name):
            found.append(f"fact {name}: the name is Lit followed by letters")
        missing = [field for field in ("value", "key", "where") if not fact.get(field)]
        if missing:
            found.append(f"fact {name}: no {', '.join(missing)}")
            continue
        record = records.get(fact["key"])
        if record is None:
            found.append(f"fact {name}: {fact['key']} is not a verified reference")
        elif record.get("read") != "full":
            found.append(f"fact {name}: {fact['key']} was not read in full (read: {record.get('read')})")
        note = note_path(notes, fact["key"])
        if not note.is_file():
            found.append(f"fact {name}: no reading note {note.name}")
        elif digits(fact["value"]) not in digits(note.read_text(encoding="utf-8")):
            found.append(f"fact {name}: the note {note.name} does not hold the value {fact['value']}")
    return found


def note_problems(records: dict[str, Any], cited: list[str], notes: Path) -> list[str]:
    """A cited work that was read (in full or its abstract) has a note that says what was read."""
    return [f"{key}: read {records[key].get('read')} but no reading note {note_path(notes, key).name}"
            for key in cited if key in records and records[key].get("read") in ("full", "abstract")
            and not note_path(notes, key).is_file()]


def render_facts(facts: dict[str, dict[str, str]]) -> str:
    return FACTS_HEADER + "".join(rf"\newcommand{{\{name}}}{{{fact['value']}}}% {fact['key']}: {fact['where']}" + "\n"
                                  for name, fact in facts.items())


def substitute(text: str, facts: dict[str, dict[str, str]]) -> str:
    """A text whose ``{LitName}`` marks are replaced by the facts; an unknown mark is an error."""
    def value(match: re.Match) -> str:
        if match.group(1) not in facts:
            raise ValueError(f"unknown fact {match.group(1)}")
        return facts[match.group(1)]["value"]
    return re.sub(r"\{(Lit[A-Za-z]+)\}", value, text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory and screening of the literature search of the article.")
    parser.add_argument("step", choices=["all", "inventory", "candidates", "batches", "screening", "check"],
                        help="all: candidates, inventory, then batches")
    parser.add_argument("decisions", nargs="*", type=Path, help="screening: files of decisions (id, decision, class, reason)")
    parser.add_argument("--detection", nargs="*", type=Path, default=[],
                        help="screening: files describing the detection records (id, method, anomalies, validation)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = load_config()
    conf = settings(config)
    folder = ROOT / conf["dir"]
    folder.mkdir(parents=True, exist_ok=True)

    failed: list[str] = []
    if args.step in ("all", "candidates"):
        stored = folder / "candidates.json"
        known = json.loads(stored.read_text(encoding="utf-8")) if stored.is_file() else {}
        records = fetch_candidates(conf["candidates"], known)
        stored.write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        failed = [identifier for identifier, record in records.items() if "error" in record]
        print(f"candidates: {len(records) - len(failed)} found of {len(records)} ; not found: {', '.join(failed) or 'none'}")
        if args.step == "candidates":
            return 1 if failed else 0

    groups = load_groups(config)
    if args.step in ("all", "inventory"):
        found = inventory(groups)
        (folder / "inventory.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (folder / "inventory.md").write_text(inventory_markdown(found, config), encoding="utf-8")
        print(f"inventory: {found['total_records']} records, {found['distinct_works']} distinct works, "
              f"{len(found['duplicates'])} works more than once")
    if args.step in ("all", "batches"):
        written = write_batches(groups, ROOT / conf["raw"] / "batches", conf["batch_size"])
        print(f"batches: {len(written)} reading files in {conf['raw']}/batches")
    if args.step in ("all", "inventory", "batches"):
        return 1 if failed else 0
    if args.step == "screening":
        rows = screening_rows(groups, read_decisions(args.decisions, ["decision", "class", "reason"]))
        described = read_decisions(args.detection, ["method", "anomalies", "validation"])
        detection, problems = detection_rows(groups, rows, described)
        problems = screening_problems(rows, groups) + problems
        write_csv(folder / "screening.csv", SCREENING_COLUMNS, rows)
        write_csv(folder / "detection_studies.csv", DETECTION_COLUMNS, detection)
    else:   # check: the tracked files against the exports
        rows = read_csv(folder / "screening.csv")
        detection = read_csv(folder / "detection_studies.csv")
        problems = screening_problems(rows, groups)
        if sorted(row["id"] for row in rows if row["class"] == DETECTION) != sorted(row["id"] for row in detection):
            problems.append("detection_studies.csv does not hold exactly the detection records of screening.csv")
    summary = screening_summary(rows)
    (folder / "screening_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for problem in problems[:40]:
        logger.error("PROBLEM %s", problem)
    print(f"screening: {len(rows)} rows, {summary['detection_records']} detection records, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
