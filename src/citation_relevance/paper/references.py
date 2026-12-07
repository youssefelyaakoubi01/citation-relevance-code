"""References of the article: fetched from Crossref or arXiv, never typed from memory.

paper/references.yaml declares each reference by an identifier (a DOI or an arXiv number) and by a fragment of the
title that is expected. `fetch` asks the public service for the record of this identifier and refuses it when the
title does not hold the fragment, which guards against a wrong identifier. Title, authors, venue, year and pages of
the reference list are those of the fetched record (paper/references.json); nothing else is added. The list printed
in the article follows the Vancouver style, numbered in the order of first citation, with every author listed
(the journal aimed at asks for all of them: no "et al").

What the services say after publication is read too: a retraction or a withdrawal refuses the reference, a correction
is kept in the record and printed with the entry. A record of arXiv is a preprint unless arXiv itself names where
it was published (its ``journal_ref``); a DOI of arXiv (``10.48550/arxiv.<number>``) is asked to arXiv, which
Crossref does not hold. Each entry of references.yaml also says how far the work was read (``read``: ``full``,
``abstract`` or ``name`` when it is cited for the name of a method or of a tool only) and, when it matters, which
version (``read_version``). When arXiv gives no ``journal_ref`` for a work that was published, the entry may say
where (``published``) with the record that says so (``published_source``): ``comment``, and the words must be in
the comment of the arXiv record, or ``scopus:<EID>``, and the exported record must name this source
(paper/literature/screening.csv, checked by `published_problems`).

A record may split a name wrongly (a particle put with the given name). ``authors_correction`` (``index``, ``family``,
``given``, ``source``) says how one name is split and where the right split was read; it is accepted only when it
keeps the words of the record, the authors of the record stay as fetched, and the lists print the corrected name.

    uv run python -m citation_relevance.paper.references             # fetch what is new or changed
    uv run python -m citation_relevance.paper.references --refresh   # fetch every reference again

The requests carry no personal data: an identifier and a generic client name.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("references")

CROSSREF = "https://api.crossref.org/works/{}"
ARXIV = "https://export.arxiv.org/api/query?id_list={}"
USER_AGENT = "reference-check/1.0"   # no personal contact in the requests
ATOM = {"a": "http://www.w3.org/2005/Atom"}
PAUSE = 1.0        # seconds between two requests
ARXIV_PAUSE = 3.0  # arXiv asks for three seconds between two requests
ARXIV_DOI = "10.48550/arxiv."       # DOI that DataCite registers for arXiv: Crossref does not hold them
ARXIV_FIELD = "{http://arxiv.org/schemas/atom}"
RETRIES = 3
WAIT = 10.0        # seconds before a new attempt, multiplied by the number of the attempt
BUSY = (429, 500, 502, 503, 504)
REMOVED = ("retraction", "withdrawal", "removal")   # notices that refuse a reference
READ = ("full", "abstract", "name")
Get = Callable[[str], str]


def http_get(url: str) -> str:
    """Answer of a public service; a busy or unreachable service is asked again, a missing record is not."""
    for attempt in range(1, RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as answer:
                return answer.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code not in BUSY or attempt == RETRIES:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == RETRIES:
                raise
        time.sleep(WAIT * attempt)
    raise AssertionError("unreachable")


def clean(text: str) -> str:
    """Text of a field without markup, entities or line breaks."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text or ""))).strip()


def normalise(text: str) -> str:
    """Lower-case letters and digits only: what two spellings of one title have in common."""
    return re.sub(r"[^a-z0-9]+", " ", clean(text).lower()).strip()


def first_year(date: dict[str, Any] | None) -> int | None:
    return ((date or {}).get("date-parts") or [[None]])[0][0]


def notices(message: dict[str, Any]) -> list[dict[str, str]]:
    """What Crossref says was published later about a record: corrections, retractions, expressions of concern."""
    found = []
    for item in message.get("updated-by") or []:
        parts = ((item.get("updated") or {}).get("date-parts") or [[]])[0]
        found.append({"kind": str(item.get("type") or "").lower(), "doi": str(item.get("DOI") or "").lower(),
                      "date": "-".join(f"{part:02d}" for part in parts)})
    return found


def from_crossref(doi: str, get: Get) -> dict[str, Any]:
    m = json.loads(get(CROSSREF.format(urllib.parse.quote(doi))))["message"]
    containers = [clean(name) for name in m.get("container-title") or []]
    record = {
        "source": "crossref", "doi": m["DOI"].lower(), "type": m["type"],
        "title": clean((m.get("title") or [""])[0]),
        "authors": [{"family": clean(a.get("family") or a.get("name") or ""), "given": clean(a.get("given") or "")}
                    for a in m.get("author") or []],
        # an article of a journal: the year of the printed issue when there is one (it goes with the volume);
        # anything else, and an article without a printed issue: the first date of the record
        "year": first_year(m.get("published-print") if m["type"] == "journal-article" and m.get("published-print")
                           else m.get("issued")),
        # a chapter of a book series names the series first and the book last
        "venue": containers[-1] if containers else "",
        "series": containers[0] if len(containers) > 1 else "",
        "volume": m.get("volume", ""), "issue": m.get("issue", ""),
        "pages": (m.get("page") or m.get("article-number") or "").replace("--", "-"),
        "publisher": clean(m.get("publisher") or ""),
        "notices": notices(m), "preprint": m["type"] == "posted-content",
        # the years the record holds, kept to explain a year that differs from another database
        "years": {name: first_year(m.get(field)) for name, field in
                  (("print", "published-print"), ("online", "published-online"), ("issued", "issued")) if m.get(field)},
        "preprints": sorted(str(item.get("id", "")).lower() for item in (m.get("relation") or {}).get("has-preprint") or []),
    }
    subtitle = clean((m.get("subtitle") or [""])[0])
    if subtitle and normalise(subtitle) not in normalise(record["title"]):
        record["title"] = f"{record['title']}: {subtitle}"
    return record


def from_arxiv(number: str, get: Get) -> dict[str, Any]:
    entry = ET.fromstring(get(ARXIV.format(urllib.parse.quote(number)))).find("a:entry", ATOM)
    if entry is None or entry.find("a:title", ATOM) is None:
        raise ValueError(f"arXiv has no record {number}")
    authors = []
    for author in entry.findall("a:author", ATOM):
        # arXiv gives one string per author: the last word is taken as the family name
        *given, family = clean(author.find("a:name", ATOM).text).split()
        authors.append({"family": family, "given": " ".join(given)})
    journal_ref, published_doi, comment = (clean(entry.findtext(ARXIV_FIELD + field) or "")
                                           for field in ("journal_ref", "doi", "comment"))
    version = re.search(r"v\d+$", entry.findtext("a:id", "", ATOM).strip())
    return {"source": "arxiv", "arxiv": number, "doi": f"{ARXIV_DOI}{number}", "type": "preprint",
            "title": clean(entry.find("a:title", ATOM).text), "authors": authors,
            "year": int(entry.find("a:published", ATOM).text[:4]),
            "venue": "", "series": "", "volume": "", "issue": "", "pages": "", "publisher": "",
            # where arXiv says the work was published, in the words of its record; a preprint when it says nothing
            "journal_ref": journal_ref, "published_doi": published_doi.lower(), "comment": comment,
            "version": version.group(0) if version else "", "notices": [], "preprint": not (journal_ref or published_doi)}


def check(key: str, declared: dict[str, Any], record: dict[str, Any]) -> None:
    """The record is the declared one: same identifier, expected title, authors and a year."""
    identifier = str(declared.get("doi") or declared.get("arxiv")).lower()
    if identifier not in (record.get("doi", ""), str(record.get("arxiv", "")).lower()):
        raise ValueError(f"{key}: the record is not the one of {identifier}")
    if normalise(declared["title"]) not in normalise(record["title"]):
        raise ValueError(f"{key}: expected a title with {declared['title']!r}, the record says {record['title']!r}")
    if not record["authors"] or not record["year"]:
        raise ValueError(f"{key}: the record has no author or no year")
    removed = [notice for notice in record.get("notices") or [] if notice["kind"] in REMOVED]
    if removed or normalise(record["title"]).startswith(("retracted", "withdrawn")):
        raise ValueError(f"{key}: retracted or withdrawn ({', '.join(n['kind'] + ' ' + n['doi'] for n in removed) or 'title'})")
    if declared.get("read", "name") not in READ:
        raise ValueError(f"{key}: read is one of {READ}, not {declared['read']!r}")
    check_authors_correction(key, declared.get("authors_correction"), record)
    if declared.get("published"):
        origin = str(declared.get("published_source") or "")
        if record["source"] != "arxiv" or record.get("journal_ref"):
            raise ValueError(f"{key}: published is for a record of arXiv without journal_ref")
        if origin == "comment" and normalise(declared["published"]) not in normalise(record.get("comment", "")):
            raise ValueError(f"{key}: the comment of arXiv ({record.get('comment')!r}) does not say {declared['published']!r}")
        if origin != "comment" and not origin.startswith("scopus:"):
            raise ValueError(f"{key}: published_source is 'comment' or 'scopus:<EID>'")


def check_authors_correction(key: str, correction: dict[str, Any] | None, record: dict[str, Any]) -> None:
    """A correction moves the words of one name between its two parts (a particle that the record put with the given
    name) and says where the right split was read; it never brings a word that the record does not have."""
    if not correction:
        return
    if set(correction) != {"index", "family", "given", "source"} or not str(correction["source"]).strip():
        raise ValueError(f"{key}: authors_correction has index, family, given and the source of the corrected name")
    index = correction["index"]
    if not isinstance(index, int) or not 0 <= index < len(record["authors"]):
        raise ValueError(f"{key}: authors_correction names the author {index!r}, the record has {len(record['authors'])}")
    author = record["authors"][index]
    words = sorted(normalise(f"{author['given']} {author['family']}").split())
    if sorted(normalise(f"{correction['given']} {correction['family']}").split()) != words:
        raise ValueError(f"{key}: authors_correction changes the words of the name {author['given']} {author['family']!r}")


def reading(declared: dict[str, Any]) -> dict[str, Any]:
    """How far the work was read and in which version, as references.yaml declares it, and the correction of a name
    that its author checked (kept beside the authors of the record, which are never rewritten)."""
    return {"expected_title": declared["title"], "read": declared.get("read", "name"),
            "read_version": str(declared.get("read_version") or ""), "published": str(declared.get("published") or ""),
            "published_source": str(declared.get("published_source") or ""),
            "authors_correction": dict(declared.get("authors_correction") or {})}


def published_problems(declared: dict[str, dict[str, Any]], exported: list[dict[str, str]]) -> list[str]:
    """Entries whose place of publication is taken from an exported record that does not say it."""
    sources = {row["id"]: row["source"] for row in exported}
    found = []
    for key, entry in declared.items():
        origin = str(entry.get("published_source") or "")
        if origin.startswith("scopus:") and normalise(entry["published"]) not in normalise(sources.get(origin.removeprefix("scopus:"), "")):
            found.append(f"{key}: the record {origin} does not name the source {entry['published']!r}")
    return found


def fetch(key: str, declared: dict[str, Any], get: Get = http_get) -> dict[str, Any]:
    """Record of one declared reference; an error if the service does not give the expected title."""
    if ("doi" in declared) == ("arxiv" in declared):
        raise ValueError(f"{key}: declare either a doi or an arxiv number")
    doi = str(declared.get("doi") or "").lower()
    if "arxiv" in declared or doi.startswith(ARXIV_DOI):
        record = from_arxiv(str(declared.get("arxiv") or doi.removeprefix(ARXIV_DOI)), get)
    else:
        record = from_crossref(declared["doi"], get)
    check(key, declared, record)
    return record | reading(declared) | {"fetched": datetime.now(UTC).strftime("%Y-%m-%d")}


def of_arxiv(declared: dict[str, Any]) -> bool:
    return "arxiv" in declared or str(declared.get("doi") or "").lower().startswith(ARXIV_DOI)


def verify(declared: dict[str, dict[str, Any]], known: dict[str, dict[str, Any]], get: Get = http_get,
           pause: float = PAUSE, refresh: bool = False) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Records of the declared references and keys that were refused. A known record is kept only while it still
    is the declared one; a refused or unreachable record is reported, never guessed. With ``refresh`` every record
    is asked again, and a known record that cannot be reached is kept and reported."""
    records, failed = {}, []
    for key, entry in declared.items():
        still_known = False
        if key in known:
            try:
                check(key, entry, known[key])
                still_known = True
            except (ValueError, KeyError):
                pass
        if still_known and not refresh:
            records[key] = known[key] | reading(entry)
            continue
        try:
            records[key] = fetch(key, entry, get)
            logger.info("verified %-22s %s (%s)", key, records[key]["title"][:70], records[key]["year"])
        except Exception as error:   # noqa: BLE001 - every failure is reported with its key
            failed.append(key)
            logger.error("REFUSED %s: %s", key, error)
            if still_known:
                records[key] = known[key] | reading(entry)
                logger.error("KEPT    %s: the record fetched on %s", key, known[key].get("fetched", "an earlier day"))
        time.sleep(max(pause, ARXIV_PAUSE) if pause and of_arxiv(entry) else pause)
    return records, failed


def remarks(declared: dict[str, dict[str, Any]], records: dict[str, dict[str, Any]]) -> list[str]:
    """What a reader of the list must know: later notices, a published version that arXiv names, preprints."""
    found = []
    for key, record in records.items():
        found += [f"NOTICE    {key}: {notice['kind']} {notice['doi']} ({notice['date']})" for notice in record.get("notices") or []]
        if record["source"] == "arxiv" and record.get("published_doi"):
            found.append(f"PUBLISHED {key}: arXiv names the DOI {record['published_doi']} ({record.get('journal_ref') or 'no journal_ref'})")
        if record.get("preprint") and not record.get("published"):
            found.append(f"PREPRINT  {key}: {record.get('comment') or 'no comment in the record'}")
        years = set((record.get("years") or {}).values())
        if len(years) > 1:
            found.append(f"YEARS     {key}: {record['years']} ; printed: {record['year']}")
    return found


# ---------------------------------------------------------------- printing


def tex(text: str) -> str:
    """Text of a record made safe for LaTeX."""
    text = text.replace("\\", " ")
    for char in "&%#_$":
        text = text.replace(char, "\\" + char)
    for char, written in {"{": "", "}": "", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\u00a0": " ",
                          "\u2010": "-", "\u2011": "-", "\u2212": "-", "\u2009": " ", "\u202f": " "}.items():
        text = text.replace(char, written)
    return text


def initials(given: str) -> str:
    return "".join(part[0].upper() for part in re.split(r"[\s.\-]+", given) if part)


def person(author: dict[str, str]) -> str:
    return f"{author['family']} {initials(author['given'])}".strip()


def printed_authors(record: dict[str, Any]) -> list[dict[str, str]]:
    """Authors as the article prints them: those of the record, one name split as its correction says."""
    authors = [dict(author) for author in record["authors"]]
    correction = record.get("authors_correction") or {}
    if correction:
        authors[correction["index"]] |= {"family": correction["family"], "given": correction["given"]}
    return authors


def vancouver(record: dict[str, Any]) -> str:
    """One entry of the reference list, in LaTeX."""
    names = [person(author) for author in printed_authors(record)]    # every author, however many
    title = record["title"] + ("" if record["title"][-1] in ".?!" else ".")
    year, pages = record["year"], record["pages"]
    if record["source"] == "arxiv" and (record.get("journal_ref") or record.get("published")):
        place = (record.get("journal_ref") or record["published"]).rstrip(".")       # the words of a record
        where = f"{place}. arXiv:{record['arxiv']}" + ("." if re.search(r"\d{4}", place) else f"; {year}.")
    elif record["source"] == "arxiv":
        where = f"arXiv:{record['arxiv']} [Preprint]. {year}."
    elif record["type"] == "journal-article":
        where = f"{record['venue']}. {year}"
        if record["volume"]:
            where += f";{record['volume']}" + (f"({record['issue']})" if record["issue"] else "")
        where += (f":{pages}" if pages else "") + "."
    elif record["type"] in ("book", "monograph"):
        where = f"{record['publisher']}; {year}."
    else:   # paper of a proceedings volume or chapter of a book
        where = f"In: {record['venue']}" + (f". {record['series']}" if record["series"] else "") + f"; {year}."
        where += f" p. {pages}." if pages else ""
    doi = record["doi"]
    entry = (f"{tex(', '.join(names))}. {tex(title)} {tex(where)} "
             rf"doi: \href{{https://doi.org/{doi}}}{{\nolinkurl{{{doi}}}}}")
    for notice in record.get("notices") or []:      # a correction is printed with the entry it corrects
        entry += rf". {notice['kind'].capitalize()}: doi: \href{{https://doi.org/{notice['doi']}}}{{\nolinkurl{{{notice['doi']}}}}}"
    return entry


def uncomment(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def document_texts(paper: Path, document: str, overrides: dict[str, str] | None = None) -> list[str]:
    """Texts of a document of the article (main or supplement) in the order they are printed: the sections that
    <document>.tex includes, each with the files it includes itself put in its place (a caption may cite).
    ``overrides`` gives the content of included files that are not written yet (path relative to paper/, with
    its extension). Comments are removed."""
    overrides = overrides or {}

    def included(match: re.Match) -> str:
        name = match.group(1) if match.group(1).endswith(".tex") else match.group(1) + ".tex"
        if name in overrides:
            return uncomment(overrides[name])
        return uncomment((paper / name).read_text(encoding="utf-8")) if (paper / name).is_file() else ""

    names = re.findall(r"\\input\{(sections/[^}]+)\}", uncomment((paper / f"{document}.tex").read_text(encoding="utf-8")))
    return [re.sub(r"\\input\{([^}]+)\}", included, uncomment((paper / f"{name}.tex").read_text(encoding="utf-8")))
            for name in names]


def cited_keys(texts: list[str]) -> list[str]:
    """Keys of the \\cite commands of the texts, in the order of their first use."""
    keys: list[str] = []
    for text in texts:
        for group in re.findall(r"\\cite\{([^}]+)\}", uncomment(text)):
            keys += [key.strip() for key in group.split(",")]
    return list(dict.fromkeys(keys))


def thebibliography(keys: list[str], records: dict[str, dict[str, Any]]) -> str:
    """Reference list of a document: the cited keys only, in the order given. Nothing is printed while nothing is
    cited (an empty list is an error for LaTeX)."""
    unknown = [key for key in keys if key not in records]
    if unknown:
        raise ValueError(f"cited but not verified (paper/references.json): {unknown}")
    lines = ["% Generated by citation_relevance.paper.build from paper/references.json (records fetched from Crossref or",
             "% arXiv by citation_relevance.paper.references). Do not edit: change paper/references.yaml and run both."]
    if keys:
        lines.append(rf"{{\small\begin{{thebibliography}}{{{len(keys)}}}\setlength{{\itemsep}}{{1pt}}")
        lines += [rf"\bibitem{{{key}}} {vancouver(records[key])}" for key in keys]
        lines.append(r"\end{thebibliography}}")
    return "\n".join([*lines, ""])


BIB_TYPES = {"journal-article": "article", "proceedings-article": "inproceedings", "book-chapter": "incollection",
             "book": "book", "monograph": "book", "preprint": "misc"}


def bibtex(records: dict[str, dict[str, Any]]) -> str:
    """The same records as a BibTeX file, for whoever reuses the references."""
    entries = ["% Generated by citation_relevance.paper.references from the records of Crossref and arXiv. Do not edit.\n"]
    for key, r in records.items():
        kind = BIB_TYPES.get(r["type"], "misc")
        venue = {"article": "journal", "inproceedings": "booktitle", "incollection": "booktitle"}.get(kind)
        fields = {"author": " and ".join(f"{a['family']}, {a['given']}".rstrip(", ") for a in printed_authors(r)),
                  "title": "{" + r["title"] + "}", "year": str(r["year"])}
        if venue and r["venue"]:
            fields[venue] = r["venue"]
        fields |= {name: r[name] for name in ("series", "volume", "pages", "publisher") if r[name]}
        if r["issue"]:
            fields["number"] = r["issue"]
        if r["source"] == "arxiv":
            fields |= {"eprint": r["arxiv"], "archiveprefix": "arXiv"}
        fields["doi"] = r["doi"]
        body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields.items())
        entries.append(f"@{kind}{{{key},\n{body}\n}}\n")
    return "\n".join(entries)


def load_records(paper: Path) -> dict[str, dict[str, Any]]:
    stored = paper / "references.json"
    return json.loads(stored.read_text(encoding="utf-8")) if stored.is_file() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the references of the article against Crossref and arXiv.")
    parser.add_argument("--refresh", action="store_true", help="fetch every reference again")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    paper = ROOT / load_config()["paper"]["dir"]
    declared = yaml.safe_load((paper / "references.yaml").read_text(encoding="utf-8")) or {}
    records, failed = verify(declared, load_records(paper), refresh=args.refresh)
    (paper / "references.json").write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (paper / "references.bib").write_text(bibtex(records), encoding="utf-8")
    for remark in remarks(declared, records):
        print(remark)
    print(f"references: {len(records)} verified of {len(declared)} declared ; refused: {', '.join(failed) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
