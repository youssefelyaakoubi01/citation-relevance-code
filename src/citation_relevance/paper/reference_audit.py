"""Audit of the references of the article (phase R13): are they valid, and does each one support what cites it?

Nothing of the article is changed: neither its sources, nor paper/references.yaml, nor paper/references.json. Three
steps, each writing under ``paper.audit.dir``:

    inventory   call_sites.csv: one row per citation call and per key (file, line, sentence with the macros replaced
                by the values they print), per row of the table of related studies, and per number taken from a cited
                work (paper/literature/facts.yaml)
    refetch     records_diff.json: every declared reference asked again to Crossref or to arXiv and compared, field by
                field, with the stored record; the stored record is not rewritten
    report      reports/13_references_audit.md, from the two files above and from the judgments of the audit:
                validity.csv (one row per reference), support.csv (one row per row of call_sites.csv) and, when it
                exists, remarks.csv (what concerns no single call). A reference or a call without a judgment, and a
                verdict outside the lists of the configuration, are refused.

The judgments are made by reading (records of the services, texts of the cited works); the report only counts and
prints them. Like the reading notes, the files of the audit may quote a cited work: short excerpts only.

    uv run python -m citation_relevance.paper.reference_audit inventory
    uv run python -m citation_relevance.paper.reference_audit refetch
    uv run python -m citation_relevance.paper.reference_audit report
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from citation_relevance.paper import lint, literature, references
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("reference_audit")

CALL_COLUMNS = ["id", "kind", "key", "file", "line", "text"]
VALIDITY_COLUMNS = ["key", "verdict", "records", "scite", "consensus", "published_version", "printed_entry", "finding",
                    "proposal"]
SUPPORT_COLUMNS = ["id", "key", "role", "verdict", "evidence", "finding", "proposal"]
REMARK_COLUMNS = ["topic", "remark", "proposal"]
IGNORED = ("fetched",)            # fields of a record that change at every fetch
CITE = re.compile(r"\\cite\{([^}]+)\}")
# a sentence ends with a full stop followed by a space and a capital or a command, or with an empty line
BOUNDARY = re.compile(r"(?<=[.?!])\s+(?=[A-Z\\])|\n\s*\n")


def sentence(text: str, start: int, end: int) -> str:
    """The sentence of ``text`` that holds the span, between two sentence boundaries."""
    before = [match.end() for match in BOUNDARY.finditer(text, 0, start)]
    after = BOUNDARY.search(text, end)
    return text[before[-1] if before else 0:after.start() if after else len(text)]


def plain(text: str, macros: dict[str, str]) -> str:
    """A sentence as it prints: citation keys between brackets, macros replaced by their values, one line."""
    text = CITE.sub(lambda match: " [" + ", ".join(key.strip() for key in match.group(1).split(",")) + "]", text)
    text = re.sub(r"\\(?:emph|textbf|textit|texttt)\{([^{}]*)\}", r"\1", text)
    return re.sub(r"\s+([,.;:)])", r"\1", " ".join(lint.expanded(text, macros).split()))


def section_files(paper: Path, document: str = "main") -> list[Path]:
    names = re.findall(r"\\input\{(sections/[^}]+)\}", references.uncomment((paper / f"{document}.tex").read_text(encoding="utf-8")))
    return [paper / f"{name.removesuffix('.tex')}.tex" for name in names]


def cite_calls(path: Path, macros: dict[str, str]) -> list[dict[str, str]]:
    """Citation calls of one source file: one row per call and per key, with the line and the whole sentence."""
    text = "\n".join(references.uncomment(line) for line in path.read_text(encoding="utf-8").splitlines())
    rows = []
    for match in CITE.finditer(text):
        row = {"file": path.name, "line": str(text.count("\n", 0, match.start()) + 1),
               "text": plain(sentence(text, match.start(), match.end()), macros)}
        rows += [row | {"kind": "text", "key": key.strip()} for key in match.group(1).split(",")]
    return rows


def table_calls(studies_file: Path, facts: dict[str, dict[str, str]], macros: dict[str, str]) -> list[dict[str, str]]:
    """Rows of the table of related studies (every cell of a study) and the keys that its caption cites."""
    if not studies_file.is_file():
        return []
    table = yaml.safe_load(studies_file.read_text(encoding="utf-8")) or {}
    caption = str(table.get("caption") or "")
    rows = [{"kind": "caption", "key": key.strip(), "file": studies_file.name, "line": "", "text": plain(caption, macros)}
            for group in CITE.findall(caption) for key in group.split(",")]
    for key, cells in (table.get("studies") or {}).items():
        text = " | ".join(f"{name}: {literature.substitute(str(value), facts)}" for name, value in cells.items())
        rows.append({"kind": "table", "key": key, "file": studies_file.name, "line": "", "text": plain(text, macros)})
    return rows


def fact_calls(facts: dict[str, dict[str, str]], macros: dict[str, str]) -> list[dict[str, str]]:
    return [{"kind": "fact", "key": fact["key"], "file": "facts.yaml", "line": "",
             "text": f"{name} = {plain(fact['value'], macros)} ({fact['where']})"} for name, fact in facts.items()]


def call_sites(paper: Path, folder: Path) -> list[dict[str, str]]:
    """Everything the article says with a reference: calls of the text, table of related studies, numbers taken."""
    generated = paper / "generated"
    macros = lint.macro_values("".join((generated / name).read_text(encoding="utf-8")
                                       for name in ("numbers.tex", "literature.tex") if (generated / name).is_file()))
    facts = literature.load_facts(folder / "facts.yaml")
    rows = [row for path in section_files(paper) for row in cite_calls(path, macros)]
    rows += table_calls(paper / "related_studies.yaml", facts, macros) + fact_calls(facts, macros)
    prefixes = {"text": "C", "caption": "T", "table": "T", "fact": "F"}
    seen: Counter[str] = Counter()
    for row in rows:
        prefix = prefixes[row["kind"]]
        seen[prefix] += 1
        row["id"] = f"{prefix}{seen[prefix]:02d}"
    return rows


def differences(stored: dict[str, Any], fetched: dict[str, Any]) -> dict[str, list[Any]]:
    """Fields whose value differs between the stored record and the one fetched now."""
    return {name: [stored.get(name), fetched.get(name)] for name in sorted(set(stored) | set(fetched))
            if name not in IGNORED and stored.get(name) != fetched.get(name)}


def refetch(declared: dict[str, dict[str, Any]], stored: dict[str, dict[str, Any]], get: references.Get = references.http_get,
            pause: float = references.PAUSE) -> dict[str, Any]:
    """Every declared reference asked again, compared with its stored record. Nothing is written by this function."""
    fetched, failed = references.verify(declared, {}, get, pause, refresh=True)
    entries = {}
    for key in declared:
        if key in failed or key not in fetched:
            entries[key] = {"status": "not fetched"}
        elif key not in stored:
            entries[key] = {"status": "not stored"}
        else:
            changes = differences(stored[key], fetched[key])
            entries[key] = {"status": "changed" if changes else "same", "changes": changes}
    return {"date": datetime.now(UTC).strftime("%Y-%m-%d"), "declared": len(declared), "fetched": len(fetched),
            "failed": failed, "records": entries, "remarks": references.remarks(declared, fetched)}


def judgment_problems(calls: list[dict[str, str]], keys: list[str], validity: list[dict[str, str]],
                      support: list[dict[str, str]], settings: dict[str, Any]) -> list[str]:
    """One judgment of validity per cited reference and one of support per call, with a verdict of the lists."""
    found = []
    judged = Counter(row["key"] for row in validity)
    found += [f"validity: {key} has {judged[key]} rows, one is expected" for key in keys if judged[key] != 1]
    found += [f"validity: {key} is not a cited reference" for key in judged if key not in keys]
    found += [f"validity: {row['key']}: verdict {row['verdict']!r} is not in the list" for row in validity
              if row["verdict"] not in settings["validity_verdicts"]]
    expected = {row["id"]: row["key"] for row in calls}
    given = Counter(row["id"] for row in support)
    found += [f"support: {name} has {given[name]} rows, one is expected" for name in expected if given[name] != 1]
    for row in support:
        if row["id"] not in expected:
            found.append(f"support: {row['id']} is not a call of call_sites.csv")
        elif row["key"] != expected[row["id"]]:
            found.append(f"support: {row['id']} is a call to {expected[row['id']]}, not to {row['key']}")
        if row["verdict"] not in settings["support_verdicts"]:
            found.append(f"support: {row['id']}: verdict {row['verdict']!r} is not in the list")
    return found


def cell(text: Any) -> str:
    return str(text or "").replace("|", "\\|").replace("\n", " ").strip() or "—"


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows] + [""]


def counted(counter: Counter[str], order: list[str]) -> str:
    return " ; ".join(f"{name} : {counter[name]}" for name in order if counter[name]) or "aucun"


def render(calls: list[dict[str, str]], keys: list[str], records: dict[str, dict[str, Any]], diff: dict[str, Any],
           validity: list[dict[str, str]], support: list[dict[str, str]], remarks: list[dict[str, str]],
           settings: dict[str, Any]) -> str:
    """The report, in French like the other reports; every count comes from the files of the audit."""
    number = {key: index + 1 for index, key in enumerate(keys)}
    valid = {row["key"]: row for row in validity}
    call = {row["id"]: row for row in calls}
    good_validity, good_support = settings["validity_verdicts"][0], settings["support_verdicts"][0]
    by_key: dict[str, Counter[str]] = {key: Counter() for key in keys}
    for row in support:
        by_key[row["key"]][row["verdict"]] += 1
    kinds = Counter(row["kind"] for row in calls)
    read = Counter(str(records.get(key, {}).get("read") or "name") for key in keys)
    entries = diff.get("records") or {}
    status = Counter(entry["status"] for entry in entries.values())
    lines = [
        "# Phase R13 : validité et pertinence des références de l'article", "",
        "Rapport écrit par `citation_relevance.paper.reference_audit` (`make paper-references-audit`) à partir des",
        f"fichiers de `{settings['dir']}/` : `call_sites.csv` (inventaire, écrit par le code), `records_diff.json`",
        "(notices redemandées à Crossref et à arXiv), `validity.csv`, `support.csv` et `remarks.csv` (jugements de",
        "l'audit, portés par Claude à la lecture des notices et des textes ; **aucun n'est validé par une personne**).",
        "**Rien n'est appliqué** : ni les sources de l'article, ni `paper/references.yaml`, ni `paper/references.json`",
        "ne sont modifiés ; chaque constat porte une proposition, l'auteur décide.", "",
        "## Synthèse", "",
        (f"- **Références citées** : {len(keys)} ; lues en entier : {read['full']} ; par leur résumé : {read['abstract']} ;"
        f" citées pour un nom : {read['name']}."),
        (f"- **Appels contrôlés** : {len(calls)}, soit {kinds['text']} appels dans le texte, {kinds['table'] + kinds['caption']}"
        f" dans le tableau des travaux connexes (lignes et légende) et {kinds['fact']} chiffres repris d'un travail cité."),
        (f"- **Notices redemandées le {diff.get('date', '?')}** : {diff.get('fetched', 0)} sur {diff.get('declared', 0)} ;"
        f" identiques à la notice enregistrée : {status['same']} ; modifiées : {status['changed']} ;"
        f" non obtenues : {status['not fetched']}."),
        f"- **Validité** : {counted(Counter(row['verdict'] for row in validity), settings['validity_verdicts'])}.",
        f"- **Pertinence** : {counted(Counter(row['verdict'] for row in support), settings['support_verdicts'])}.", "",
        "## Par référence", "",
        "Numéro : celui de la liste de l'article (ordre de première citation). Lecture : `full`, `abstract` ou `name`",
        "(`paper/references.yaml`). Appels : nombre de lignes de l'inventaire ; la dernière colonne ne liste que les",
        f"verdicts autres que « {good_support} ».", "",
    ]
    lines += table(["N°", "Clé", "Lecture", "Validité", "Appels", "Appels à revoir"],
                   [[number[key], f"`{key}`", records.get(key, {}).get("read") or "name", valid[key]["verdict"],
                     sum(by_key[key].values()),
                     counted(Counter({name: count for name, count in by_key[key].items() if name != good_support}),
                             settings["support_verdicts"]) if set(by_key[key]) - {good_support} else ""] for key in keys])
    lines += ["## Validité : contrôles par référence", "",
              "Notices : Crossref ou arXiv, redemandées. Scite : `verify_papers`. Consensus : recherche par titre.", ""]
    lines += table(["N°", "Clé", "Notices", "Scite", "Consensus", "Version publiée", "Entrée imprimée"],
                   [[number[key], f"`{key}`", *(valid[key][name] for name in VALIDITY_COLUMNS[2:7])] for key in keys])
    flagged = [row for row in validity if row["verdict"] != good_validity]
    lines += [f"## Validité : constats ({len(flagged)})", ""]
    lines += table(["N°", "Clé", "Verdict", "Constat", "Proposition"],
                   [[number[row["key"]], f"`{row['key']}`", row["verdict"], row["finding"], row["proposal"]]
                    for row in sorted(flagged, key=lambda row: number[row["key"]])]) if flagged else ["Aucun.", ""]
    changed = {key: entry for key, entry in entries.items() if entry["status"] != "same"}
    lines += [f"## Notices : différences avec `paper/references.json` ({len(changed)})", ""]
    lines += table(["Clé", "État", "Champs modifiés (avant → maintenant)"],
                   [[f"`{key}`", entry["status"], " ; ".join(f"{name} : {old!r} → {new!r}" for name, (old, new) in
                                                               (entry.get("changes") or {}).items())]
                    for key, entry in changed.items()]) if changed else ["Aucune.", ""]
    if diff.get("remarks"):
        lines += ["Remarques du contrôle des notices (`references.remarks`) :", ""]
        lines += [f"- `{remark}`" for remark in diff["remarks"]] + [""]
    review = [row for row in support if row["verdict"] != good_support]
    lines += [f"## Pertinence : appels à revoir ({len(review)} sur {len(support)})", "",
              "« Appui » : l'endroit du travail cité qui a été confronté à la phrase.", ""]
    for row in review:
        site = call[row["id"]]
        place = f"`{site['file']}`" + (f", ligne {site['line']}" if site["line"] else "")
        lines += [f"### {row['id']} · `{row['key']}` ({number[row['key']]}) · {row['verdict']}", "",
                  f"- **Où** : {place}", f"- **Texte de l'article** : {cell(site['text'])}",
                  f"- **Appui** : {cell(row['evidence'])}", f"- **Constat** : {cell(row['finding'])}",
                  f"- **Proposition** : {cell(row['proposal'])}", ""]
    if not review:
        lines += ["Aucun.", ""]
    lines += [f"## Pertinence : tous les appels ({len(support)})", ""]
    lines += table(["Appel", "Clé", "Où", "Rôle de la référence", "Verdict", "Appui"],
                   [[row["id"], f"`{row['key']}`",
                     call[row["id"]]["file"] + (f":{call[row['id']]['line']}" if call[row["id"]]["line"] else ""),
                     row["role"], row["verdict"], row["evidence"]] for row in support])
    if remarks:
        lines += [f"## Remarques d'ensemble ({len(remarks)})", ""]
        lines += table(["Sujet", "Remarque", "Proposition"], [[row[name] for name in REMARK_COLUMNS] for row in remarks])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit of the references of the article.")
    parser.add_argument("step", choices=["inventory", "refetch", "report"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = load_config()
    paper = ROOT / config["paper"]["dir"]
    settings = config["paper"]["audit"]
    folder = ROOT / settings["dir"]
    folder.mkdir(parents=True, exist_ok=True)
    calls = call_sites(paper, ROOT / config["paper"]["literature"]["dir"])
    if args.step == "inventory":
        literature.write_csv(folder / "call_sites.csv", CALL_COLUMNS, calls)
        print(f"inventory: {len(calls)} rows, {len({row['key'] for row in calls})} keys -> {folder / 'call_sites.csv'}")
        return 0
    if args.step == "refetch":
        declared = yaml.safe_load((paper / "references.yaml").read_text(encoding="utf-8")) or {}
        diff = refetch(declared, references.load_records(paper))
        (folder / "records_diff.json").write_text(json.dumps(diff, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        status = Counter(entry["status"] for entry in diff["records"].values())
        print(f"refetch: {diff['fetched']} fetched of {diff['declared']} ; {dict(status)} ; failed: {diff['failed'] or 'none'}")
        return 1 if diff["failed"] else 0
    stored = literature.read_csv(folder / "call_sites.csv")
    if stored != calls:
        print("report: call_sites.csv is not the inventory of the sources: run the step inventory, then judge the new rows")
        return 1
    keys = references.cited_keys(references.document_texts(paper, "main"))
    validity, support = (literature.read_csv(folder / name) for name in ("validity.csv", "support.csv"))
    problems = judgment_problems(calls, keys, validity, support, settings)
    if problems:
        print("\n".join(problems))
        return 1
    remarks = literature.read_csv(folder / "remarks.csv") if (folder / "remarks.csv").is_file() else []
    diff = json.loads((folder / "records_diff.json").read_text(encoding="utf-8"))
    report = ROOT / settings["report"]
    report.write_text(render(calls, keys, references.load_records(paper), diff, validity, support, remarks, settings),
                      encoding="utf-8")
    print(f"report: {len(keys)} references, {len(calls)} calls -> {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
