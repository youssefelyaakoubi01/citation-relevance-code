"""Comparison table of the related work, generated from paper/related_studies.yaml.

One entry per study, keyed by its citation key: the study must be a verified reference (paper/references.json),
and every cell of every column must be filled. The table holds a limited number of rows (``paper.max_related_studies``).
A number taken from a study is not typed in a cell: the cell names a fact of paper/literature/facts.yaml between
braces (``{LitName}``), and the fact holds the value and the place where it was read. A study that was not read in
full is marked, and the table then needs the sentence that explains the mark (``abstract_note``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from citation_relevance.paper.latex import GENERATED, escape
from citation_relevance.paper.references import printed_authors

STUDY = "study"
MARK = r"$^{\dagger}$"     # a study described from its abstract only


def load(path: Path) -> dict[str, Any]:
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"caption": spec.get("caption") or "", "columns": spec.get("columns") or {},
            "widths_mm": spec.get("widths_mm") or {}, "studies": spec.get("studies") or {},
            "abstract_note": spec.get("abstract_note") or ""}


def not_read_in_full(spec: dict[str, Any], records: dict[str, Any]) -> list[str]:
    return [key for key in spec["studies"] if key in records and records[key].get("read", "full") != "full"]


def problems(spec: dict[str, Any], records: dict[str, Any], max_rows: int) -> list[str]:
    """What prevents the table from being written."""
    found = []
    if len(spec["studies"]) > max_rows:
        found.append(f"{len(spec['studies'])} studies for at most {max_rows} rows")
    if spec["studies"] and not spec["caption"]:
        found.append("no caption")
    for key, cells in spec["studies"].items():
        if key not in records:
            found.append(f"{key}: not a verified reference (paper/references.json)")
        found += [f"{key}: no value for the column {column!r}" for column in spec["columns"] if not (cells or {}).get(column)]
    found += [f"{key}: described without any reading (read: name)" for key in spec["studies"]
              if key in records and records[key].get("read", "full") == "name"]
    if not_read_in_full(spec, records) and not spec.get("abstract_note"):
        found.append(f"studies not read in full ({', '.join(not_read_in_full(spec, records))}) and no abstract_note")
    return found


def study_label(key: str, record: dict[str, Any]) -> str:
    """First author as the text cites a study, followed by its number in the reference list."""
    families = [author["family"] for author in printed_authors(record)]
    who = families[0] if len(families) == 1 else " and ".join(families) if len(families) == 2 else f"{families[0]} et al."
    return rf"{escape(who)}~\cite{{{key}}}"


def render(spec: dict[str, Any], records: dict[str, Any], fill: Any = str) -> str:
    """The float of the table; a comment alone while no study is declared. ``fill`` replaces the facts that the
    cells name (`literature.substitute`)."""
    lines = [GENERATED, "% Source: paper/related_studies.yaml"]
    if not spec["studies"]:
        return "\n".join([*lines, "% No study is declared yet (phase R4).", ""])
    columns = {STUDY: "Study", **spec["columns"]}
    widths = "".join(rf">{{\raggedright\arraybackslash}}p{{{spec['widths_mm'][name]}mm}}" for name in columns)
    lines += [r"\begin{table}[!tp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
              rf"\caption{{{spec['caption']}}}", r"\label{tab:related}", rf"\begin{{tabular}}{{@{{}}{widths}@{{}}}}",
              r"\toprule", " & ".join(columns.values()) + r" \\", r"\midrule"]
    marked = not_read_in_full(spec, records)
    for key, cells in spec["studies"].items():
        label = study_label(key, records[key]) + (MARK if key in marked else "")
        lines.append(" & ".join([label, *[fill(escape(str(cells[name]))) for name in spec["columns"]]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if marked:
        lines += ["", r"\vspace{2pt}", rf"{{\footnotesize {MARK} {fill(escape(spec.get('abstract_note', '')))}\par}}"]
    return "\n".join([*lines, r"\end{table}", ""])
