"""Checks on the LaTeX sources of the article.

- `typed_numbers`: no number is typed in the text (rule 9); numbers come from the macros of generated/numbers.tex
  and from the generated tables.
- `unknown_citations`: every cited key is a verified reference.
- `float_counts`, `over_limits`: tables and figures of the article against the page budget of paper/PLAN.md.
- `mentions`: lines that speak of human judgement or annotation, listed for a reading (no human validation exists).
- `british_spellings`: the article is in American English; a British spelling in what is printed is reported.
- `abstract_words`, `keywords`: length of the abstract, each number counted as one word, and the keywords.
- `serial_comma`: the article writes the serial comma (phase R6); a series that seems to lack it is listed for a reading.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from citation_relevance.paper.latex import MODEL_NAMES
from citation_relevance.paper.references import cited_keys, document_texts, uncomment

# Commands whose argument is not text of the article: names of labels, files and keys, and the draft markers.
SILENT = ("label", "ref", "eqref", "pageref", "cite", "input", "includegraphics", "externaldocument", "toconfirm",
          "towrite", "fixed", "begin", "end", "vspace", "hspace", "texorpdfstring", "bibitem",
          "multicolumn", "cmidrule", "nolinkurl")       # an address (e-mail, DOI of the deposit) is not a number of the article
# Names that hold a digit and are not numbers.
NAMES = ("GATv2", "SPECTER2", "F1", "S1", "RQ1", "RQ2", "RQ3", "RQ4", *sorted(MODEL_NAMES, key=len, reverse=True))
LENGTH = re.compile(r"-?\d*\.?\d+\s*(?:pt|em|ex|cm|mm|\\linewidth|\\textwidth)")
MATH = re.compile(r"\$[^$]*\$|\\\[.*?\\\]|\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", re.DOTALL)
REVIEW_WORDS = ("human", "annotat", "expert", "manual")
# British spellings that the texts of this project have used or may use; the article is in American English.
BRITISH = re.compile(
    r"\b(?:\w*(?:neighbour|labell|modell|travell|cancell|behaviour|colour|favour|artefact|judgement|acknowledgement)\w*"
    r"|\w+(?:is|ys)(?:e|es|ed|ing|ation|ations|er|ers)"
    r"|hyper-parameters?|re-implement\w*|centre[sd]?|grey|towards|onwards|afterwards|whilst|amongst|learnt|licence"
    r"|catalogue|programme|fulfils?|distils?|enrols?|per cent)\b", re.IGNORECASE)
# Words in -ise that are spelled so on both sides of the ocean (their stem, then an ending), and one plural in -yses.
SAME_STEMS = ("ris", "aris", "sunris", "compris", "enterpris", "surpris", "appris", "repris", "rais", "prais", "apprais",
              "nois", "pois", "precis", "imprecis", "concis", "promis", "compromis", "premis", "exercis", "expertis",
              "advis", "devis", "revis", "supervis", "unsupervis", "franchis", "disguis", "despis", "paradis", "treatis",
              "demis", "televis", "improvis", "advertis", "merchandis", "cruis", "bruis", "guis", "excis", "incis",
              "liais", "malais", "chastis")
NOT_BRITISH = re.compile(r"^(?:\w*wise|(?:" + "|".join(SAME_STEMS) + r")(?:e|es|ed|ing|er|ers)|analyses)$", re.IGNORECASE)


def blank(match: re.Match) -> str:
    """Spaces in place of a match, line breaks kept: a finding keeps its line number."""
    return re.sub(r"[^\n]", " ", match.group(0))


def silence(text: str) -> str:
    """The text without what is not prose: arguments of the silent commands, lengths, known names."""
    text = re.sub(r"\\(?:" + "|".join(SILENT) + r")\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})+", blank, text)
    text = re.sub(r"\\[A-Za-z]+\*?\[[^\]]*\]", blank, text)      # optional arguments, e.g. [itemsep=1pt]
    text = LENGTH.sub(blank, text)
    for name in NAMES:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", blank, text)
        text = text.replace(name.replace("_", r"\_"), " ")
    return text


def typed_numbers(text: str) -> list[tuple[int, str]]:
    """Numbers typed in a LaTeX source, with their line. Outside math every digit counts; inside math a single
    digit is a notation (an index, a label 0 or 1) and only longer numbers count. Comments are ignored."""
    text = "\n".join(uncomment(line) for line in text.splitlines())
    found = []

    def in_math(match: re.Match) -> str:
        start = text.count("\n", 0, match.start()) + 1
        for offset, line in enumerate(silence(match.group(0)).split("\n")):
            found.extend((start + offset, number) for number in re.findall(r"\d+[.,]\d+|\d{2,}", line))
        return blank(match)

    prose = silence(MATH.sub(in_math, text))
    for index, line in enumerate(prose.split("\n"), start=1):
        found.extend((index, number) for number in re.findall(r"\d+(?:[.,]\d+)*", line))
    return sorted(found)


def unknown_citations(paper: Path, document: str, records: dict[str, Any]) -> list[str]:
    return [key for key in cited_keys(document_texts(paper, document)) if key not in records]


def float_counts(paper: Path, document: str = "main") -> dict[str, int]:
    """Tables and figures of a document, the comparison table of the related work counted apart."""
    text = "\n".join(document_texts(paper, document))
    related = len(re.findall(r"\\label\{tab:related\}", text))
    return {"tables": len(re.findall(r"\\begin\{table\*?\}", text)) - related, "related": related,
            "figures": len(re.findall(r"\\begin\{figure\*?\}", text))}


def over_limits(counts: dict[str, int], limits: dict[str, Any], pages: int | None = None) -> list[str]:
    """Every limit of the article that is exceeded (pages, tables, figures)."""
    checks = [("tables", counts.get("tables"), limits["max_tables"]), ("figures", counts.get("figures"), limits["max_figures"]),
              ("pages", pages, limits["max_pages"])]
    return [f"{value} {name} for at most {limit}" for name, value, limit in checks if value is not None and value > limit]


def mentions(text: str, words: tuple[str, ...] = REVIEW_WORDS) -> list[tuple[int, str]]:
    """Lines of a source that hold one of the words, comments removed."""
    return [(index, line.strip()) for index, line in enumerate(text.splitlines(), start=1)
            if any(word in uncomment(line).lower() for word in words)]


def printed(text: str) -> str:
    """What a reader sees of a LaTeX source: no comment, no command name, no label, key or file name."""
    text = "\n".join(uncomment(line) for line in text.splitlines())
    text = re.sub(r"\\(?:label|ref|eqref|pageref|cite|input|includegraphics|externaldocument|bibitem|href|nolinkurl)"
                  r"\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})+", blank, text)
    return re.sub(r"\\[A-Za-z@]+", blank, text)


def british_spellings(text: str) -> list[tuple[int, str]]:
    """British spellings of a LaTeX source, with their line. ``analyses`` is the plural of a noun on both sides and
    is not reported: the verb is checked by reading."""
    found = []
    for index, line in enumerate(printed(text).split("\n"), start=1):
        found += [(index, match.group(0)) for match in BRITISH.finditer(line) if not NOT_BRITISH.match(match.group(0))]
    return found


def serial_comma(text: str, longest: int = 4) -> list[tuple[int, str]]:
    """Places where a series seems to lack its serial comma (``A, B and C``), with their line: a comma, then at most
    ``longest`` words without punctuation, then ``and`` or ``or``. The article writes ``A, B, and C`` (phase R6). A
    macro of a number counts as a word. The search is a reading aid, not a proof: ``by construction, authors and
    journals carry`` is listed too, and a longer last item is missed."""
    text = "\n".join(uncomment(line) for line in text.splitlines())
    text = re.sub(r"\\(?:label|ref|eqref|pageref|cite|input|includegraphics|externaldocument|bibitem|href|nolinkurl)"
                  r"\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})+", blank, text)
    text = re.sub(r"\\[A-Za-z]+\{\}|\\[A-Za-z]+(?![A-Za-z{])", lambda m: "N" + " " * (len(m.group(0)) - 1), text)
    text = re.sub(r"\\[A-Za-z]+|[{}~]", blank, text)
    text = re.sub(r"\n[ \t]*(?=\n)", "\n.", text)             # a blank line ends a paragraph: no series runs over it
    series = re.compile(r",\s+((?:[^\s,.;:()&]+\s+){1," + str(longest) + r"})(?:and|or)\s+[^\s,.;:()&]+")
    return [(text.count("\n", 0, match.start()) + 1, " ".join(match.group(0).split())) for match in series.finditer(text)]


def macro_values(numbers_tex: str) -> dict[str, str]:
    """Value printed by each macro of generated/numbers.tex, as plain text: ``19\\,807`` reads 19807, and the two
    bounds of an interval are two words."""
    values = {}
    for name, value in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}%", numbers_tex):
        value = re.sub(r"\\ensuremath\{(.*)\}", r"\1", value).replace(r",\,", ", ").replace(r"\,", "").replace(r"\%", "%")
        values[name] = re.sub(r"\\[A-Za-z]+|[{}$]", "", value.replace("~", " "))
    return values


def expanded(text: str, macros: dict[str, str]) -> str:
    """Prose of a LaTeX source with each macro of a number replaced by its value and the other commands removed."""
    text = "\n".join(uncomment(line) for line in text.splitlines())
    text = re.sub(r"\\(?:toconfirm|towrite)\{[^{}]*\}", " ", text)
    text = re.sub(r"\\([A-Za-z]+)(?:\{\})?", lambda m: " " + macros.get(m.group(1), "") + " ", text)
    return re.sub(r"[{}~$]|\\[,;%]", " ", text)


def abstract_words(text: str, macros: dict[str, str]) -> int:
    """Words of the abstract: the paragraph between its heading and the keywords, a number counting as one word."""
    body = re.split(r"\\textbf\{(?:Keywords|\\toconfirm)", text.split(r"\textbf{ABSTRACT}", 1)[-1], maxsplit=1)[0]
    return len(re.findall(r"[A-Za-z0-9][^\s]*", expanded(body, macros)))


def keywords(text: str) -> list[str]:
    """Keywords of the abstract file, separated by semicolons."""
    found = re.search(r"\\textbf\{Keywords:\}([^\n]*(?:\n(?!\n)[^\n]*)*)", uncomment(text))
    if not found:
        return []
    return [word.strip() for word in re.sub(r"\\par\b|\\(?:toconfirm|towrite)\{[^{}]*\}", "", found.group(1)).split(";") if word.strip()]
