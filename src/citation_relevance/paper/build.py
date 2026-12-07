"""The article: generated files, checks, then compilation. Trains nothing, resamples nothing.

    uv run python -m citation_relevance.paper.build                # generated files, checks, PDF of both documents
    uv run python -m citation_relevance.paper.build --no-compile   # generated files and checks only
    uv run python -m citation_relevance.paper.build --check        # are the versioned generated files up to date?

Writes, from the result files (rule 9: no number is typed by hand):
    paper/generated/tables/<name>.tex        one float per table, with its sources as comments (`tables.py`)
    paper/generated/numbers.tex              one macro per number of the text (`numbers.py`)
    paper/generated/figures/<name>.tex       one float per figure, with its sources as comments (`figures.py`)
    paper/figures/<name>.pdf                 the figures themselves, vector, drawn from the same files
    paper/figures/graphical_abstract.pdf     graphical abstract asked by the journal, drawn from the generated macros
                                             (`graphical.py`); in neither document, placed in the Word version
    paper/generated/related_studies.tex      comparison table of the related work (`related.py`)
    paper/generated/literature.tex           one macro per number taken from a cited work (`literature.py`, facts.yaml)
    paper/generated/references.tex           reference list of the article, in the order of first citation
    paper/generated/supplement_references.tex   the same for the supplementary material
then compiles paper/supplement.tex and paper/main.tex with latexmk, twice (each reads the labels of the other), and
reports: undefined references, overfull lines, draft markers, and every limit of the article that is exceeded
(pages of the article and of its five blocks, tables, figures: `paper` section of the configuration). An exceeded
limit makes the command fail. The sources are also checked without a compilation: no number typed by hand, no
citation that is not verified, American spelling in what is printed, length of the abstract, number of keywords.

Two files are computed apart, because they read more than summaries: the attention weights as detectors, seed by
seed (`make paper-attention`, `attention.py`), and the citing papers of each split (`make paper-counts`,
`counts.py`). The tables, the numbers and one figure read them.

The result files are not versioned: on a machine without them the tables and the numbers are left as they are in
the repository, and only the checks and the compilation run.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from citation_relevance.paper import (
    figures,
    graphical,
    lint,
    literature,
    numbers,
    references,
    related,
    tables,
)
from citation_relevance.paper.latex import render
from citation_relevance.paper.sources import Sources
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("paper")

DOCUMENTS = {"main": "references.tex", "supplement": "supplement_references.tex"}   # each with its reference list
MARKERS = {r"\towrite": "passages to write", r"\toconfirm": "points to confirm", r"\needcite": "citations to find"}
OVER_LIMIT = 3   # exit code when the article exceeds one of its limits
# Blocks of the article whose length is limited: name of the marks <name>-start and <name>-end of the text
# (\markposition) -> (title in the log, key of the limit in the `paper` section of the configuration). Since phase R5
# the article has the four numbered parts that the journal asks for; a block is a part or a run of its subsections.
SECTION_LIMITS = {"introduction": ("introduction and related work (Section 1)", "max_intro_pages"),
                  "data": ("data and task (Sections 2.1 to 2.3)", "max_data_pages"),
                  "methods": ("models, selection and evaluation (Sections 2.4 to 2.6)", "max_methods_pages"),
                  "results": ("results (Sections 3.1 to 3.7)", "max_results_pages"),
                  "discussion": ("discussion and limitations (Sections 3.8 and 3.9)", "max_discussion_pages")}
COMPUTED_APART = {"attention": "make paper-attention", "counts": "make paper-counts"}   # paper.<key>.file -> command


def paper_dir(cfg: dict[str, Any], root: Path = ROOT) -> Path:
    return Path(root) / cfg["paper"]["dir"]


def result_files(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, str]:
    """Generated files that need the result files: tables, figure floats and numbers. Path relative to paper/ ->
    content."""
    src = Sources(cfg, root)
    for key, command in COMPUTED_APART.items():
        needed = src.scores / cfg["paper"][key]["file"]
        if not needed.is_file():
            raise FileNotFoundError(f"{needed.relative_to(src.root)} is missing: run `{command}` first")
    files = {f"generated/tables/{table.filename}": render(table) for table in tables.build(src)}
    files |= {f"generated/figures/{figure.filename}": figures.render(figure) for figure in figures.build(src)}
    files["generated/numbers.tex"] = numbers.render(numbers.build(src))
    return files


def literature_dir(cfg: dict[str, Any], root: Path = ROOT) -> Path:
    return Path(root) / cfg["paper"]["literature"]["dir"]


def text_files(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, str]:
    """Generated files that need the sources of the article only: facts of the literature, related studies and
    reference lists."""
    paper = paper_dir(cfg, root)
    records = references.load_records(paper)
    folder = literature_dir(cfg, root)
    facts = literature.load_facts(folder / "facts.yaml")
    spec = related.load(paper / "related_studies.yaml")
    wrong = related.problems(spec, records, cfg["paper"]["max_related_studies"])
    wrong += literature.fact_problems(facts, records, folder / "notes")
    wrong += literature.note_problems(records, list(spec["studies"]), folder / "notes")
    if wrong:
        raise ValueError("related studies and facts of the literature: " + "; ".join(wrong))
    files = {"generated/literature.tex": literature.render_facts(facts),
             "generated/related_studies.tex": related.render(spec, records, lambda text: literature.substitute(text, facts))}
    for document, name in DOCUMENTS.items():   # the related table may cite: its new content is read, not the file
        files[f"generated/{name}"] = references.thebibliography(
            references.cited_keys(references.document_texts(paper, document, files)), records)
    return files


def stale(paper: Path, files: dict[str, str]) -> list[str]:
    """Generated files whose versioned content is not what the code writes now."""
    return [name for name, content in files.items()
            if not (paper / name).is_file() or (paper / name).read_text(encoding="utf-8") != content]


def write(paper: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (paper / name).parent.mkdir(parents=True, exist_ok=True)
        (paper / name).write_text(content, encoding="utf-8")
    for folder in ("tables", "figures"):   # a float that the code no longer writes must not stay in the repository
        kept = {name for name in files if name.startswith(f"generated/{folder}/")}
        if kept:
            for path in (paper / "generated" / folder).glob("*.tex"):
                if f"generated/{folder}/{path.name}" not in kept:
                    path.unlink()


def printed_files(paper: Path) -> list[Path]:
    """Files whose text is printed in the article or in its supplement and written for them: the sources, the
    generated floats and the rows of the related-work table. The reference lists hold the titles of other authors,
    spelled as they are."""
    return [*sorted(paper.glob("sections/*.tex")), paper / "main.tex", paper / "supplement.tex", paper / "preamble.tex",
            *sorted(paper.glob("figures/*.tex")), *sorted(paper.glob("generated/tables/*.tex")),
            *sorted(paper.glob("generated/figures/*.tex")), paper / "generated" / "related_studies.tex",
            paper / "related_studies.yaml"]


def language_problems(paper: Path) -> list[str]:
    """British spellings in what is printed: the article is in American English (phase R5)."""
    return [f"{path.relative_to(paper)}:{line}: British spelling: {word}" for path in printed_files(paper) if path.is_file()
            for line, word in lint.british_spellings(path.read_text(encoding="utf-8"))]


def abstract_problems(cfg: dict[str, Any], paper: Path) -> list[str]:
    """Abstract longer than the journal allows, or keywords outside the range asked. Nothing is checked while the
    abstract is still a marker of the draft."""
    text = (paper / "sections" / "abstract.tex").read_text(encoding="utf-8")
    numbers = paper / "generated" / "numbers.tex"
    if r"\towrite" in references.uncomment(text) or not numbers.is_file():
        return []
    found, limits = [], cfg["paper"]
    words = lint.abstract_words(text, lint.macro_values(numbers.read_text(encoding="utf-8")))
    logger.info("abstract: %d words (at most %d)", words, limits["max_abstract_words"])
    if words > limits["max_abstract_words"]:
        found.append(f"abstract.tex: {words} words, at most {limits['max_abstract_words']}")
    low, high = limits["keywords"]
    count = len(lint.keywords(text))
    if not low <= count <= high:
        found.append(f"abstract.tex: {count} keywords, between {low} and {high} are asked")
    return found


def deposit_problems(cfg: dict[str, Any], paper: Path, root: Path) -> list[str]:
    """A DOI of Zenodo written in the declarations must be the one reserved for the draft deposit of the release
    (``release/zenodo.json``, written by the code that created the draft): it is never typed from memory. An address
    of GitHub must be that of the public repository of the configuration (``release.github.repository``)."""
    text = references.uncomment((paper / "sections" / "declarations.tex").read_text(encoding="utf-8"))
    written = sorted(set(re.findall(r"10\.\d{4,9}/zenodo\.\d+", text)))
    record = root / cfg.get("release", {}).get("dir", "release") / "zenodo.json"
    reserved = json.loads(record.read_text(encoding="utf-8")).get("doi_reserved") if record.is_file() else None
    found = [f"declarations.tex: the Zenodo DOI {doi} is not the one reserved for the deposit ({reserved})" for doi in written if doi != reserved]
    repository = cfg.get("release", {}).get("github", {}).get("repository")
    addresses = sorted(set(re.findall(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text)))
    wanted = f"https://github.com/{repository}" if repository else None
    return found + [f"declarations.tex: the GitHub address {address} is not the one of the configuration ({wanted})"
                    for address in addresses if address != wanted]


def check_sources(cfg: dict[str, Any], paper: Path) -> list[str]:
    """Problems of the LaTeX sources that do not need a compilation."""
    found = []
    for path in sorted(paper.glob("sections/*.tex")):
        text = path.read_text(encoding="utf-8")
        found += [f"{path.name}:{line}: number typed by hand: {number}" for line, number in lint.typed_numbers(text)]
        for line, content in lint.mentions(text):
            logger.info("to read (human judgement or annotation) %s:%d: %s", path.name, line, content[:120])
    found += language_problems(paper)
    for path in printed_files(paper):       # a list for a reading, like the mentions above: the search cannot be exact
        if path.is_file():
            for line, content in lint.serial_comma(path.read_text(encoding="utf-8")):
                logger.info("to read (serial comma) %s:%d: %s", path.relative_to(paper), line, content[:120])
    found += abstract_problems(cfg, paper)
    root = paper.parents[len(Path(cfg["paper"]["dir"]).parts) - 1]
    found += deposit_problems(cfg, paper, root)
    records = references.load_records(paper)
    folder = literature_dir(cfg, root)
    for document in DOCUMENTS:
        found += [f"{document}: cited but not verified: {key}" for key in lint.unknown_citations(paper, document, records)]
        cited = references.cited_keys(references.document_texts(paper, document))
        found += [f"{document}: {problem}" for problem in literature.note_problems(records, cited, folder / "notes")]
    declared = yaml.safe_load((paper / "references.yaml").read_text(encoding="utf-8")) or {}
    screening = folder / "screening.csv"
    found += references.published_problems(declared, literature.read_csv(screening) if screening.is_file() else [])
    missing = [name for document in DOCUMENTS
               for text in [(paper / f"{document}.tex").read_text(encoding="utf-8"), *references.document_texts(paper, document)]
               for name in re.findall(r"\\input\{([^}]+)\}", references.uncomment(text))
               if not (paper / name).with_suffix(".tex").is_file()]
    found += [f"\\input of a missing file: {name}" for name in sorted(set(missing))]
    return found


def count_markers(text: str) -> dict[str, int]:
    """Uses of each draft marker in a text, with or without an argument (\\needcite takes none). The definition of
    a marker (\\newcommand{\\needcite}) and a longer command name are not uses."""
    return {marker: len(re.findall(r"(?<!\\newcommand\{)" + re.escape(marker) + r"(?![A-Za-z])", text)) for marker in MARKERS}


def report_markers(paper: Path) -> dict[str, int]:
    text = "\n".join(references.uncomment(path.read_text(encoding="utf-8"))
                     for path in [*sorted(paper.glob("sections/*.tex")), paper / "main.tex", paper / "preamble.tex"])
    counts = count_markers(text)
    for marker, meaning in MARKERS.items():
        logger.info("%s: %d (%s)", marker, counts[marker], meaning)
    return counts


def page_count(log_text: str, document: str) -> int | None:
    found = re.search(rf"Output written on {re.escape(document)}\.pdf \((\d+) pages?", log_text)
    return int(found.group(1)) if found else None


def positions(aux_text: str) -> dict[str, tuple[int, int]]:
    """Marks written by \\markposition (preamble.tex): name -> (page, height above the bottom of the page, in
    scaled points). ``textheight`` holds the height of the text of a page."""
    return {name: (int(page), int(height))
            for name, page, height in re.findall(r"\\paperposition\{([^}]+)\}\{(\d+)\}\{(-?\d+)\}", aux_text)}


def section_pages(aux_text: str, start: str, end: str) -> float | None:
    """Pages of text between two marks, floats included when a \\FloatBarrier precedes the second mark: whole
    pages between them plus the difference of their heights, as a share of the height of the text."""
    found = positions(aux_text)
    if not {start, end, "textheight"} <= set(found):
        return None
    (first_page, first_height), (last_page, last_height) = found[start], found[end]
    return last_page - first_page + (first_height - last_height) / found["textheight"][1]


def sections_over_limit(aux_text: str, limits: dict[str, Any]) -> tuple[dict[str, float | None], list[str]]:
    """Pages of each limited section, and every limit that is exceeded."""
    pages, exceeded = {}, []
    for name, (title, key) in SECTION_LIMITS.items():
        pages[name] = section_pages(aux_text, f"{name}-start", f"{name}-end")
        if pages[name] is not None and pages[name] > limits[key]:
            exceeded.append(f"{pages[name]:.2f} pages for the {title}, at most {limits[key]}")
    return pages, exceeded


def compile_paper(paper: Path) -> tuple[int, dict[str, int | None]]:
    """Compiles the supplement and the article, twice: the first pass of a document reads the labels that the
    other wrote, the second one settles the numbers it prints. Returns the exit code and the pages of each."""
    for document in ["supplement", "main"] * 2:
        done = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{document}.tex"],
                              cwd=paper, capture_output=True, encoding="utf-8", errors="replace", check=False)
        log = paper / f"{document}.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else done.stdout
        if done.returncode:
            logger.error("latexmk failed on %s.tex:\n%s", document,
                         "\n".join(line for line in text.splitlines() if line.startswith(("!", "l.")))[:4000])
            return done.returncode, {}
    pages = {}
    for document in DOCUMENTS:
        text = (paper / f"{document}.log").read_text(encoding="utf-8", errors="replace")
        undefined = sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' on page", text)))
        overfull = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", text)
        pages[document] = page_count(text, document)
        logger.info("paper/%s.pdf written (%s pages)", document, pages[document] or "?")
        logger.info("%s: undefined references or citations: %s", document, ", ".join(undefined) or "none")
        logger.info("%s: overfull lines: %d%s", document, len(overfull),
                    f" (largest {max(map(float, overfull)):.1f} pt)" if overfull else "")
    return 0, pages


def main() -> int:
    parser = argparse.ArgumentParser(description="Generated files, checks and compilation of the article.")
    parser.add_argument("--no-compile", action="store_true", help="write the generated files and check the sources only")
    parser.add_argument("--check", action="store_true", help="fail if a versioned generated file is not up to date")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    paper, limits = paper_dir(cfg), cfg["paper"]

    files = {}
    if Sources(cfg).available():
        files |= result_files(cfg)
    else:
        logger.warning("result files not on this machine: tables and numbers left as versioned")
    if args.check:
        outdated = stale(paper, files | text_files(cfg))
        print(f"generated files: {len(outdated)} not up to date" + "".join(f"\n  {name}" for name in outdated))
        return 1 if outdated else 0
    write(paper, files)
    write(paper, text_files(cfg))
    logger.info("%d generated files written under %s", len(files) + len(DOCUMENTS) + 2, paper.relative_to(ROOT))
    if files:
        drawn = figures.draw(figures.build(Sources(cfg)), paper / "figures")
        drawn.append(graphical.draw(graphical.data(paper), paper / "figures"))      # block of the journal, not a figure of the article
        logger.info("figures drawn: %s", ", ".join(str(path.relative_to(ROOT)) for path in drawn))

    problems = check_sources(cfg, paper)
    for problem in problems:
        logger.error(problem)
    report_markers(paper)
    counts = lint.float_counts(paper)
    logger.info("article: %d tables (at most %d), %d figures (at most %d), related-work table: %d",
                counts["tables"], limits["max_tables"], counts["figures"], limits["max_figures"], counts["related"])
    cited = len(references.cited_keys(references.document_texts(paper, "main")))
    logger.info("article: %d references cited (about %d planned)", cited, limits["planned_references"])
    pages: dict[str, int | None] = {}
    if not args.no_compile:
        code, pages = compile_paper(paper)
        if code:
            return code
    exceeded = lint.over_limits(counts, limits, pages.get("main"))
    if pages:
        measured, too_long = sections_over_limit((paper / "main.aux").read_text(encoding="utf-8", errors="replace"), limits)
        for name, (title, key) in SECTION_LIMITS.items():
            logger.info("article, %s: %s pages for at most %g", title,
                        "?" if measured[name] is None else f"{measured[name]:.2f}", limits[key])
        exceeded += too_long
    for line in exceeded:
        logger.error("LIMIT EXCEEDED, article: %s", line)
    if pages.get("main") is not None and not exceeded:
        logger.info("article: %d pages for at most %d", pages["main"], limits["max_pages"])
    print(f"article: {pages.get('main', '?')} pages (limit {limits['max_pages']}), supplement: {pages.get('supplement', '?')} pages ; "
          f"{len(problems)} problem(s) in the sources ; {len(exceeded)} limit(s) exceeded")
    return 1 if problems else OVER_LIMIT if exceeded else 0


if __name__ == "__main__":
    raise SystemExit(main())
