"""The article as a document model, read from its LaTeX sources (phase R10: Word version in the template of the journal).

The article uses a small set of LaTeX constructs; ``read`` turns them into blocks (headings, paragraphs, lists, tables,
figures, references) made of spans of text. The reading is strict: a command that this module does not know raises
``WordSourceError``, so that nothing of the article is dropped without a word. No number is typed here: the values of
the macros come from ``generated/numbers.tex`` and ``generated/literature.tex``, the tables and the reference list from
the files of ``generated/``, the numbers of the sections, tables and figures from the order of the sources, checked
against the labels that LaTeX wrote (``main.aux``)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from citation_relevance.paper import lint, references

NBSP, THIN, MINUS, EN_DASH, APOSTROPHE = "\u00a0", "\u202f", "\u2212", "\u2013", "\u2019"
STYLES = {"emph": "italic", "textbf": "bold", "texttt": "code", "textsuperscript": "sup"}
SILENT = {"noindent", "par", "centering"}                   # layout of the LaTeX version, nothing to print
ESCAPED = {"&": "&", "%": "%", "_": "_", "#": "#", "$": "$", ",": THIN}
CIRCUMFLEX = {"a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û"}
SECTION_FILES = ("introduction", "related_work", "data", "methods", "results", "discussion", "limitations", "conclusion")


class WordSourceError(ValueError):
    """A construct of the LaTeX sources that the Word version does not know how to write."""


@dataclass(frozen=True)
class Span:
    """A piece of text with one formatting."""

    text: str
    italic: bool = False
    bold: bool = False
    code: bool = False
    sup: bool = False
    red: bool = False            # a marker of the draft, printed in red by LaTeX
    small: bool = False
    url: str | None = None


@dataclass
class Heading:
    level: int                   # 1: section, 2: subsection
    number: str                  # "3" or "3.1"; empty for an unnumbered heading
    title: str
    label: str = ""


@dataclass
class Paragraph:
    spans: list[Span]


@dataclass
class Items:
    items: list[list[Span]]


@dataclass
class Column:
    align: str                   # l, r or c
    share: float | None = None   # width as a share of the line, when the LaTeX column has a width
    mm: float | None = None      # or its width in millimeters


@dataclass
class Cell:
    spans: list[Span]
    span: int = 1
    align: str = "l"


@dataclass
class Row:
    cells: list[Cell]
    rule_above: bool = False                                        # a rule between two blocks of the table
    underlines: list[tuple[int, int]] = field(default_factory=list)  # rules under grouped headers, columns from 1


@dataclass
class TableFloat:
    label: str
    number: str
    caption: list[Span]
    columns: list[Column]
    header: list[Row]
    rows: list[Row]


@dataclass
class FigureFloat:
    label: str
    number: str
    caption: list[Span]
    image: Path                  # the vector file that LaTeX includes


@dataclass
class Reference:
    key: str
    number: int
    spans: list[Span]


@dataclass
class Article:
    title: str
    authors: list[Span]
    affiliation: str
    email: str                                  # of the corresponding author
    abstract: list[Span]
    keywords: list[str]
    persian: list[Span]                         # what stands for the abstract in Persian (a marker to confirm)
    blocks: list[Heading | Paragraph | Items | TableFloat | FigureFloat]
    declarations_title: str
    declarations: list[tuple[str, list[Span]]]
    references: list[Reference]
    labels: dict[str, str]
    highlights: list[list[Span]] = field(default_factory=list)   # block of the template, not a part of the LaTeX article


# ---------------------------------------------------------------- text of a LaTeX source


def clean(text: str) -> str:
    """A source as TeX reads it: a comment goes with the end of its line."""
    kept = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        found = re.search(r"(?<!\\)%", line)
        kept.append(line[:found.start()] + "\x00" if found else line)
    return re.sub(r"\x00\n[ \t]*", "", "\n".join(kept)).replace("\x00", "")


def group(text: str, start: int) -> tuple[str, int]:
    """Content of the braces that open at ``start``, and the position after them."""
    if start >= len(text) or text[start] != "{":
        raise WordSourceError(f"a group was expected: {text[max(0, start - 30):start + 30]!r}")
    depth = 0
    for position in range(start, len(text)):
        if text[position] == "{" and text[position - 1:position] != "\\":
            depth += 1
        elif text[position] == "}" and text[position - 1:position] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:position], position + 1
    raise WordSourceError(f"braces that do not close: {text[start:start + 60]!r}")


def argument(text: str, command: str) -> str:
    """Argument of the first use of a command."""
    found = text.find(command + "{")
    if found < 0:
        raise WordSourceError(f"{command} was not found")
    return group(text, found + len(command))[0]


def display(body: str) -> str:
    """Body of a macro of a number as it prints: thin spaces, percent sign, range dash, minus sign."""
    signed = re.fullmatch(r"\\ensuremath\{(.*)\}", body)
    text = (signed.group(1) if signed else body).replace(r"\,", THIN).replace(r"\%", "%")
    text = text.replace("--", EN_DASH).replace("~", NBSP)
    if signed:
        text = text.replace("-", MINUS)
    if re.search(r"[\\{}$]", text):
        raise WordSourceError(f"value of a macro that cannot be written: {body!r}")
    return text


def macro_values(*texts: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for text in texts:
        for name, body in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}%", text):
            values[name] = display(body)
    return values


def aux_labels(text: str) -> dict[str, str]:
    """Number that LaTeX gave to each label of a document."""
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^{}]*)\}", text))


def citation(numbers: list[int]) -> str:
    """Numbers of a citation as the article prints them: in parentheses, in ascending order (cite.sty sorts them). A run
    of three numbers, which cite.sty would print as a range, is not expected."""
    numbers = sorted(numbers)
    if any(numbers[index + 2] - numbers[index] == 2 for index in range(len(numbers) - 2)):
        raise WordSourceError(f"a citation with three consecutive numbers is printed as a range by LaTeX: {numbers}")
    return "(" + ", ".join(str(number) for number in numbers) + ")"


class Inline:
    """Text of a paragraph, a caption or a cell, as spans."""

    def __init__(self, values: dict[str, str], cites: dict[str, int], labels: dict[str, str]):
        self.values, self.cites, self.labels = values, cites, labels

    def spans(self, text: str, **style: bool) -> list[Span]:
        out: list[Span] = []
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                out.append(Span("".join(buffer), **style))
                buffer.clear()

        position = 0
        while position < len(text):
            char = text[position]
            if char == "\\":
                name = re.compile(r"\\([A-Za-z]+|.)", re.DOTALL).match(text, position)
                command, position = name.group(1), name.end()
                if command in self.values:
                    position += 2 if text.startswith("{}", position) else 0
                    buffer.append(self.values[command])
                elif command in STYLES:
                    inner, position = group(text, position)
                    flush()
                    out += self.spans(inner, **(style | {STYLES[command]: True}))
                elif command == "toconfirm":
                    inner, position = group(text, position)
                    flush()
                    red = style | {"red": True}
                    out += [Span("[TO CONFIRM: ", **red), *self.spans(inner, **red), Span("]", **red)]
                elif command == "cite":
                    inner, position = group(text, position)
                    buffer.append(citation([self.cite(key.strip()) for key in inner.split(",")]))
                elif command == "ref":
                    inner, position = group(text, position)
                    buffer.append(self.label(inner))
                elif command == "nolinkurl":
                    inner, position = group(text, position)
                    buffer.append(inner)
                elif command in ESCAPED:
                    buffer.append(ESCAPED[command])
                elif command == "^":
                    letter, position = (group(text, position) if text.startswith("{", position)
                                        else (text[position], position + 1))
                    if letter not in CIRCUMFLEX:
                        raise WordSourceError(f"accent that is not known: \\^{letter}")
                    buffer.append(CIRCUMFLEX[letter])
                elif command in SILENT:
                    pass
                else:
                    raise WordSourceError(f"command that is not known: \\{command} in {text[max(0, position - 60):position + 40]!r}")
            elif char == "{":
                inner, position = group(text, position)
                if inner.startswith(r"\scriptsize"):
                    flush()
                    out += self.spans(inner[len(r"\scriptsize"):], **(style | {"small": True}))
                elif inner:
                    raise WordSourceError(f"group that is not known: {{{inner[:40]}}}")
            elif char == "$":
                end = text.index("$", position + 1)
                flush()
                out += self.math(text[position + 1:end], style)
                position = end + 1
            elif char == "~":
                buffer.append(NBSP)
                position += 1
            elif char == "-" and text.startswith("--", position):
                if text.startswith("---", position):
                    raise WordSourceError("a long dash is not expected in the article")
                buffer.append(EN_DASH)
                position += 2
            elif char == "'":
                buffer.append(APOSTROPHE)
                position += 1
            elif char in "}%&#_^`\"":
                raise WordSourceError(f"character that is not expected: {char!r} in {text[max(0, position - 40):position + 40]!r}")
            elif char.isspace():
                if not buffer or buffer[-1] != " ":
                    buffer.append(" ")
                position += 1
            else:
                buffer.append(char)
                position += 1
        flush()
        return out

    def cite(self, key: str) -> int:
        if key not in self.cites:
            raise WordSourceError(f"citation without a number: {key}")
        return self.cites[key]

    def label(self, name: str) -> str:
        if name not in self.labels:
            raise WordSourceError(f"label without a number: {name}")
        return self.labels[name]

    def math(self, body: str, style: dict[str, bool]) -> list[Span]:
        body = body.strip()
        if re.fullmatch(r"[A-Za-z]", body):
            return [Span(body, **(style | {"italic": True}))]
        raised = re.fullmatch(r"(.*?)\^\{\\mathrm\{([a-z]+)\}\}", body)
        if raised:
            body = raised.group(1)
        text = body.replace(r"\,", THIN).replace(r"\%", "%").replace(r"\Delta", "\u0394").replace("-", MINUS)
        if re.search(r"[\\{}^_A-Za-z]", text):
            raise WordSourceError(f"formula that is not known: ${body}$")
        return ([Span(text, **style)] if text else []) + ([Span(raised.group(2), **(style | {"sup": True}))] if raised else [])


def tidy(spans: list[Span]) -> list[Span]:
    """Spans without the space that opens or closes the text."""
    spans = [span for span in spans if span.text]
    if spans:
        spans[0] = Span(**{**spans[0].__dict__, "text": spans[0].text.lstrip(" ")})
        spans[-1] = Span(**{**spans[-1].__dict__, "text": spans[-1].text.rstrip(" ")})
    return [span for span in spans if span.text]


def plain(spans: list[Span]) -> str:
    return "".join(span.text for span in spans)


# ---------------------------------------------------------------- floats and references


def columns(spec: str) -> list[Column]:
    """Columns of a tabular: ``l``, ``r``, ``c``, or a ragged paragraph of a given width."""
    found: list[Column] = []
    rest = spec.replace("@{}", "")
    pattern = re.compile(r">\{\\raggedright\\arraybackslash\}p\{([^}]+)\}|([lrc])")
    position = 0
    while position < len(rest):
        match = pattern.match(rest, position)
        if not match:
            raise WordSourceError(f"column specification that is not known: {spec}")
        if match.group(2):
            found.append(Column(match.group(2)))
        else:
            width = match.group(1)
            share, mm = re.fullmatch(r"([0-9.]+)\\linewidth", width), re.fullmatch(r"([0-9.]+)mm", width)
            if not share and not mm:
                raise WordSourceError(f"column width that is not known: {width}")
            found.append(Column("l", share=float(share.group(1)) if share else None, mm=float(mm.group(1)) if mm else None))
        position = match.end()
    return found


def table_float(text: str, inline: Inline, number: str) -> TableFloat:
    text = clean(text)
    cols = columns(argument(text, r"\begin{tabular}"))
    body = text[text.index(r"\toprule") + len(r"\toprule"):text.index(r"\bottomrule")]
    header: list[Row] = []
    rows: list[Row] = []
    target, rule = header, False
    for line in (line.strip() for line in body.splitlines()):
        if not line:
            continue
        if line == r"\midrule":
            if target is header:
                target = rows
            else:
                rule = True
            continue
        if line.startswith(r"\cmidrule"):
            spans = [(int(a), int(b)) for a, b in re.findall(r"\\cmidrule\(lr\)\{(\d+)-(\d+)\}", line)]
            if not target or re.sub(r"\\cmidrule\(lr\)\{\d+-\d+\}", "", line).strip():
                raise WordSourceError(f"rule that is not known: {line}")
            target[-1].underlines += spans
            continue
        if not line.endswith(r"\\"):
            raise WordSourceError(f"row of a table that does not end: {line[:80]}")
        cells, column = [], 0
        for raw in re.split(r"(?<!\\)&", line[:-2]):
            raw = raw.strip()
            if raw.startswith(r"\multicolumn"):
                count, after = group(raw, len(r"\multicolumn"))
                alignment, after = group(raw, after)
                content, after = group(raw, after)
                if raw[after:].strip():
                    raise WordSourceError(f"cell that is not known: {raw}")
                cells.append(Cell(tidy(inline.spans(content)), int(count), alignment))
            else:
                cells.append(Cell(tidy(inline.spans(raw)), 1, cols[column].align if column < len(cols) else "l"))
            column += cells[-1].span
        if column != len(cols):
            raise WordSourceError(f"a row has {column} cells for {len(cols)} columns: {line[:80]}")
        target.append(Row(cells, rule_above=rule))
        rule = False
    if not header or not rows:
        raise WordSourceError("a table needs a header and rows")
    return TableFloat(argument(text, r"\label"), number, tidy(inline.spans(argument(text, r"\caption"))), cols, header, rows)


def figure_float(text: str, inline: Inline, number: str, paper: Path) -> FigureFloat:
    text = clean(text)
    image = re.search(r"\\includegraphics\[width=\\linewidth\]\{([^}]+)\}", text)
    if not image:
        raise WordSourceError("a figure without its file")
    return FigureFloat(argument(text, r"\label"), number, tidy(inline.spans(argument(text, r"\caption"))), paper / image.group(1))


DOI = re.compile(r"doi: \\href\{([^}]+)\}\{\\nolinkurl\{[^}]+\}\}")


def reference_list(text: str, inline: Inline) -> list[Reference]:
    """Entries of the generated reference list; a DOI becomes the address that the template of the journal prints."""
    found = []
    for line in clean(text).splitlines():
        entry = re.match(r"\\bibitem\{([^}]+)\} (.*)", line)
        if not entry:
            continue
        spans: list[Span] = []
        for index, part in enumerate(DOI.split(entry.group(2))):
            spans += [Span(part, url=part)] if index % 2 else inline.spans(part)
        found.append(Reference(entry.group(1), len(found) + 1, [span for span in spans if span.text]))
    return found


# ---------------------------------------------------------------- the article


def numbered(paper: Path, sources: dict[str, str]) -> tuple[list[tuple], dict[str, str]]:
    """Raw blocks of the sections, in order, and the number of each label."""
    blocks: list[tuple] = []
    labels: dict[str, str] = {}
    section = subsection = table = figure = 0
    paragraph: list[str] = []

    def close() -> None:
        if paragraph and "".join(paragraph).strip():
            blocks.append(("paragraph", "\n".join(paragraph)))
        paragraph.clear()

    for name in SECTION_FILES:
        items: list[list[str]] | None = None
        for line in sources[name].splitlines():
            stripped = line.strip()
            heading = re.fullmatch(r"\\(section|subsection)\{([^{}]+)\}\\label\{([^}]+)\}", stripped)
            included = re.fullmatch(r"\\input\{([^}]+)\}", stripped)
            if items is not None:
                if stripped.startswith(r"\item "):
                    items.append([stripped[len(r"\item "):]])
                elif stripped == r"\end{itemize}":
                    blocks.append(("items", ["\n".join(item) for item in items]))
                    items = None
                elif items and stripped:
                    items[-1].append(stripped)
                elif stripped:
                    raise WordSourceError(f"text of a list before its first item: {stripped[:60]}")
            elif not stripped:
                close()
            elif heading:
                close()
                if heading.group(1) == "section":
                    section, subsection = section + 1, 0
                    number = str(section)
                else:
                    subsection += 1
                    number = f"{section}.{subsection}"
                labels[heading.group(3)] = number
                blocks.append(("heading", 1 if heading.group(1) == "section" else 2, number, heading.group(2), heading.group(3)))
            elif included:
                close()
                content = (paper / f"{included.group(1)}.tex").read_text(encoding="utf-8")
                label = argument(clean(content), r"\label")
                if r"\begin{figure}" in content:
                    figure += 1
                    labels[label] = str(figure)
                    blocks.append(("figure", content, str(figure)))
                elif r"\begin{table}" in content:
                    table += 1
                    labels[label] = str(table)
                    blocks.append(("table", content, str(table)))
                else:
                    raise WordSourceError(f"included file that is neither a table nor a figure: {included.group(1)}")
            elif re.fullmatch(r"\\begin\{itemize\}(\[[^\]]*\])?", stripped):
                close()
                items = []
            elif re.fullmatch(r"\\markposition\{[^}]+\}|\\FloatBarrier", stripped):
                pass                                    # marks of the LaTeX build, nothing to print
            else:
                paragraph.append(line)
        if items is not None:
            raise WordSourceError(f"{name}: a list that does not end")
        close()
    return blocks, labels


def declarations(text: str, inline: Inline) -> tuple[str, list[tuple[str, list[Span]]]]:
    title = re.search(r"\\section\*\{\\texorpdfstring\{\\normalsize ([A-Z]+)\}\{[A-Za-z]+\}\}", text)
    if not title:
        raise WordSourceError("the heading of the declarations was not found")
    first, *pieces = declaration_pieces(text.replace(title.group(0), ""))
    if first.strip():
        raise WordSourceError(f"text of the declarations that is not read: {first.strip()[:80]!r}")
    entries = [(heading, tidy(inline.spans(body))) for heading, body in zip(pieces[0::2], pieces[1::2])]
    empty = [heading for heading, spans in entries if not spans]
    if empty or not entries:
        raise WordSourceError(f"declarations without a text: {empty}")
    return title.group(1), entries


def declaration_pieces(text: str) -> list[str]:
    """What stands before the first declaration, then heading and text of each: a declaration starts at a bold
    heading that ends with a period; its text is a marker to confirm or, once the author has validated it, plain text."""
    text = re.sub(r"\\noindent|\\begingroup\\small\\setlength\{\\parskip\}\{1pt\}|\\endgroup", " ", text)
    return re.split(r"\\textbf\{([^{}]+\.)\}", text)


def highlights(text: str, inline: Inline) -> list[list[Span]]:
    """Items of the highlights: one list, and nothing else in the file."""
    found = re.fullmatch(r"\s*\\begin\{itemize\}(?:\[[^\]]*\])?(.*)\\end\{itemize\}\s*", text, re.DOTALL)
    if not found:
        raise WordSourceError("the highlights are not one list and nothing else")
    first, *items = re.split(r"\\item(?![A-Za-z])", found.group(1))
    if first.strip() or not items:
        raise WordSourceError("the list of the highlights has text before its first item, or no item")
    return [tidy(inline.spans(item)) for item in items]


def read(paper: Path, highlights_file: Path | None = None) -> Article:
    """The article, from the sources under ``paper`` (the folder of ``main.tex``). ``highlights_file`` is the source
    of the highlights that the template of the journal asks for; it is not a part of the LaTeX article."""
    def source(name: str) -> str:
        return (paper / name).read_text(encoding="utf-8")

    for name in ("main.aux", "supplement.aux"):
        if not (paper / name).is_file():
            raise FileNotFoundError(f"{paper / name} is missing: run `make paper` first (the numbers of the labels are read in it)")
    main_tex = references.uncomment(source("main.tex"))
    included = re.findall(r"\\input\{sections/([^}]+)\}", main_tex)
    if included != ["abstract", *SECTION_FILES, "declarations"]:
        raise WordSourceError(f"main.tex includes sections that this module does not expect: {included}")
    sources = {name: clean(source(f"sections/{name}.tex")) for name in included}
    values = macro_values(source("generated/numbers.tex"), source("generated/literature.tex"))
    keys = references.cited_keys(references.document_texts(paper, "main"))
    cites = {key: index + 1 for index, key in enumerate(keys)}
    blocks, labels = numbered(paper, sources)
    printed = aux_labels(source("main.aux"))
    different = {label: (number, printed.get(label)) for label, number in labels.items() if printed.get(label) != number}
    if different:
        raise WordSourceError(f"numbers that differ from those of LaTeX (label: here, main.aux): {different}")
    supplement = {label: number for label, number in aux_labels(source("supplement.aux")).items() if label not in labels}
    inline = Inline(values, cites, labels | supplement)

    body: list[Heading | Paragraph | Items | TableFloat | FigureFloat] = []
    for block in blocks:
        if block[0] == "heading":
            body.append(Heading(block[1], block[2], block[3], block[4]))
        elif block[0] == "paragraph":
            body.append(Paragraph(tidy(inline.spans(block[1]))))
        elif block[0] == "items":
            body.append(Items([tidy(inline.spans(item)) for item in block[1]]))
        elif block[0] == "table":
            body.append(table_float(block[1], inline, block[2]))
        else:
            body.append(figure_float(block[1], inline, block[2], paper))

    preamble = clean(source("preamble.tex"))
    abstract = [chunk.strip() for chunk in re.split(r"\n\s*\n", sources["abstract"]) if chunk.strip()]
    if len(abstract) != 4 or abstract[0] != r"\noindent\textbf{ABSTRACT}\par" or r"\textbf{Keywords:}" not in abstract[2]:
        raise WordSourceError("the abstract does not have its four parts (heading, text, keywords, abstract in Persian)")
    listed = reference_list(source("generated/references.tex"), inline)
    if [reference.key for reference in listed] != keys:
        raise WordSourceError("the reference list is not in the order of the citations: run `make paper`")
    title, entries = declarations(sources["declarations"], inline)
    corresponding = argument(preamble, r"\newcommand{\papercorresponding}")
    return Article(
        title=plain(tidy(inline.spans(argument(preamble, r"\newcommand{\papertitle}")))),
        authors=tidy(inline.spans(argument(preamble, r"\newcommand{\paperauthors}"))),
        affiliation=plain(tidy(inline.spans(argument(preamble, r"\newcommand{\paperaffiliation}")))),
        email=argument(corresponding, r"\nolinkurl"),
        abstract=tidy(inline.spans(abstract[1])),
        keywords=[" ".join(word.split()) for word in lint.keywords(source("sections/abstract.tex"))],
        persian=tidy(inline.spans(abstract[3])),
        blocks=body, declarations_title=title, declarations=entries, references=listed, labels=labels | supplement,
        highlights=highlights(clean(highlights_file.read_text(encoding="utf-8")), inline) if highlights_file else [])
