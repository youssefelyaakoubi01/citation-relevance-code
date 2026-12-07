"""Word version of the article in the template of the journal (phase R10, part D of the submission).

    python -m citation_relevance.paper.word          # paper/word/main_ije.docx, its rendering, paper/word/report.json

The template of the journal is read as data: it is opened as XML (python-docx), nothing in it is executed, and only the
file written here is ever opened by LibreOffice (with a throwaway profile). The article comes from the LaTeX sources
through ``word_source`` (no number is typed); margins, columns, headers, footers and the format of each kind of
paragraph are those of the template, read in its sample paragraphs: a sample that is not found raises
``TemplateError`` (the template changed). The template carries the running headers of several other papers: the one
that is kept is the header whose volume and year are those of its first page, the first section states it once and the
other sections inherit it, so that every page shows it whichever section it starts in (phase R12). What the template asks for and the article does not have is kept with its
heading and a red ``[TO PROVIDE: …]``, except the graphical abstract, whose block receives the image drawn by
``graphical`` (paper/figures/graphical_abstract.pdf, converted to PNG like the figures); nothing of the article is cut, which ``check`` verifies on the written file by a
path that does not use the document model (``lint.expanded`` on the LaTeX sources)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import tempfile
import zipfile
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Emu, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from lxml import etree

from citation_relevance.paper import lint, references
from citation_relevance.paper import word_source as ws
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger(__name__)

# Start of the sample paragraph of each kind in the template of the journal (spelling of the template kept).
LOCATORS = {
    "title": "Title must be Times New Roman",
    "authors": "Authors name must be",
    "affiliation": "Authors affiliation must be",
    "history": "Paper history:",
    "keywords_label": "Keywords",
    "keyword": "must be Cambria 7",
    "abstract_label": "ABSTRACT",
    "abstract": "English Abstarct",
    "graphical": "Must be a high qulaity",
    "highlights": "Highlights",
    "highlight": "Highlight 1",
    "nomenclature": "If your paper have nomenclature",
    "section": "1. INTRODUCTION",
    "first": "The body of the manuscript must be formatted",
    "next": "The standard manuscript length for IJE is",
    "subsection": "1. 1.",
    "table_caption": "TABLE 1.",
    "figure_caption": "Figure 1.",
    "declaration": "Acknowledgements",
    "references": "REFERENCES",
    "reference": "Argimbaev K",
    "persian": "Persian Abstract",
}
# Samples whose text must not be left in the written file (the others are headings that the file keeps).
SAMPLES = ("title", "authors", "affiliation", "keyword", "abstract", "graphical", "highlight", "nomenclature", "first", "next", "reference")
HISTORY = ("Received in revised form", "Received", "Accepted")      # labels kept, the dates of another paper removed
STANDARD_LENGTH = re.compile(r"standard manuscript length for IJE is (\d+) pages")
TO_PROVIDE = "[TO PROVIDE: {}]"
GRAPHICAL = "graphical abstract"     # key of its image among the images of a file: it is not a figure of the article
GRAPHICAL_TITLE = "Graphical Abstract"
RUN_IN_GAP = " " * 7                 # the template separates the title of a subsection from its text by seven spaces
SMALL, CELL_MARGIN, CODE_FONT = Pt(7), 40, "Courier New"
NOTE_STYLE = "FootnoteReference"
SECTION_ONLY_FIRST = ("w:headerReference", "w:footerReference", "w:titlePg", "w:pgNumType")
HEADER_KINDS = ("first", "default", "even")     # the first section of the template states the three, and « titlePg »
JOURNAL_LINE = "IJE TRANSACTIONS"               # start of the header of the first page: transactions, volume, issue, date
RUNNING_HEADER = re.compile(r"^(?P<author>.+?) et al\. ?/ ?(?P<journal>.+)$")
EXTENDED_PROPERTIES = "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}"


class TemplateError(ValueError):
    """The template is not the one this module was written for."""


class WordCheckError(RuntimeError):
    """The written file does not hold what the LaTeX sources hold."""


def text_of(element: Any) -> str:
    return "".join(node.text or "" for node in element.iter(qn("w:t")))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- formats read in the template


@dataclass
class Proto:
    """Format of a sample paragraph: its properties and those of each of its runs of text."""

    ppr: Any
    rprs: list[Any]


def proto(paragraph: Any) -> Proto:
    ppr = deepcopy(paragraph.find(qn("w:pPr")))
    if ppr is not None:
        for sect in ppr.findall(qn("w:sectPr")):
            ppr.remove(sect)
    return Proto(ppr, [deepcopy(run.find(qn("w:rPr"))) for run in paragraph.iter(qn("w:r")) if text_of(run)])


def styled(run: Any, span: ws.Span) -> None:
    font = Run(run, None).font
    if span.italic:
        font.italic = True
    if span.bold:
        font.bold = True
    if span.sup:
        font.superscript = True
    if span.red:
        font.color.rgb = RGBColor(0xFF, 0x00, 0x00)
    if span.code:
        font.name = CODE_FONT
    if span.small:
        font.size = SMALL


def make_run(rpr: Any, text: str, span: ws.Span | None = None) -> Any:
    run = OxmlElement("w:r")
    if rpr is not None:
        run.append(deepcopy(rpr))
    Run(run, None).text = text
    if span is not None:
        styled(run, span)
    return run


def make_paragraph(ppr: Any, runs: list[Any] | tuple[Any, ...] = ()) -> Any:
    paragraph = OxmlElement("w:p")
    if ppr is not None:
        paragraph.append(deepcopy(ppr))
    for run in runs:
        paragraph.append(run)
    return paragraph


def fill(paragraph: Any, runs: list[Any]) -> None:
    """Replace the text of a paragraph of the template, its properties kept."""
    for child in list(paragraph):
        if child.tag in (qn("w:r"), qn("w:hyperlink"), qn("w:proofErr")):
            paragraph.remove(child)
    for run in runs:
        paragraph.append(run)


def set_text(run: Any, text: str) -> None:
    Run(run, None).text = text


def is_blank(element: Any) -> bool:
    """A paragraph with no text, no drawing and no section break."""
    if element.tag != qn("w:p") or text_of(element).strip():
        return False
    return not any(element.iter(qn("w:drawing"), qn("w:pict"), qn("w:object"), qn("w:sectPr"), qn("w:br")))


class Template:
    """The template of the journal, and the formats of its sample paragraphs."""

    def __init__(self, path: Path):
        self.path = path
        self.document = Document(str(path))
        self.part = self.document.part
        self.body = self.document.element.body
        text = text_of(self.body)
        length = STANDARD_LENGTH.search(text)
        self.standard_pages = int(length.group(1)) if length else None

        self.title, self.authors, self.affiliation = (proto(self.find(key)) for key in ("title", "authors", "affiliation"))
        self.keyword, self.abstract = proto(self.find("keyword")), proto(self.find("abstract"))
        self.section, self.first, self.next = (proto(self.find(key)) for key in ("section", "first", "next"))
        self.subsection = proto(self.find("subsection"))
        self.table_caption, self.figure_caption = proto(self.find("table_caption")), proto(self.find("figure_caption"))
        self.item = proto(self.find("highlight"))               # the only sample list of the template, in the size of the body
        table = self.find("table_caption").getnext()
        if table is None or table.tag != qn("w:tbl") or len(table.findall(qn("w:tr"))) < 2:
            raise TemplateError("the sample table does not follow its caption in the template")
        rows = table.findall(qn("w:tr"))
        self.table_pr = deepcopy(table.find(qn("w:tblPr")))
        self.header_cell, self.body_cell = proto(next(rows[0].iter(qn("w:p")))), proto(next(rows[1].iter(qn("w:p"))))
        heading = self.find("declaration")
        self.declaration_heading = proto(heading)
        self.declaration_text = proto(self.following(heading))
        self.references_heading, self.reference = proto(self.find("references")), proto(self.find("reference"))
        if len(self.reference.rprs) < 2 or len(self.subsection.rprs) < 2 or len(self.table_caption.rprs) < 2:
            raise TemplateError("a sample paragraph of the template lost one of its two formats")
        note = next((run for run in self.body.iter(qn("w:r")) if run.find(qn("w:footnoteReference")) is not None), None)
        if note is None:
            raise TemplateError("the template has no footnote for the corresponding author")
        self.note_run = deepcopy(note)
        sects = [sect for sect in self.body.iter(qn("w:sectPr"))]
        start = self.find("section")
        self.body_end = next((p for p in start.itersiblings() if p.tag == qn("w:p") and p.find(f"{qn('w:pPr')}/{qn('w:sectPr')}") is not None), None)
        if self.body_end is None or len(sects) < 4:
            raise TemplateError("the sections of the template were not found")
        self.body_sect = self.body_end.find(f"{qn('w:pPr')}/{qn('w:sectPr')}")
        size, margins = self.body_sect.find(qn("w:pgSz")), self.body_sect.find(qn("w:pgMar"))
        self.text_width = int(size.get(qn("w:w"))) - int(margins.get(qn("w:left"))) - int(margins.get(qn("w:right")))
        self.text_area = [int(margins.get(qn("w:top"))) / 20, (int(size.get(qn("w:h"))) - int(margins.get(qn("w:bottom")))) / 20]   # points from the top

    def find(self, key: str, scope: Any = None) -> Any:
        start = LOCATORS[key]
        for paragraph in (self.body if scope is None else scope).iter(qn("w:p")):
            if text_of(paragraph).strip().startswith(start):
                return paragraph
        raise TemplateError(f"the template has no paragraph that starts with {start!r} ({key}): it is not the template "
                            "this module was written for")

    @staticmethod
    def following(paragraph: Any) -> Any:
        """Next paragraph with text."""
        for sibling in paragraph.itersiblings():
            if sibling.tag == qn("w:p") and text_of(sibling).strip():
                return sibling
        raise TemplateError("a heading of the template has no text after it")

    def heading(self, title: str) -> Any:
        """Heading of a block of the template (acknowledgements, ethics, …), by its title."""
        for paragraph in self.body.iter(qn("w:p")):
            if text_of(paragraph).strip() == title:
                return paragraph
        raise TemplateError(f"the template has no block named {title!r}")


# ---------------------------------------------------------------- writing


def runs_of(spans: list[ws.Span], rpr: Any, part: Any = None, link_rpr: Any = None) -> list[Any]:
    runs = []
    for span in spans:
        if span.url:
            link = parse_xml(f'<w:hyperlink {nsdecls("w", "r")} r:id="{part.relate_to(span.url, RT.HYPERLINK, is_external=True)}" w:history="1"/>')
            link.append(make_run(link_rpr, span.text))
            runs.append(link)
        else:
            runs.append(make_run(rpr, span.text, span))
    return runs


def red(text: str) -> list[ws.Span]:
    return [ws.Span(text, red=True)]


def section_properties(sect: Any, columns: int) -> Any:
    """Section properties of a part of the body: those of the template, in one or two columns. Headers, footers and
    page numbering are stated once, by the first section of the file; every other section inherits them."""
    copy = deepcopy(sect)
    for tag in SECTION_ONLY_FIRST:
        for child in copy.findall(qn(tag)):
            copy.remove(child)
    if columns == 1:
        cols = copy.find(qn("w:cols"))
        for name in list(cols.attrib):
            del cols.attrib[name]
        for child in list(cols):
            cols.remove(child)
        cols.set(qn("w:space"), "720")
    return copy


def thin_paragraph(half_points: int, exact: bool = False) -> Any:
    """An empty paragraph of a given size: a gap after a float, or the carrier of a break (one point, exact height)."""
    height = f' w:line="{half_points * 10}" w:lineRule="exact"' if exact else ""
    return parse_xml(f'<w:p {nsdecls("w")}><w:pPr><w:bidi w:val="0"/><w:spacing w:before="0" w:after="0"{height}/>'
                     f'<w:rPr><w:sz w:val="{half_points}"/><w:szCs w:val="{half_points}"/></w:rPr></w:pPr></w:p>')


def framed(elements: list[Any], width: int) -> Any:
    """Elements in the single cell of a table without borders whose row cannot be cut by a page. Used only to measure:
    Word keeps a table whose paragraphs are « keep with next » on one page, LibreOffice does not, and this frame makes
    LibreOffice lay the table out as Word does."""
    frame = parse_xml(
        f'<w:tbl {nsdecls("w")}><w:tblPr><w:tblW w:w="{width}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar>'
        '<w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr>'
        f'<w:tblGrid><w:gridCol w:w="{width}"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>'
        f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr></w:tc></w:tr></w:tbl>')
    cell = next(frame.iter(qn("w:tc")))
    for element in elements:
        cell.append(element)
    cell.append(thin_paragraph(2, exact=True))
    return frame


def attach(paragraph: Any, sect: Any) -> None:
    ppr = paragraph.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        paragraph.insert(0, ppr)
    ppr.append(sect)


def column_widths(table: ws.TableFloat, total: int) -> list[int]:
    """Width of each column: the widths that LaTeX states, the rest in proportion to the longest unbreakable text."""
    count = len(table.columns)
    if all(column.mm for column in table.columns):
        weights = [column.mm for column in table.columns]
    else:
        need = [2.0] * count
        for rows, whole in ((table.header, False), (table.rows, True)):
            for row in rows:
                position = 0
                for cell in row.cells:
                    text = ws.plain(cell.spans)
                    if cell.span == 1 and text:
                        longest = len(text) if whole else max(len(word) for word in text.split())
                        need[position] = max(need[position], longest * (1.0 if whole else 1.15))
                    position += cell.span
        stated = sum(column.share or 0 for column in table.columns)
        free = sum(need[index] + 1.5 for index, column in enumerate(table.columns) if not column.share)
        weights = [column.share if column.share else (1 - stated) * (need[index] + 1.5) / free
                   for index, column in enumerate(table.columns)]
    widths = [int(total * weight / sum(weights)) for weight in weights]
    widths[-1] += total - sum(widths)
    return widths


def borders(top: bool, bottom: bool) -> Any:
    lines = "".join(f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
                    for side, wanted in (("top", top), ("bottom", bottom)) if wanted)
    return parse_xml(f'<w:tcBorders {nsdecls("w")}>{lines}</w:tcBorders>')


def make_table(table: ws.TableFloat, template: Template) -> Any:
    """A table with the three rules of the sample table of the template, on the whole width of the text."""
    widths = column_widths(table, template.text_width)
    element = OxmlElement("w:tbl")
    properties = deepcopy(template.table_pr)
    look = properties.find(qn("w:tblLook"))
    extra = parse_xml(f'<w:tblPr {nsdecls("w")}><w:tblLayout w:type="fixed"/><w:tblCellMar>'
                      f'<w:left w:w="{CELL_MARGIN}" w:type="dxa"/><w:right w:w="{CELL_MARGIN}" w:type="dxa"/></w:tblCellMar></w:tblPr>')
    for child in list(extra):
        if look is not None:
            look.addprevious(child)
        else:
            properties.append(child)
    element.append(properties)
    grid = OxmlElement("w:tblGrid")
    for width in widths:
        column = OxmlElement("w:gridCol")
        column.set(qn("w:w"), str(width))
        grid.append(column)
    element.append(grid)
    last_header = len(table.header) - 1
    for index, row in enumerate([*table.header, *table.rows]):
        in_header = index <= last_header
        tr = OxmlElement("w:tr")
        tr.append(parse_xml(f'<w:trPr {nsdecls("w")}><w:cantSplit/><w:jc w:val="center"/></w:trPr>'))
        position = 0
        for cell in row.cells:
            first, last = position + 1, position + cell.span
            under = index == last_header or any(a <= first and last <= b for a, b in row.underlines)
            tc = OxmlElement("w:tc")
            tc_pr = OxmlElement("w:tcPr")
            width = OxmlElement("w:tcW")
            width.set(qn("w:w"), str(sum(widths[position:position + cell.span])))
            width.set(qn("w:type"), "dxa")
            tc_pr.append(width)
            if cell.span > 1:
                span = OxmlElement("w:gridSpan")
                span.set(qn("w:val"), str(cell.span))
                tc_pr.append(span)
            if row.rule_above or (in_header and under and ws.plain(cell.spans)) or index == last_header:
                tc_pr.append(borders(row.rule_above, in_header and under))
            tc_pr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
            tc.append(tc_pr)
            sample = template.header_cell if in_header else template.body_cell
            paragraph = make_paragraph(sample.ppr, runs_of(cell.spans, sample.rprs[0]))
            form = Paragraph(paragraph, None).paragraph_format
            form.alignment = WD_ALIGN_PARAGRAPH.LEFT if cell.align == "l" and cell.span == 1 else WD_ALIGN_PARAGRAPH.CENTER
            if index < len(table.header) + len(table.rows) - 1:          # a table is not cut by a page
                form.keep_with_next = True
            tc.append(paragraph)
            tr.append(tc)
            position += cell.span
        element.append(tr)
    return element


class Body:
    """Elements of the body, in two columns, with each run of floats in a part of one column between two section breaks."""

    def __init__(self, template: Template, frame_tables: bool = False):
        self.template, self.elements, self.wide, self.parts, self.frame_tables = template, [], False, 0, frame_tables

    def add(self, element: Any) -> Any:
        self.elements.append(element)
        return element

    def break_section(self, columns: int) -> Any:
        self.parts += 1
        return section_properties(self.template.body_sect, columns)

    def text(self) -> None:
        """What follows is text in two columns."""
        if self.wide:
            self.add(thin_paragraph(12))
            closing = thin_paragraph(2, exact=True)
            attach(closing, self.break_section(1))
            self.add(closing)
            self.wide = False

    def float(self) -> bool:
        """What follows is a float on the whole width; true when it opens a run of floats."""
        if self.wide:
            return False
        if not self.elements or self.elements[-1].tag != qn("w:p"):
            raise ws.WordSourceError("a float needs a paragraph before it")
        attach(self.elements[-1], self.break_section(2))
        self.wide = True
        return True

    def blank(self) -> None:
        if self.elements and not is_blank(self.elements[-1]) and not self.wide:
            closing = self.elements[-1].find(f"{qn('w:pPr')}/{qn('w:sectPr')}")
            if closing is None or text_of(self.elements[-1]).strip():
                self.add(make_paragraph(self.template.first.ppr))


def heading_number(number: str) -> str:
    return " ".join(f"{part}." for part in number.split("."))


def write_body(article: ws.Article, template: Template, images: dict[str, Path], order: list[dict[str, str]],
               frame_tables: bool = False) -> Body:
    t, body = template, Body(template, frame_tables)
    document_body = t.document._body
    pending: ws.Heading | None = None
    indent = False
    for index, block in enumerate(article.blocks):
        if isinstance(block, ws.Heading) and block.level == 1:
            body.text()
            body.blank()
            body.add(make_paragraph(t.section.ppr, [make_run(t.section.rprs[0], f"{heading_number(block.number)} {block.title.upper()}")]))
            body.blank()
            indent = False
        elif isinstance(block, ws.Heading):
            following = article.blocks[index + 1] if index + 1 < len(article.blocks) else None
            if not isinstance(following, ws.Paragraph):
                raise ws.WordSourceError(f"subsection {block.number} does not open on a paragraph")
            pending = block
        elif isinstance(block, ws.Paragraph):
            body.text()
            runs = runs_of(block.spans, t.first.rprs[0])
            if pending:
                body.blank()
                title = make_run(t.subsection.rprs[0], f"{heading_number(pending.number)} {pending.title}{RUN_IN_GAP}")
                body.add(make_paragraph(t.subsection.ppr, [title, *runs]))
                pending = None
            else:
                body.add(make_paragraph(t.next.ppr if indent else t.first.ppr, runs))
            indent = True
        elif isinstance(block, ws.Items):
            body.text()
            for item in block.items:
                body.add(make_paragraph(t.item.ppr, runs_of(item, t.item.rprs[0])))
            indent = True
        elif isinstance(block, ws.TableFloat):
            body.float()
            label = make_run(t.table_caption.rprs[0], f"TABLE {block.number}.")
            caption = make_paragraph(t.table_caption.ppr, [label, make_run(t.table_caption.rprs[1], " "), *runs_of(block.caption, t.table_caption.rprs[1])])
            form = Paragraph(caption, document_body).paragraph_format
            form.space_before, form.keep_with_next = Pt(6), True
            if body.frame_tables:
                body.add(framed([caption, make_table(block, t)], t.text_width))
            else:
                body.add(caption)
                body.add(make_table(block, t))
        else:
            body.float()
            picture = body.add(make_paragraph(t.figure_caption.ppr))
            Paragraph(picture, document_body).paragraph_format.space_before = Pt(6)
            Paragraph(picture, document_body).paragraph_format.keep_with_next = True
            # LaTeX includes each figure at the width of the line: here, the width of the text
            Paragraph(picture, document_body).add_run().add_picture(str(images[block.label]), width=Emu(t.text_width * 635))
            label = make_run(t.figure_caption.rprs[0], f"Figure {block.number}.")
            body.add(make_paragraph(t.figure_caption.ppr, [label, make_run(t.figure_caption.rprs[1], " "), *runs_of(block.caption, t.figure_caption.rprs[1])]))
    if pending:
        raise ws.WordSourceError("the article ends on a heading")

    # Declarations: the texts of the article in the blocks of the template, in its order and under its headings (the
    # template has no heading above them); a block of the template that the article does not have keeps its heading
    # and says what is to be provided; a declaration that the template does not have keeps the heading of the article.
    body.text()
    ours = dict(article.declarations)
    used = []
    for entry, title in zip(order, declaration_titles(order)):
        if "ours" in entry:
            if entry["ours"] not in ours:
                raise ws.WordSourceError(f"the article has no declaration named {entry['ours']!r} (paper.word.declarations)")
            used.append(entry["ours"])
            spans = ours[entry["ours"]]
        else:
            spans = red(TO_PROVIDE.format(title))
        if "template" in entry:
            t.heading(entry["template"])                           # the block exists in the template
        body.blank()
        body.add(make_paragraph(t.declaration_heading.ppr, [make_run(t.declaration_heading.rprs[0], title)]))
        body.blank()
        body.add(make_paragraph(t.declaration_text.ppr, runs_of(spans, t.declaration_text.rprs[0])))
    if sorted(used) != sorted(ours):
        raise ws.WordSourceError(f"paper.word.declarations does not place every declaration of the article once: {sorted(ours)}")

    body.blank()
    body.add(make_paragraph(t.references_heading.ppr, [make_run(t.references_heading.rprs[0], text_of(t.find("references")).strip())]))
    body.blank()
    for reference in article.references:
        body.add(make_paragraph(t.reference.ppr, runs_of(reference.spans, t.reference.rprs[0], t.part, t.reference.rprs[-1])))
    return body


def declaration_titles(order: list[dict[str, str]]) -> list[str]:
    """Heading of each block of the declarations: that of the template when the block is one of its blocks, that of
    the article otherwise."""
    return [entry.get("template") or entry["ours"].rstrip(".") for entry in order]


def corresponding_author(article: ws.Article) -> str:
    stars = [index for index, span in enumerate(article.authors) if span.sup]
    if len(stars) != 1 or article.authors[stars[0]].text != "*" or stars[0] == 0:
        raise ws.WordSourceError("one author, and only one, is expected to carry the star of the corresponding author")
    return article.authors[stars[0] - 1].text.split(",")[-1].strip()


def write_front(article: ws.Article, template: Template, graphical: Path | None = None) -> None:
    t = template
    fill(t.find("title"), [make_run(t.title.rprs[0], article.title)])
    corresponding_author(article)
    runs = []
    for span in article.authors:
        if span.sup:                                    # the star is the mark of the footnote of the template
            mark = deepcopy(t.note_run)
            mark.find(qn("w:footnoteReference")).set(qn("w:customMarkFollows"), "1")
            star = OxmlElement("w:t")
            star.text = span.text
            mark.append(star)
            runs.append(mark)
        else:
            runs.append(make_run(t.authors.rprs[0], span.text))
    fill(t.find("authors"), runs)
    fill(t.find("affiliation"), [make_run(t.affiliation.rprs[0], article.affiliation)])

    # Paper history: the labels stay, the dates of another paper go (the journal fills them).
    labels = t.find("keywords_label")
    for paragraph in t.find("history").itersiblings():
        if paragraph is labels:
            break
        text = text_of(paragraph).strip()
        if paragraph.tag == qn("w:p") and text:
            label = next((label for label in HISTORY if text.startswith(label)), None)
            if label is None:
                raise TemplateError(f"line of the paper history that is not known: {text!r}")
            fill(paragraph, [make_run(proto(paragraph).rprs[0], label)])

    sample = t.find("keyword")
    for extra in list(sample.itersiblings()):
        if not is_blank(extra):
            break
        extra.getparent().remove(extra)
    for word in article.keywords:
        sample.addprevious(make_paragraph(t.keyword.ppr, [make_run(t.keyword.rprs[0], word)]))
    sample.getparent().remove(sample)

    # The abstract opens the second column of its section: a column break, where the template counts on empty lines.
    # The break is alone in a paragraph of one point: Word then starts the column one point lower, and LibreOffice,
    # which applies such a break to the next paragraph, starts it on the heading as well.
    heading = t.find("abstract_label")
    heading.addprevious(parse_xml(
        f'<w:p {nsdecls("w")}><w:pPr><w:bidi w:val="0"/><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'
        '<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr><w:br w:type="column"/></w:r></w:p>'))
    abstract = t.find("abstract")
    fill(abstract, runs_of(article.abstract, t.abstract.rprs[0]))
    for extra in list(abstract.itersiblings())[1:]:
        if not is_blank(extra):
            break
        extra.getparent().remove(extra)

    sample = t.find("graphical")
    if graphical is None:
        fill(sample, runs_of(red(TO_PROVIDE.format(f"{GRAPHICAL_TITLE}, PNG or TIFF")), proto(sample).rprs[0]))
    else:                                           # the image in the place of the sample, at the width of the text
        fill(sample, [])
        Paragraph(sample, t.document._body).add_run().add_picture(str(graphical), width=Emu(t.text_width * 635))
        # The image is taller than what the abstract leaves of the first page: the block starts the next page, so that
        # its title is never left alone under the abstract (a renderer may ignore "keep with next" inside a table).
        block = next(sample.iterancestors(qn("w:tbl")))
        before = block.getprevious()
        if before is None or before.tag != qn("w:p") or not is_blank(before) or before.find(f"{qn('w:pPr')}/{qn('w:sectPr')}") is not None:
            before = OxmlElement("w:p")
            block.addprevious(before)
        Paragraph(before, t.document._body).paragraph_format.page_break_before = True
    sample = t.find("highlight")
    for extra in list(sample.itersiblings()):
        if not re.match(r"Highlight \d", text_of(extra).strip()):
            break
        extra.getparent().remove(extra)
    if article.highlights:                          # one item of the sample list for each highlight of the sources
        for spans in article.highlights:
            sample.addprevious(make_paragraph(t.item.ppr, runs_of(spans, t.item.rprs[0])))
        sample.getparent().remove(sample)
    else:
        fill(sample, runs_of(red(TO_PROVIDE.format(text_of(t.find("highlights")).strip() + ", 1 to 5")), t.item.rprs[0]))

    instruction = t.find("nomenclature")                 # optional block, the article has no nomenclature
    table = instruction.getnext()
    if table is None or table.tag != qn("w:tbl"):
        raise TemplateError("the sample nomenclature does not follow its instruction")
    for element in (instruction, table):
        element.getparent().remove(element)

    table = next((tbl for tbl in t.body.iter(qn("w:tbl")) if text_of(tbl).strip().startswith(LOCATORS["persian"])), None)
    if table is None:
        raise TemplateError("the template has no table for the abstract in Persian")
    paragraphs = [p for p in table.iter(qn("w:p")) if text_of(p).strip()]
    if len(paragraphs) != 3:
        raise TemplateError("the table of the abstract in Persian does not have its three lines")
    paragraphs[2].addprevious(make_paragraph(t.first.ppr, runs_of(article.persian, t.first.rprs[0])))
    paragraphs[2].getparent().remove(paragraphs[2])


def spaced(text: str) -> str:
    """Text with single spaces: the headers of the template separate their fields by one or two spaces."""
    return " ".join(text.split())


def stated_parts(part: Any, sect: Any, tag: str) -> dict[str, Any]:
    """Header or footer parts that a section states, by kind (first, default, even)."""
    return {reference.get(qn("w:type")): part.related_parts[reference.get(qn("r:id"))] for reference in sect.findall(qn(tag))}


def first_section(template: Template) -> Any:
    """The section of the first page: the only one that states headers and footers in the written file."""
    sect = next(template.body.iter(qn("w:sectPr")))
    headers = stated_parts(template.part, sect, "w:headerReference")
    if sect.find(qn("w:titlePg")) is None or sorted(headers) != sorted(HEADER_KINDS):
        raise TemplateError("the first section of the template does not state a header of the first page and the two "
                            "running headers")
    return sect


def write_headers(template: Template, running_author: str) -> dict[str, str]:
    """Running headers of the template of the year, on every page after the first.

    The template carries the headers of several other papers (other transactions, volumes and years, some with a page
    number), and which one a page shows depends on the section it starts in and on the program that lays it out. The
    header kept is the one whose journal line is that of the header of the first page; it replaces the two running
    headers of the first section, with the first author of the article. The header of the first page is not touched."""
    part, sect = template.part, first_section(template)
    stated = stated_parts(part, sect, "w:headerReference")
    journal = spaced(text_of(stated["first"].element))
    if not journal.startswith(JOURNAL_LINE):
        raise TemplateError(f"the header of the first page of the template does not start with {JOURNAL_LINE!r}: {journal!r}")

    body = list(stated_parts(part, template.body_sect, "w:headerReference").values())      # the header of the body first
    others = [rel.target_part for rel in part.rels.values() if rel.reltype == RT.HEADER and rel.target_part not in body]
    model = None
    for candidate in [*body, *others]:
        for paragraph in candidate.element.iter(qn("w:p")):
            found = RUNNING_HEADER.match(spaced(text_of(paragraph)))
            if found and found.group("journal") == journal and not list(paragraph.iter(qn("w:instrText"), qn("w:fldSimple"))):
                model = (candidate, paragraph)
                break
        if model:
            break
    if model is None:
        raise TemplateError(f"no running header of the template carries the journal line of its first page ({journal!r}): "
                            "it is not the template this module was written for")

    paragraphs = []
    for paragraph in model[0].element.iter(qn("w:p")):
        copy = deepcopy(paragraph)
        for name in [name for name in copy.attrib if name.endswith(("}paraId", "}textId"))]:      # identifiers of the original
            del copy.attrib[name]
        if paragraph is model[1]:
            runs = list(copy.iter(qn("w:r")))
            index = next((i for i, run in enumerate(runs) if text_of(run).strip().startswith("et al")), None)
            name_runs = []
            for run in reversed(runs[:index] if index is not None else []):
                if not text_of(run).strip():
                    break
                name_runs.append(run)
            if not name_runs:
                raise TemplateError("the running header of the template has no author in runs of its own before « et al. »")
            set_text(name_runs[-1], running_author + " ")
            for run in name_runs[:-1]:
                set_text(run, "")
            set_text(runs[index], text_of(runs[index]).lstrip())
            running = spaced(text_of(copy))
        paragraphs.append(copy)
    for kind in ("default", "even"):
        root = stated[kind].element
        for child in list(root):
            root.remove(child)
        for paragraph in paragraphs:
            root.append(deepcopy(paragraph))
    return {"first": journal, "running": running}


def inherit_sections(template: Template) -> int:
    """Headers, footers, « different first page » and page numbering are stated by the first section alone: every other
    section inherits them. The page numbers at which the sections of the template restart are those of other papers:
    none is kept (no page number is printed by the headers of the year)."""
    sects = list(template.body.iter(qn("w:sectPr")))
    for sect in sects[1:]:
        for tag in SECTION_ONLY_FIRST:
            for child in sect.findall(qn(tag)):
                sect.remove(child)
    for child in sects[0].findall(qn("w:pgNumType")):
        sects[0].remove(child)
    return len(sects)


def write_properties(template: Template, title: str) -> None:
    """Extended properties of the file: the title of another paper and its table of links go."""
    package = template.part.package
    try:
        properties = package.part_related_by(RT.EXTENDED_PROPERTIES)
    except KeyError:
        return
    root = etree.fromstring(properties.blob)
    for name in root.iter(f"{EXTENDED_PROPERTIES}TitlesOfParts"):
        for entry in name.iter("{http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes}lpstr"):
            entry.text = title
    for links in root.findall(f"{EXTENDED_PROPERTIES}HLinks"):
        root.remove(links)
    properties._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def write_margins(article: ws.Article, template: Template) -> None:
    """Authors and title in the footer « Please cite this article as » of the first page, address of the corresponding
    author in the footnote. Volume, issue, pages and DOI stay those of the template."""
    part = template.part
    names = ws.plain([span for span in article.authors if not span.sup])
    footer = stated_parts(part, first_section(template), "w:footerReference").get("first")
    model = None if footer is None else next((p for p in footer.element.iter(qn("w:p")) if "Authors name" in text_of(p)), None)
    if model is None or "Please cite this article" not in text_of(model):
        raise TemplateError("the footer « Please cite this article as » of the first page of the template was not found")
    wanted = {"Authors name": names, "in Cambria 8": "", "Title must be": article.title, "Cambria 8": ""}
    for run in model.iter(qn("w:r")):
        text = text_of(run).strip()
        key = next((key for key in wanted if text.startswith(key)), None)
        if key is not None:
            set_text(run, wanted.pop(key))
    if wanted:
        raise TemplateError(f"parts of the footer of the template that were not found: {sorted(wanted)}")

    notes = part.part_related_by(RT.FOOTNOTES)
    root = parse_xml(notes.blob)
    wanted = {"…": article.email + " ", "name of corresponding author": corresponding_author(article)}
    for run in root.iter(qn("w:r")):
        if text_of(run).strip() == "*" and run.find(f"{qn('w:rPr')}/{qn('w:rStyle')}") is None:
            properties = run.find(qn("w:rPr"))            # the mark of the note, in the style of a note mark
            if properties is None:
                properties = OxmlElement("w:rPr")
                run.insert(0, properties)
            properties.insert(0, parse_xml(f'<w:rStyle {nsdecls("w")} w:val="{NOTE_STYLE}"/>'))
        key = next((key for key in wanted if text_of(run).strip().startswith(key)), None)
        if key is not None:
            set_text(run, wanted.pop(key))
    if wanted:
        raise TemplateError("the footnote of the corresponding author of the template was not found")
    notes._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def clean(template: Template) -> dict[str, int]:
    """Drop what the removed samples leave behind: objects, pictures, links and data of other papers, lone bookmarks,
    and the headers and footers of other papers that no section states any more."""
    body, part = template.body, template.part
    starts = {mark.get(qn("w:id")) for mark in body.iter(qn("w:bookmarkStart"))}
    ends = {mark.get(qn("w:id")) for mark in body.iter(qn("w:bookmarkEnd"))}
    for mark in list(body.iter(qn("w:bookmarkStart"), qn("w:bookmarkEnd"))):
        if mark.get(qn("w:id")) not in starts & ends:
            mark.getparent().remove(mark)
    xml = etree.tostring(template.document.element, encoding="unicode")
    dropped: dict[str, int] = {}
    for rid, rel in list(part.rels.items()):
        kind = rel.reltype.rsplit("/", 1)[-1]
        if kind in ("oleObject", "image", "hyperlink", "customXml", "header", "footer") and f'"{rid}"' not in xml:
            del part.rels[rid]
            dropped[kind] = dropped.get(kind, 0) + 1
    return dropped


def write(article: ws.Article, template_path: Path, output: Path, images: dict[str, Path], settings: dict[str, Any],
          frame_tables: bool = False) -> dict[str, Any]:
    """The article in the template of the journal; returns what was written. ``frame_tables`` writes the variant that
    is only measured (see ``framed``)."""
    template = Template(template_path)
    start, end = template.find("section"), template.body_end
    samples = [start, *[element for element in start.itersiblings()]]
    samples = samples[:samples.index(end)]
    write_front(article, template, images.get(GRAPHICAL))
    body = write_body(article, template, images, settings["declarations"], frame_tables)
    for element in samples:
        element.getparent().remove(element)
    for element in body.elements:
        end.addprevious(element)
    headers = write_headers(template, settings["running_author"])     # read before the sections lose their headers
    sections = inherit_sections(template)
    write_margins(article, template)
    write_properties(template, article.title)
    dropped = clean(template)
    number_drawings(template.document.element.body)
    properties = template.document.core_properties
    properties.title, properties.author, properties.last_modified_by = article.title, ws.plain([s for s in article.authors if not s.sup]), ""
    output.parent.mkdir(parents=True, exist_ok=True)
    template.document.save(str(output))
    return {"standard_pages": template.standard_pages, "body_parts": body.parts + 1, "sections": sections, "headers": headers,
            "dropped": dropped, "text_width_twips": template.text_width, "text_area_points": template.text_area}


def number_drawings(body: Any) -> None:
    """Give each drawing its own identifier. python-docx numbers a picture after the elements already in the document:
    a paragraph built before it is inserted takes a number that is in use, and the template repeats one."""
    drawings = list(body.iter(qn("wp:docPr")))
    used = {int(drawing.get("id")) for drawing in drawings}
    seen: set[int] = set()
    for drawing in drawings:
        if int(drawing.get("id")) in seen:
            drawing.set("id", str(max(used) + 1))
            used.add(int(drawing.get("id")))
        seen.add(int(drawing.get("id")))


def to_png(pdf: Path, folder: Path, dpi: int) -> Path:
    """A vector PDF as a PNG file (the journal asks for PNG or TIFF): the same drawing, nothing is redrawn."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / pdf.stem
    subprocess.run(["pdftocairo", "-png", "-r", str(dpi), "-singlefile", str(pdf), str(target)], check=True, capture_output=True)
    return target.with_suffix(".png")


def convert_figures(article: ws.Article, folder: Path, dpi: int) -> dict[str, Path]:
    """The vector figures of the article as PNG files."""
    return {block.label: to_png(block.image, folder, dpi) for block in article.blocks if isinstance(block, ws.FigureFloat)}


# ---------------------------------------------------------------- rendering


def render(docx: Path) -> Path:
    """PDF of the written file by LibreOffice, with a profile that is thrown away."""
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(["soffice", f"-env:UserInstallation=file://{profile}", "--headless", "--convert-to", "pdf",
                        "--outdir", str(docx.parent), str(docx)], check=True, capture_output=True, timeout=600)
    pdf = docx.with_suffix(".pdf")
    if not pdf.is_file():
        raise RuntimeError("LibreOffice did not write the PDF")
    return pdf


def page_texts(pdf: Path) -> list[str]:
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout.split("\f")[:-1]


def measure(pdf: Path, headings: list[str], area: list[float], previews: Path | None = None) -> dict[str, Any]:
    pages = page_texts(pdf)
    starts = {heading: next((number for number, text in enumerate(pages, 1) if heading in text), None) for heading in headings}
    fonts = subprocess.run(["pdffonts", str(pdf)], check=True, capture_output=True, text=True).stdout.splitlines()[2:]
    if previews is not None:
        previews.mkdir(parents=True, exist_ok=True)
        for old in previews.glob("page-*.png"):
            old.unlink()
        subprocess.run(["pdftoppm", "-png", "-r", "60", str(pdf), str(previews / "page")], check=True, capture_output=True)
    return {"pages": len(pages), "length": length(pdf, len(pages), area), "starts": starts,
            "fonts": sorted({line.split()[0].split("+")[-1] for line in fonts if line.split()})}


def length(pdf: Path, pages: int, area: list[float]) -> float:
    """Length in pages, the last one counted for the share of the text area (top and bottom, in points) that its text reaches."""
    boxes = subprocess.run(["pdftotext", "-bbox", "-f", str(pages), "-l", str(pages), str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    lowest = max((float(value) for value in re.findall(r'yMax="([0-9.]+)"', boxes)), default=area[0])
    return round(pages - 1 + min(1.0, max(0.0, (lowest - area[0]) / (area[1] - area[0]))), 1)


def leave_out(article: ws.Article, option: dict[str, Any]) -> ws.Article:
    """The article without some floats or subsections: a variant that is measured, never the file that is delivered."""
    floats, sections = option.get("floats", []), option.get("sections", [])
    known = {block.label for block in article.blocks if not isinstance(block, (ws.Paragraph, ws.Items))}
    unknown = [label for label in [*([] if floats == "all" else floats), *sections] if label not in known]
    if unknown:
        raise ws.WordSourceError(f"paper.word.options names labels that the article does not have: {unknown}")
    blocks, skipping = [], False
    for block in article.blocks:
        if isinstance(block, ws.Heading):
            skipping = block.label in sections
        if skipping or (isinstance(block, (ws.TableFloat, ws.FigureFloat)) and (floats == "all" or block.label in floats)):
            continue
        blocks.append(block)
    return replace(article, blocks=blocks)


def font_match(name: str) -> str:
    done = subprocess.run(["fc-match", "-f", "%{family}", name], check=False, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


# ---------------------------------------------------------------- nothing is cut


def squeeze(text: str) -> str:
    """Text without spaces, case, percent signs and the marks that LaTeX and Word write differently."""
    text = text.replace(ws.MINUS, "-").replace("--", "-").replace(ws.EN_DASH, "-").replace(ws.APOSTROPHE, "'")
    return re.sub(r"[\s%\\&]", "", text).lower()


def difference(expected: str, found: str) -> str:
    if expected == found:
        return ""
    position = next((i for i, (a, b) in enumerate(zip(expected, found)) if a != b), min(len(expected), len(found)))
    return f"at {position}: sources …{expected[max(0, position - 40):position + 40]}… file …{found[max(0, position - 40):position + 40]}…"


class Expected:
    """What the LaTeX sources print, read without the document model: macros replaced by ``lint.expanded``."""

    def __init__(self, paper: Path, highlights: Path | None = None):
        self.paper = paper
        self.highlights = references.uncomment(highlights.read_text(encoding="utf-8")) if highlights else None
        def read(name: str) -> str:
            return (paper / name).read_text(encoding="utf-8")

        self.macros = lint.macro_values(read("generated/numbers.tex") + "\n" + read("generated/literature.tex"))
        keys = references.cited_keys(references.document_texts(paper, "main"))
        self.cites = {key: str(index + 1) for index, key in enumerate(keys)}
        self.labels = ws.aux_labels(read("supplement.aux")) | ws.aux_labels(read("main.aux"))
        self.sections = {name: references.uncomment(read(f"sections/{name}.tex")) for name in ("abstract", *ws.SECTION_FILES, "declarations")}
        self.bibliography = references.uncomment(read("generated/references.tex"))
        self.floats = []                                         # (kind, label, text of the file), in the order of the article
        for name in ws.SECTION_FILES:
            for included in re.findall(r"\\input\{([^}]+)\}", self.sections[name]):
                text = references.uncomment(read(f"{included}.tex"))
                self.floats.append(("Figure" if r"\begin{figure}" in text else "TABLE", ws.argument(text, r"\label"), text))

    def text(self, tex: str) -> str:
        tex = re.sub(r"\\(?:label|markposition|input)\{[^}]*\}|\\begin\{itemize\}(?:\[[^\]]*\])?|\\end\{itemize\}", " ", tex)
        tex = re.sub(r"\\cite\{([^}]+)\}", lambda m: "(" + ", ".join(str(n) for n in sorted(int(self.cites[key.strip()]) for key in m.group(1).split(","))) + ")", tex)
        tex = re.sub(r"\\ref\{([^}]+)\}", lambda m: self.labels[m.group(1)], tex)
        tex = re.sub(r"\\\^\{?([aeiou])\}?", lambda m: ws.CIRCUMFLEX[m.group(1)], tex).replace(r"\Delta", "\u0394").replace("^", "")
        return squeeze(lint.expanded(tex, self.macros))

    def parts(self) -> list[tuple[str, str]]:
        """Heading and text of each numbered part of the article."""
        found: list[list[str]] = []
        for name in ws.SECTION_FILES:
            title = re.search(r"\\section\{([^{}]+)\}", self.sections[name])
            if title:
                found.append([title.group(1), ""])
            found[-1][1] += self.text(self.sections[name])
        return [(title, text) for title, text in found]

    def table(self, tex: str) -> str:
        body = tex[tex.index(r"\toprule"):tex.index(r"\bottomrule")]
        body = re.sub(r"\\cmidrule\(lr\)\{\d+-\d+\}|\\multicolumn\{\d+\}\{[lrc]\}|\\toprule|\\midrule", " ", body)
        return self.text(body)

    def caption(self, tex: str) -> str:
        return self.text(ws.argument(tex, r"\caption"))

    def reference_entries(self) -> list[str]:
        entries = re.findall(r"\\bibitem\{[^}]+\} (.*)", self.bibliography)
        return [self.text(re.sub(r"doi: \\href\{([^}]+)\}\{\\nolinkurl\{[^}]+\}\}", r"\1", entry)) for entry in entries]

    def links(self) -> set[str]:
        return set(re.findall(r"\\href\{([^}]+)\}", self.bibliography))

    def declarations(self) -> tuple[str, list[tuple[str, str]]]:
        text = self.sections["declarations"]
        heading = re.search(r"\\section\*\{\\texorpdfstring\{\\normalsize ([A-Z]+)\}\{[A-Za-z]+\}\}", text)
        _, *pieces = ws.declaration_pieces(text[heading.end():])
        return heading.group(1), [(title, self.marked(body)) for title, body in zip(pieces[0::2], pieces[1::2])]

    def marked(self, tex: str) -> str:
        """Text of a passage that may be a marker to confirm, as the file prints it."""
        found = re.fullmatch(r"\s*\\toconfirm(.*)", tex, re.DOTALL)
        if not found:
            return self.text(tex)
        inner, end = ws.group(found.group(1), 0)
        return squeeze("[TO CONFIRM: ") + self.text(inner) + "]" + self.text(found.group(1)[end:])

    def highlight_items(self) -> list[str]:
        if self.highlights is None:
            return []
        body = re.sub(r"\\begin\{itemize\}(?:\[[^\]]*\])?|\\end\{itemize\}", " ", self.highlights)
        return [self.marked(item) for item in re.split(r"\\item(?![A-Za-z])", body)[1:]]

    def markers(self) -> int:
        return sum(text.count(r"\toconfirm{") for text in [*self.sections.values(), self.highlights or ""])


def header_problems(document: Any, running_author: str, title: str, template: Path | None = None) -> list[str]:
    """What departs from the headers of the template in a written file: stated once, by the first section; the journal
    line of the template on the first page; the same line after the first author on every other page; no page number
    and no header of another paper left in the file. ``title`` is the squeezed title that the footer must carry."""
    part, sects = document.part, list(document.element.body.iter(qn("w:sectPr")))
    headers, footers = (stated_parts(part, sects[0], tag) for tag in ("w:headerReference", "w:footerReference"))
    problems = []
    if sorted(headers) != sorted(HEADER_KINDS) or sects[0].find(qn("w:titlePg")) is None:
        return ["the first section does not state a header of the first page and the two running headers"]
    elsewhere = sorted({tag for sect in sects[1:] for tag in SECTION_ONLY_FIRST if sect.find(qn(tag)) is not None})
    if elsewhere or sects[0].find(qn("w:pgNumType")) is not None:
        problems.append(f"stated outside the first section: {elsewhere}; page numbering restarted: {sects[0].find(qn('w:pgNumType')) is not None}")
    related = {kind: sum(1 for rel in part.rels.values() if rel.reltype == kind) for kind in (RT.HEADER, RT.FOOTER)}
    if related != {RT.HEADER: len(HEADER_KINDS), RT.FOOTER: 1} or sorted(footers) != ["first"]:
        problems.append(f"{related[RT.HEADER]} header(s) and {related[RT.FOOTER]} footer(s) in the file, for {len(HEADER_KINDS)} and 1 stated by the first section")
    journal = spaced(text_of(headers["first"].element))
    if not journal.startswith(JOURNAL_LINE):
        problems.append(f"header of the first page: {journal!r}")
    if template is not None:
        source = Document(str(template))
        wanted = spaced(text_of(stated_parts(source.part, next(source.element.body.iter(qn("w:sectPr"))), "w:headerReference")["first"].element))
        if journal != wanted:
            problems.append(f"header of the first page {journal!r}, {wanted!r} in the template")
    running = f"{running_author} et al. / {journal}"
    for kind in ("default", "even"):
        found = spaced(text_of(headers[kind].element))
        if found != running or list(headers[kind].element.iter(qn("w:instrText"), qn("w:fldSimple"))):
            problems.append(f"running header ({kind}): {found!r} for {running!r}, without a field")
    if "first" in footers and title not in squeeze(text_of(footers["first"].element)):
        problems.append("the footer of the first page does not carry the title of the article")
    return problems


def rendered_headers(pdf: Path, headers: dict[str, str]) -> dict[str, Any]:
    """First line of each rendered page against the header it must show: the journal line on the first page, the
    running header on the others."""
    lines = [next((spaced(line) for line in page.splitlines() if line.strip()), "") for page in page_texts(pdf)]
    differ = {str(number): line for number, line in enumerate(lines, 1) if line != headers["first" if number == 1 else "running"]}
    return headers | {"pages": len(lines), "pages_that_differ": differ}


def check(paper: Path, docx: Path, settings: dict[str, Any], max_words: int, template: Path | None = None,
          highlights: Path | None = None) -> dict[str, dict[str, Any]]:
    """Compare the written file with the LaTeX sources; each entry says whether it holds, and how it fails. With
    ``template``, the header of the first page is also compared with that of the template; ``highlights`` is the source
    of the highlights, when the article has some."""
    expected = Expected(paper, highlights)
    results: dict[str, dict[str, Any]] = {}

    def record(name: str, ok: bool, detail: Any = "") -> None:
        results[name] = {"ok": bool(ok), "detail": detail}

    document = Document(str(docx))
    body = [element for element in document.element.body if element.tag in (qn("w:p"), qn("w:tbl"))]
    texts = [text_of(element).strip() if element.tag == qn("w:p") else None for element in body]
    whole = text_of(document.element.body)

    parts = expected.parts()
    _, declared = expected.declarations()
    headings = [f"{index}. {name.upper()}" for index, (name, _) in enumerate(parts, 1)]
    references_title = "REFERENCES"
    titles = declaration_titles(settings["declarations"])
    try:
        marks = [texts.index(heading) for heading in headings]
        marks += [texts.index(titles[0], marks[-1]), texts.index(references_title)]      # the first block of the declarations
    except ValueError as error:
        record("headings", False, f"a heading is missing: {error}")
        return results
    record("headings", marks == sorted(marks), headings)

    caption = re.compile(r"^(TABLE|Figure) (\d+)\. (.*)$", re.DOTALL)
    captions, tables, pictures = [], [], 0
    for index, (name, source) in enumerate(parts):
        found = []
        for element, text in zip(body[marks[index]:marks[index + 1]], texts[marks[index]:marks[index + 1]]):
            if text is None:
                tables.append(element)
            elif caption.match(text):
                captions.append(caption.match(text).groups())
            else:
                pictures += sum(1 for _ in element.iter(qn("w:drawing")))
                found.append(re.sub(r"^\d+\.( \d+\.)? ", "", text))
        record(f"text of part {index + 1} ({name})", not difference(source, squeeze(" ".join(found))), difference(source, squeeze(" ".join(found))))

    wanted_tables = [(label, text) for kind, label, text in expected.floats if kind == "TABLE"]
    record("number of tables", len(tables) == len(wanted_tables), f"{len(tables)} for {len(wanted_tables)}")
    for element, (label, text) in zip(tables, wanted_tables):
        cells = squeeze(" ".join(text_of(cell) for cell in element.iter(qn("w:tc"))))
        record(f"cells of {label}", not difference(expected.table(text), cells), difference(expected.table(text), cells))
    figures = sum(1 for kind, _, _ in expected.floats if kind == "Figure")
    record("number of figures", pictures == figures, f"{pictures} for {figures}")
    record("number of captions", len(captions) == len(expected.floats), f"{len(captions)} for {len(expected.floats)}")
    for (kind, number, text), (wanted_kind, label, source) in zip(captions, expected.floats):
        ok = kind == wanted_kind and number == expected.labels[label] and not difference(expected.caption(source), squeeze(text))
        record(f"caption of {label}", ok, "" if ok else f"{kind} {number}: {difference(expected.caption(source), squeeze(text))}")

    lists = [element for element in body[marks[0]:marks[len(parts)]] if element.tag == qn("w:p") and element.find(f"{qn('w:pPr')}/{qn('w:numPr')}") is not None]
    items = sum(text.count(r"\item ") for name, text in expected.sections.items() if name in ws.SECTION_FILES)
    record("items of the lists", len(lists) == items, f"{len(lists)} for {items}")

    # every declaration of the sources once, in the order and under the headings of the settings (those of the template)
    provided = {entry["template"] for entry in settings["declarations"] if "ours" not in entry}
    found = [text for text in texts[marks[-2]:marks[-1]] if text and text not in provided and not text.startswith("[TO PROVIDE")]
    texts_of = dict(declared)
    placed = [entry["ours"] for entry in settings["declarations"] if "ours" in entry]
    if sorted(placed) != sorted(texts_of):
        record("declarations", False, f"declarations of the sources {sorted(texts_of)}, placed by the settings {sorted(placed)}")
    else:
        wanted = squeeze("".join(title + texts_of[entry["ours"]] for entry, title in zip(settings["declarations"], titles) if "ours" in entry))
        record("declarations", not difference(wanted, squeeze(" ".join(found))), difference(wanted, squeeze(" ".join(found))))

    entries = [text for text in texts[marks[-1] + 1:] if text]
    wanted_entries = expected.reference_entries()
    record("number of references", len(entries) == len(wanted_entries), f"{len(entries)} for {len(wanted_entries)}")
    wrong = [index + 1 for index, (a, b) in enumerate(zip(wanted_entries, entries)) if a != squeeze(b)]
    record("text of the references", not wrong, wrong and difference(wanted_entries[wrong[0] - 1], squeeze(entries[wrong[0] - 1])))

    front = [text for text in texts[:marks[0]] if text]
    abstract_source = re.split(r"\\textbf\{(?:Keywords|\\toconfirm)", expected.sections["abstract"].split(r"\textbf{ABSTRACT}", 1)[-1], maxsplit=1)[0]
    abstract = next((text for text in front if squeeze(text) == expected.text(abstract_source)), None)
    record("abstract", abstract is not None, "" if abstract else "the abstract of the sources is not a paragraph of the file")
    if abstract:
        words = len(re.findall(r"[A-Za-z0-9][^\s]*", re.sub(r"(?<=\d)\u202f(?=\d)", "", abstract)))
        sources = lint.abstract_words((paper / "sections/abstract.tex").read_text(encoding="utf-8"), expected.macros)
        record("words of the abstract", words == sources <= max_words, f"{words} in the file, {sources} in the sources, {max_words} at most")
    keywords = [" ".join(word.split()) for word in lint.keywords((paper / "sections/abstract.tex").read_text(encoding="utf-8"))]
    position = front.index(keywords[0]) if keywords and keywords[0] in front else -1
    record("keywords", position >= 0 and front[position:position + len(keywords)] == keywords, keywords)
    preamble = references.uncomment((paper / "preamble.tex").read_text(encoding="utf-8"))
    for name in ("papertitle", "paperauthors", "paperaffiliation"):
        value = expected.text(ws.argument(preamble, rf"\newcommand{{\{name}}}"))
        record(name, any(squeeze(text) == value for text in front), "")
    problems = header_problems(document, settings["running_author"], expected.text(ws.argument(preamble, r"\newcommand{\papertitle}")), template)
    record("headers are those of the template", not problems, problems)

    # highlights: the items of the sources, one paragraph each, before the first part; the request to provide them otherwise
    items = expected.highlight_items()
    squeezed = [squeeze(text) for text in front]
    if items:
        position = squeezed.index(items[0]) if items[0] in squeezed else -1
        ok = position >= 0 and squeezed[position:position + len(items)] == items and not any(text.startswith("[TO PROVIDE: Highlights") for text in front)
        record("highlights", ok, f"{len(items)} item(s) in the sources")
    else:
        record("highlights", sum(text.startswith("[TO PROVIDE: Highlights") for text in front) == 1, "none in the sources: asked for")

    record("markers to confirm", whole.count("[TO CONFIRM") == expected.markers(), f"{whole.count('[TO CONFIRM')} for {expected.markers()}")
    paragraphs = [text_of(p).strip() for p in document.element.body.iter(qn("w:p"))]
    left = sorted(key for key in SAMPLES if any(text.startswith(LOCATORS[key]) for text in paragraphs))
    record("no sample text of the template is left", not left, left)

    # the block of the graphical abstract: one image when the settings name one, the request to provide it otherwise
    blocks = [table for table in document.element.body.iter(qn("w:tbl")) if text_of(table).strip().startswith(GRAPHICAL_TITLE)]
    drawn = [sum(1 for _ in table.iter(qn("w:drawing"))) for table in blocks]
    asked = [text_of(table).count(TO_PROVIDE.format(GRAPHICAL_TITLE)[:-1]) for table in blocks]
    wanted = ([1], [0]) if settings.get("graphical_abstract") else ([0], [1])
    record("graphical abstract", (drawn, asked) == wanted, f"{drawn} image(s) and {asked} request(s) in {len(blocks)} block(s)")
    identifiers = [drawing.get("id") for drawing in document.element.body.iter(qn("wp:docPr"))]
    repeated = sorted({identifier for identifier in identifiers if identifiers.count(identifier) > 1})
    record("identifiers of the drawings are unique", not repeated, repeated)

    with zipfile.ZipFile(docx) as package:
        names = package.namelist()
        xml = package.read("word/document.xml").decode("utf-8")
    unsafe = [name for name in names if "vbaProject" in name or "/embeddings/" in name or name.endswith(".bin")]
    record("no macro and no embedded object", not unsafe and "<w:object" not in xml, unsafe)
    external = {rel.target_ref for rel in document.part.rels.values() if rel.is_external}
    record("external links are the DOI of the references", external == expected.links(), sorted(external ^ expected.links())[:5])
    return results


# ---------------------------------------------------------------- command


def graphical_report(drawing: Path, image: Path, text_width: int, root: Path) -> dict[str, Any]:
    """The image of the graphical abstract: the drawing it is converted from, its size, its resolution once placed."""
    picture = Image.from_file(str(image))
    return {"file": str(image.relative_to(root)) if image.is_relative_to(root) else image.name,
            "drawn_from": {"file": str(drawing.relative_to(root)), "sha256": sha256(drawing)},
            "pixels": [picture.px_width, picture.px_height], "dpi": round(picture.px_width / (text_width / 1440)),
            "width_cm": round(text_width / 1440 * 2.54, 2), "height_cm": round(text_width / 1440 * 2.54 * picture.px_height / picture.px_width, 2)}


def word_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg["paper"]["word"]


def build(cfg: dict[str, Any], root: Path = ROOT, do_render: bool = True, folder: Path | None = None) -> dict[str, Any]:
    """Write the Word version, check it, render it and write the report; ``folder`` replaces the output folder (tests)."""
    settings = word_settings(cfg)
    paper = root / cfg["paper"]["dir"]
    template, folder = root / settings["template"], folder or root / settings["dir"]
    if not template.is_file():
        raise FileNotFoundError(f"{template} is missing: the template of the journal is given by the author")
    highlights = root / settings["highlights"] if settings.get("highlights") else None
    if highlights is not None and not highlights.is_file():
        raise FileNotFoundError(f"{highlights} is missing (paper.word.highlights)")
    article = ws.read(paper, highlights)
    images = convert_figures(article, folder / "figures", settings["figure_dpi"])
    drawing = root / settings["graphical_abstract"] if settings.get("graphical_abstract") else None
    if drawing is not None:
        if not drawing.is_file():
            raise FileNotFoundError(f"{drawing} is missing: make paper-tables draws it")
        images[GRAPHICAL] = to_png(drawing, folder / "figures", settings["figure_dpi"])
    docx = folder / f"{settings['name']}.docx"
    written = write(article, template, docx, images, settings)
    checks = check(paper, docx, settings, cfg["paper"]["max_abstract_words"], template, highlights)
    report: dict[str, Any] = {
        "file": str(docx.relative_to(root)) if docx.is_relative_to(root) else docx.name,
        "template": {"file": str(template.relative_to(root)), "sha256": sha256(template)},
        "others": {path.name: sha256(path) for path in sorted(template.parent.glob("*.docx")) if path != template},
        "standard_pages": written["standard_pages"],
        "written": written,
        "counts": {
            "sections": sum(1 for b in article.blocks if isinstance(b, ws.Heading) and b.level == 1),
            "subsections": sum(1 for b in article.blocks if isinstance(b, ws.Heading) and b.level == 2),
            "tables": sum(1 for b in article.blocks if isinstance(b, ws.TableFloat)),
            "figures": sum(1 for b in article.blocks if isinstance(b, ws.FigureFloat)),
            "references": len(article.references),
            "references_of_the_journal": sum(1 for r in article.references if "international journal of engineering" in ws.plain(r.spans).lower()),
            "highlights": len(article.highlights),
            "to_provide": text_of(Document(str(docx)).element.body).count("[TO PROVIDE"),
        },
        # resolution of each figure once placed at the width of the text (the journal asks for 300 to 600 dpi)
        "figures_dpi": {label: round(Image.from_file(str(path)).px_width / (written["text_width_twips"] / 1440))
                        for label, path in images.items() if label != GRAPHICAL},
        "graphical_abstract": None if drawing is None else graphical_report(drawing, images[GRAPHICAL], written["text_width_twips"], root),
        "checks": checks,
        "all_checks_hold": all(entry["ok"] for entry in checks.values()),
    }
    if do_render:
        headings = [f"{b.number}. {b.title.upper()}" for b in article.blocks if isinstance(b, ws.Heading) and b.level == 1]
        with tempfile.TemporaryDirectory() as scratch:           # same file with each table framed: pages as Word lays them out
            variant = Path(scratch) / docx.name
            write(article, template, variant, images, settings, frame_tables=True)
            unsplit = measure(render(variant), [], written["text_area_points"])["pages"]
            options = {}
            for name, option in settings.get("options", {}).items():     # what moving a part elsewhere would weigh
                write(leave_out(article, option), template, variant, images, settings)
                measured = measure(render(variant), [], written["text_area_points"])
                options[name] = {"leaves_out": option, "pages": measured["pages"], "length": measured["length"]}
        pdf = render(docx)
        shown = rendered_headers(pdf, written["headers"])
        checks["headers of the rendered pages"] = {"ok": not shown["pages_that_differ"], "detail": shown["pages_that_differ"]}
        report["all_checks_hold"] = all(entry["ok"] for entry in checks.values())
        report["rendering"] = measure(pdf, [*headings, declaration_titles(settings["declarations"])[0], "REFERENCES"], written["text_area_points"], folder / "preview") | {
            "headers": shown,
            "pages_with_tables_in_one_piece": unsplit,
            "options_measured_not_applied": options,
            "engine": subprocess.run(["soffice", "--version"], check=False, capture_output=True, text=True).stdout.strip(),
            "font_substitutes": {name: font_match(name) for name in ("Times New Roman", "Cambria", CODE_FONT)},
        }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-render", action="store_true", help="write the file and check it, without LibreOffice")
    args = parser.parse_args()
    report = build(load_config(), do_render=not args.no_render)
    for name, entry in report["checks"].items():
        logger.info("%s %s%s", "ok  " if entry["ok"] else "FAIL", name, "" if entry["ok"] else f": {entry['detail']}")
    if "rendering" in report:
        logger.info("pages: %s (length %s), %s when no table is cut by a page (standard length of the journal: %s); parts start on pages %s",
                    report["rendering"]["pages"], report["rendering"]["length"], report["rendering"]["pages_with_tables_in_one_piece"],
                    report["standard_pages"], report["rendering"]["starts"])
        for name, option in report["rendering"]["options_measured_not_applied"].items():
            logger.info("option measured, not applied: %s -> %s pages (length %s)", name, option["pages"], option["length"])
    logger.info("written: %s", report["file"])
    return 0 if report["all_checks_hold"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
