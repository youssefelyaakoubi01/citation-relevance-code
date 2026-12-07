"""Graphical abstract of the article (block of the template of the journal): protocol and main result.

It is not a figure of the article: it is in neither main.tex nor the supplement, and it is kept apart from
``figures.FIGURES`` (the two figures the article includes). The journal asks for a PNG or TIFF image, without a
background fill and without a border; ``draw`` writes a vector PDF under paper/figures/, which the Word version
converts and places in the block (paper/word.py).

No value is typed: every number is the printed value of a macro of paper/generated/numbers.tex, the file the article
itself prints from, so the image shows what the abstract states; the points of the plot are placed at these printed
values. The files each macro was read in are written in the metadata of the PDF. The fixed words are in ``LABELS``;
the rules of the text apply to them (American spelling; both orders of the decomposition, no share of a total;
results on constructed negatives).

Style (request of the author, 2026-12-04): the plain figure of a journal article, not an infographic. Black and
grays only (``GRAYS``), thin lines on white, no fill but the markers; two panels labeled (a) and (b) like subfigures:
(a) a diagram in the vocabulary of Figure S1 of the supplement, (b) a plot with axes, the interaction plot of a
two-by-two design; a note in small roman type under a rule. No banner, no numbered badge, no accent bar, no rounded
corner, no inverted box, no slogan; bold for the two panel letters only, italic for one word of the diagram.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure as Canvas
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from citation_relevance.paper import word_source
from citation_relevance.paper.figures import PDF_METADATA, Figure, style
from citation_relevance.paper.latex import model_name

NAME = "graphical_abstract"
WIDTH, HEIGHT = 9630 / 1440, 3.30        # inches: the text width of the template of the journal (9 630 twips)
BLACK, GRAY, LIGHT, WHITE = "#000000", "#5a5a5a", "#b4b4b4", "#ffffff"
GRAYS = (BLACK, GRAY, LIGHT, WHITE)      # the only shades of the drawing
PLAIN = {"axes.grid": False, "axes.edgecolor": BLACK, "axes.linewidth": 0.6, "axes.labelcolor": BLACK, "axes.labelsize": 8,
         "text.color": BLACK, "xtick.color": BLACK, "ytick.color": BLACK, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "savefig.bbox": "standard"}

# value shown -> macro of paper/generated/numbers.tex (the macros of the abstract and of Section 3.1)
MACROS = {
    "corpus": "NCorpus", "share": "NegativeShare", "train": "TrainYears", "val": "ValYears", "test": "TestYears",
    "chance": "ChanceMain", "level": "ConfidenceLevel", "seeds": "NSeeds",
    "plain_mlp": "MainMlpEmbeddingsSix", "plain_mlp_ci": "MainCiMlpEmbeddingsSix",
    "plain_gat": "MainGatThreeNocounts", "plain_gat_ci": "MainCiGatThreeNocounts",
    "mlp": "MainMlpEmbeddingsEleven", "mlp_ci": "MainCiMlpEmbeddingsEleven",
    "gat": "MainGatThree", "gat_ci": "MainCiGatThree",
    "total": "GapGraphTotal", "total_ci": "GapCiGraphTotal",
    "counts_first": "GapCountsWithoutMessages", "counts_second": "GapCountsWithMessages",
    "messages_first": "GapMessagesWithoutCounts", "messages_second": "GapGatThreeMinusMlpEmbeddingsEleven",
}
# the two series of the plot, each without and with message passing
SERIES = {"with": ("mlp", "gat"), "without": ("plain_mlp", "plain_gat")}

# every fixed word of the image; {name} is a value of MACROS, {model} the name of the main model
LABELS = {
    "construction": "Construction of a substituted reference",
    "citing": "Citing paper",
    "true": "True reference",
    "removed": "Removed reference",
    "substituted": "Substituted work",
    "matched": "matched",
    "matching": "Matched on thematic category, citation percentile,\npublication year, and abstract presence",
    "corpus": "{corpus} OpenAlex papers on artificial intelligence;\n{share} of each paper's references are replaced",
    "splits": ("Training", "Validation", "Test"),
    "metric": "Main metric on the test split ({test})",
    "axis": "Mean AUC-PR",
    "columns": ("Without message passing\n(multilayer perceptron)", "With message passing\n({model})"),
    "series": ("with the citation-graph counts (edge features)", "without the counts"),
    "notes": (
        ("Every model reads text embeddings of both works and metadata. Counts: edge features such as bibliographic coupling "
         "and co-citation. GAT: graph attention network."),
        ("Metric: mean of three areas under the precision-recall curve, one per difficulty level (chance: {chance}). "
         "Bars: {level} intervals; {seeds} seeds."),
        ("The citation graph in total: {total} {total_ci}. All results concern constructed negatives: no person judged "
         "any pair."),
    ),
}


def question(paper: Path) -> str:
    """The question of the title of the article, as the preamble gives it."""
    title = word_source.argument((paper / "preamble.tex").read_text(encoding="utf-8"), r"\newcommand{\papertitle}")
    return " ".join(title.split()).partition("?")[0] + "?"


def printed(body: str) -> str:
    """Body of a macro as the article prints it; the thin space, which the font of the figures lacks, as a math kern."""
    return word_source.display(body).replace(word_source.THIN, r"$\,$")


def data(paper: Path) -> Figure:
    """Values of the image, read in the generated macros of the article, with the files they come from."""
    text = (paper / "generated" / "numbers.tex").read_text(encoding="utf-8")
    found = {name: (body, source) for name, body, source in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}% ?(.*)", text)}
    missing = sorted(set(MACROS.values()) - set(found))
    if missing:
        raise ValueError(f"macros of the graphical abstract missing in generated/numbers.tex: {', '.join(missing)}")
    values = {key: printed(found[macro][0]) for key, macro in MACROS.items()}
    sources = sorted({source.strip() for macro in MACROS.values() for source in found[macro][1].split(";") if source.strip()})
    values |= {"question": question(paper), "model": model_name("gat_3")}
    return Figure(NAME, "", sources=[str((paper / "generated" / "numbers.tex").name), *sources], data=values)


def texts(values: dict[str, str]) -> dict[str, object]:
    """The words of the image with their values."""
    fill = lambda text: text.format(**values)
    return {key: fill(label) if isinstance(label, str) else tuple(fill(part) for part in label) for key, label in LABELS.items()}


def points(values: dict[str, str]) -> dict[str, list[tuple[float, float, float]]]:
    """Each series of the plot: value and bounds of its two models, read in the printed values of the macros."""
    series = {}
    for name, keys in SERIES.items():
        series[name] = []
        for key in keys:
            (value,), bounds = re.findall(r"\d+\.\d+", values[key]), re.findall(r"\d+\.\d+", values[f"{key}_ci"])
            if len(bounds) != 2:
                raise ValueError(f"interval of {key} that cannot be read: {values[f'{key}_ci']!r}")
            series[name].append((float(value), float(bounds[0]), float(bounds[1])))
    return series


# ---------------------------------------------------------------- drawing


def rectangle(ax, x: float, y: float, w: float, h: float, **look) -> None:
    """A rectangle centered on (x, y)."""
    look = {"facecolor": "none", "edgecolor": BLACK, "linewidth": 0.7} | look
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, **look))


def arrow(ax, start: tuple[float, float], end: tuple[float, float], **look) -> None:
    look = {"color": BLACK, "linewidth": 0.7, "arrowstyle": "-|>", "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0} | look
    ax.add_patch(FancyArrowPatch(start, end, **look))


def panel(ax, x: float, y: float, letter: str, title: str) -> None:
    ax.text(x, y, f"({letter})", ha="left", va="center", fontsize=9, fontweight="bold")
    ax.text(x + 0.21, y, title, ha="left", va="center", fontsize=9)


def draw_construction(ax, words: dict, left: float, top: float) -> None:
    """Panel (a): how a negative is built, in the vocabulary of Figure S1 of the supplement."""
    panel(ax, left, top, "a", words["construction"])
    source, target, w, h = left + 0.40, left + 1.66, 1.10, 0.22
    rows = [top - 0.40 - 0.30 * i for i in range(4)]
    middle = (rows[0] + rows[3]) / 2
    rectangle(ax, source, middle, 0.78, 0.30)
    ax.text(source, middle, words["citing"], ha="center", va="center", fontsize=8)
    dashes = (0, (4, 2.5))
    looks = [({}, {}, words["true"], BLACK), ({}, {}, words["true"], BLACK),
             ({"linestyle": dashes, "edgecolor": GRAY}, {"linestyle": dashes, "color": GRAY}, words["removed"], GRAY),
             ({"linewidth": 1.5}, {"linewidth": 1.5}, words["substituted"], BLACK)]
    for y, (frame, line, label, shade) in zip(rows, looks, strict=True):
        rectangle(ax, target, y, w, h, **frame)
        ax.text(target, y, label, ha="center", va="center", fontsize=8, color=shade)
        arrow(ax, (source + 0.39, middle + (y - middle) * 0.2), (target - w / 2 - 0.02, y), **line)
    # the removed reference and the work put in its place are matched
    bar = target + w / 2 + 0.08
    ax.plot([target + w / 2 + 0.01, bar, bar, target + w / 2 + 0.01], [rows[2], rows[2], rows[3], rows[3]], color=GRAY,
            linewidth=0.7, linestyle=(0, (1, 1.5)))
    ax.text(bar + 0.04, (rows[2] + rows[3]) / 2, words["matched"], ha="left", va="center", fontsize=7.5, color=GRAY,
            rotation=90, rotation_mode="anchor", style="italic")
    y = rows[3] - 0.36
    ax.text(left, y, words["matching"], ha="left", va="center", fontsize=7.5, linespacing=1.15)
    ax.text(left, y - 0.36, words["corpus"], ha="left", va="center", fontsize=7.5, linespacing=1.15)
    # temporal split by the year of the citing paper: an axis with marks, no fill
    y, x = y - 0.78, left + 0.02
    marks = [x]
    for name, years, width in zip(words["splits"], words["years"], (0.95, 0.58, 0.95), strict=True):
        ax.text(x + width / 2, y + 0.07, name, ha="center", va="bottom", fontsize=7.5)
        ax.text(x + width / 2, y - 0.07, years, ha="center", va="top", fontsize=7.5)
        x += width
        marks.append(x)
    ax.plot([marks[0], marks[-1]], [y, y], color=BLACK, linewidth=0.7)
    for mark in marks:
        ax.plot([mark, mark], [y - 0.045, y + 0.045], color=BLACK, linewidth=0.7)


def draw_metric(fig: Canvas, ax, words: dict, values: dict[str, str], left: float, top: float) -> None:
    """Panel (b): the four models of the two-by-two design, as an interaction plot with its four differences."""
    panel(ax, left, top, "b", words["metric"])
    frame = (left + 0.50, 1.40, 3.00, top - 0.22 - 1.40)                       # inches: left, bottom, width, height
    plot = fig.add_axes((frame[0] / WIDTH, frame[1] / HEIGHT, frame[2] / WIDTH, frame[3] / HEIGHT))
    series = points(values)
    looks = {"with": {"linestyle": "-", "markerfacecolor": BLACK}, "without": {"linestyle": (0, (4, 3)), "markerfacecolor": WHITE}}
    for (name, rows), label in zip(series.items(), words["series"], strict=True):
        y = [row[0] for row in rows]
        spread = [[row[0] - row[1] for row in rows], [row[2] - row[0] for row in rows]]
        plot.errorbar([0, 1], y, yerr=spread, fmt="none", ecolor=BLACK, elinewidth=0.7, capsize=2, capthick=0.7, zorder=2)
        plot.plot([0, 1], y, color=BLACK, linewidth=0.9, marker="o", markersize=5, markeredgecolor=BLACK, markeredgewidth=0.9,
                  zorder=3, label=label, **looks[name])
        for x, key, side in zip((0, 1), SERIES[name], (-1, 1), strict=True):     # the printed value next to its point
            plot.annotate(values[key], (x, y[x]), xytext=(side * 9, 0), textcoords="offset points", va="center",
                          ha="right" if side < 0 else "left", fontsize=8)
    note = {"textcoords": "offset points", "fontsize": 8, "color": BLACK}
    middle = {name: sum(row[0] for row in rows) / 2 for name, rows in series.items()}
    # message passing: along each line, from the model without it to the model with it
    plot.annotate(values["messages_second"], (0.5, middle["with"]), xytext=(0, 5), ha="center", va="bottom", **note)
    plot.annotate(values["messages_first"], (0.5, middle["without"]), xytext=(8, -6), ha="center", va="top", **note)
    # the counts: between the two points of a same position
    for x, key, side in zip((0, 1), ("counts_first", "counts_second"), (1, -1), strict=True):
        low, high = series["without"][x][0], series["with"][x][0]
        plot.annotate("", xy=(x, high), xytext=(x, low), arrowprops={"arrowstyle": "<->", "color": GRAY, "linewidth": 0.6,
                                                                       "shrinkA": 9, "shrinkB": 9, "mutation_scale": 6})
        plot.annotate(values[key], (x, (low + high) / 2), xytext=(side * 6, 0), va="center", ha="left" if side > 0 else "right",
                      **note)
    low = min(row[1] for rows in series.values() for row in rows)
    high = max(row[2] for rows in series.values() for row in rows)
    plot.set_ylim(low - 0.08 * (high - low), high + 0.10 * (high - low))
    plot.set_xlim(-0.42, 1.42)
    plot.set_xticks([0, 1], list(words["columns"]))
    plot.yaxis.set_major_locator(MaxNLocator(5))
    plot.set_ylabel(words["axis"])
    plot.legend(loc="upper left", bbox_to_anchor=(-0.04, -0.27), frameon=False, fontsize=7.5, handlelength=3.0, labelspacing=0.3,
                borderaxespad=0, borderpad=0)


def render(figure: Figure) -> Canvas:
    """The drawing, at the exact width of the template of the journal."""
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    style()
    values = figure.data
    words = texts(values) | {"years": (values["train"], values["val"], values["test"])}
    with plt.rc_context(PLAIN):
        fig = plt.figure(figsize=(WIDTH, HEIGHT))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.axis("off")
        top = HEIGHT - 0.12
        draw_construction(ax, words, 0.03, top)
        draw_metric(fig, ax, words, values, 3.05, top)
        ax.plot([0.03, WIDTH - 0.03], [0.50, 0.50], color=BLACK, linewidth=0.5)
        for index, line in enumerate(words["notes"]):
            ax.text(0.03, 0.385 - 0.14 * index, line, ha="left", va="center", fontsize=7)
    return fig


def draw(figure: Figure, out: Path) -> Path:
    """Writes the PDF of the graphical abstract under ``out`` (paper/figures)."""
    fig = render(figure)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{NAME}.pdf"
    with plt.rc_context(PLAIN):
        fig.savefig(target, metadata=PDF_METADATA | {"Title": "Graphical abstract", "Keywords": "Sources: " + "; ".join(figure.sources)})
    plt.close(fig)
    return target
