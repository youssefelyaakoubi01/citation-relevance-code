"""Figures of the article: vector PDF, English labels, drawn from the result files (never from typed values).

Two figures (limit of the article, paper/PLAN.md):
    depth       main metric on the test split by number of hops, GAT and standard HAN, with the level of the
                models without message passing (Section 5.2)
    attention   the attention weight as a detector against the score of the model, one point per seed (Section 5.4)

`floats` gives the LaTeX float of each figure (caption, label, sources as comments), written under
paper/generated/figures/ like the tables; `draw` writes the PDF files under paper/figures/. Colours: two
categorical slots checked for colour-vision deficiencies (blue, orange); a series is also told apart by the shape
of its marker and by a direct label, so the figures read in grey print.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN
from citation_relevance.paper.latex import CATEGORY_NAMES, GENERATED, model_name, share
from citation_relevance.paper.sources import Sources

BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2
INK, INK_SOFT, GRID, WASH = "#191919", "#666666", "#e3e3e3", "#f1f1f1"
WIDTH = 6.5                                     # inches: the text width of the article
ATTENTION_FILE = "paper/attention_detectors.json"
ATTENTION_ROWS = ("gat_3", "gatv2_3", "han_2", "han_2_pp_loops")
PDF_METADATA = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}   # same bytes at each build


@dataclass
class Figure:
    """A figure of the article: its float is generated, its PDF is drawn by ``draw``."""

    name: str
    caption: str
    sources: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"fig:{self.name}"

    @property
    def filename(self) -> str:
        return f"{self.name}.tex"


def render(figure: Figure) -> str:
    return "\n".join([GENERATED, *[f"% Source: {source}" for source in figure.sources], r"\begin{figure}[htbp]", r"\centering",
                      rf"\includegraphics[width=\linewidth]{{figures/{figure.name}.pdf}}", rf"\caption{{{figure.caption}}}",
                      rf"\label{{{figure.label}}}", r"\end{figure}", ""])


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.titlesize": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT, "axes.edgecolor": GRID, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def point(entry: dict[str, Any]) -> tuple[float, float, float]:
    """Main metric on the test split and the bounds of its interval."""
    low, high = entry["interval_main"]
    return entry["test"][MAIN]["mean"], low, high


# ---------------------------------------------------------------- depth


def depth(src: Sources) -> Figure:
    gat, han = src.score("gat/report_summary.json"), src.score("han/report_summary.json")
    diagnostics, genetic = src.score("han/diagnostics_report_summary.json"), src.score("ga/report_summary.json")
    seeds = gat["depth_seeds"]
    if not seeds == han["depth_seeds"] == diagnostics["seeds"] == genetic["seeds"]:
        raise ValueError("the depth ablations and their reference levels are not on the same seeds")
    hops = src.config("gat.depths")["gat"]["depths"]
    series = {"gat": {h: point(gat["ablation"][f"gat_{h}"]) for h in hops},
              "han": {0: point(diagnostics["models"]["han_0"]),
                      **{h: point(han["ablation"][f"han_{h}"]) for h in hops if h}}}
    levels = {"mlp_embeddings_11": point(gat["ablation"]["mlp_embeddings_11"]),
              "gradient_boosting_11": point(genetic["models"]["gradient_boosting_11"])}
    caption = (f"Main metric on the test split of the main set by number of hops, for the GAT and for the "
               f"{model_name('han_2')} ({len(seeds)} seeds; bars: {share(src.level, 0)} "
               "intervals of the paired bootstrap). At 0 hops, each model is trained without message passing, with its own "
               f"hyperparameters. Horizontal lines: the {model_name('mlp_embeddings_11')} and "
               f"{model_name('gradient_boosting_11').lower()}, which pass no messages, on the same seeds, with their "
               "intervals.")
    return Figure("depth", caption, data={"hops": hops, "series": series, "levels": levels})


def draw_depth(figure: Figure, out: Path) -> None:
    data = figure.data
    hops = data["hops"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    right = hops[-1] + 0.12
    for model, (value, low, high) in data["levels"].items():
        ax.fill_between([-0.3, right], low, high, color=WASH, linewidth=0, zorder=1)
        ax.plot([-0.3, right], [value, value], color=INK_SOFT, linewidth=0.8, zorder=2)
        # below its line: the label of a series that ends just above must not touch it (review, point m17)
        ax.annotate(model_name(model), (right, value), xytext=(5, -4), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    looks = {"gat": (BLUE, "o", -0.035, "GAT"), "han": (ORANGE, "s", 0.035, model_name("han_2"))}
    for name, (colour, marker, shift, label) in looks.items():
        points = data["series"][name]
        x = np.array(hops, dtype=float) + shift
        y = np.array([points[h][0] for h in hops])
        low, high = (np.array([points[h][i] for h in hops]) for i in (1, 2))
        ax.vlines(x, low, high, color=colour, linewidth=1.0, zorder=3)
        ax.plot(x, y, color=colour, linewidth=1.5, marker=marker, markersize=6.5, markeredgecolor="white", markeredgewidth=1.2,
                solid_joinstyle="round", solid_capstyle="round", zorder=4, label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(9, 3), textcoords="offset points", va="center", fontsize=8.5,
                    color=colour)                     # the only label of the series: no legend repeats it
    ax.set_xlim(-0.3, right + 1.05)
    ax.set_xticks(hops, [str(h) for h in hops])
    ax.set_xlabel("Number of hops (0: no message passing)", loc="left")
    ax.set_ylabel("Mean AUC-PR, test split")
    ax.grid(axis="x", visible=False)
    ax.spines["bottom"].set_bounds(-0.3, right)
    fig.savefig(out / f"{figure.name}.pdf", metadata=PDF_METADATA)
    plt.close(fig)


# ---------------------------------------------------------------- attention


def attention(src: Sources) -> Figure:
    stored = src.score(ATTENTION_FILE)
    rows = {}
    for model in ATTENTION_ROWS:
        entry = stored["models"][model]
        rows[model] = {kind: {cat: [entry[kind][str(seed)][f"auc_roc/{cat}"] for seed in entry["seeds"]] for cat in CATEGORY_KEYS}
                       for kind in ("attention", "score")}
        rows[model]["seeds"] = len(entry["seeds"])
    caption = ("The attention weight against the score of the model as detectors of substituted references, test split of "
               "the main set: AUC-ROC by category, one point per seed; the attention weight is used as in "
               r"Table~\ref{tab:attention}. The vertical line is the chance level.")
    return Figure("attention", caption, data={"rows": rows})


def draw_attention(figure: Figure, out: Path) -> None:
    rows = figure.data["rows"]
    models = list(rows)
    fig, axes = plt.subplots(1, len(CATEGORY_KEYS), figsize=(WIDTH, 0.32 * len(models) + 0.9), sharey=True)
    looks = {"attention": (BLUE, "o", "Attention weight"), "score": (ORANGE, "s", "Model score")}
    for ax, cat in zip(axes, CATEGORY_KEYS, strict=True):
        ax.axvline(0.5, color=INK_SOFT, linewidth=0.8, zorder=2)
        for position, model in enumerate(models):
            for kind, (colour, marker, label) in looks.items():
                values = rows[model][kind][cat]
                ax.plot(values, [position] * len(values), linestyle="none", marker=marker, markersize=5.5, color=colour,
                        markeredgecolor="white", markeredgewidth=0.9, alpha=0.9, zorder=4,
                        label=label if position == 0 else None)
        ax.set_title(CATEGORY_NAMES[cat], loc="left")
        ax.set_xlim(0.45, 1.0)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_ylim(len(models) - 0.45, -0.55)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("AUC-ROC")
    axes[0].set_yticks(range(len(models)), [f"{model_name(m)} ({rows[m]['seeds']} seeds)" for m in models])
    axes[0].tick_params(axis="y", colors=INK)
    # the vertical line of the chance level is in every panel and named in the caption, not in one panel only
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 1.06), ncols=2, frameon=False, handletextpad=0.2,
               columnspacing=1.2)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out / f"{figure.name}.pdf", metadata=PDF_METADATA)
    plt.close(fig)


# ---------------------------------------------------------------- all figures

FIGURES = {"depth": (depth, draw_depth), "attention": (attention, draw_attention)}


def build(src: Sources) -> list[Figure]:
    """Every figure with its data and the files they were read in."""
    built = []
    for make, _ in FIGURES.values():
        src.used.clear()
        figure = make(src)
        figure.sources = sorted(src.used)
        built.append(figure)
    src.used.clear()
    return built


def draw(figures: list[Figure], out: Path) -> list[Path]:
    """Writes the PDF of each figure under ``out`` (paper/figures)."""
    logging.getLogger("fontTools").setLevel(logging.WARNING)   # the subsetting of the fonts logs every glyph
    style()
    out.mkdir(parents=True, exist_ok=True)
    for figure in figures:
        FIGURES[figure.name][1](figure, out)
    return [out / f"{figure.name}.pdf" for figure in figures]
