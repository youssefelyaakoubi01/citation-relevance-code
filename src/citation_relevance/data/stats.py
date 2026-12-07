"""Statistics, figures and report of the cleaned tables -> ``reports/02_stats.md``.

Every number of the report is computed here from ``data/processed/pilot`` (and, for the eligible
population and the extraction date, from the files of the extraction). Nothing is typed by hand.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from citation_relevance.data.clean import EDGE_COUNTERS, SCHEMAS
from citation_relevance.data.extract import fmt, now
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("stats")

# chart colours: one hue per series in a fixed order, neutral inks for text and axes
BLUE, BLUE_LIGHT, ORANGE = "#257de0", "#84b9f3", "#f47230"
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NODE_LABELS = {
    "papers_corpus": "Articles du corpus", "papers_cited": "Travaux cités (hors corpus)", "authors": "Auteurs",
    "institutions": "Institutions", "sources": "Sources", "topics": "Topics",
}
EDGE_LABELS = {
    "cites_target": "cites — à classer (citant dans le corpus)", "cites_context": "cites — contexte",
    "written_by": "written_by", "affiliated_with": "affiliated_with", "has_topic": "has_topic",
    "published_in": "published_in",
}
ODD_TYPES = ("paratext", "erratum", "retraction", "editorial", "letter", "dataset", "peer-review", "other")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f} %".replace(".", ",")


def num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# ====================================================================== loading
def load_tables(processed: Path) -> dict[str, pd.DataFrame]:
    """Every table as a DataFrame; the abstract text itself is not needed and is left on disk."""
    tables = {}
    for name in SCHEMAS:
        columns = [c for c in SCHEMAS[name].names if c != "abstract"]
        tables[name] = pq.read_table(processed / f"{name}.parquet", columns=columns).to_pandas()
    return tables


# ====================================================================== computations
def node_edge_counts(t: dict[str, pd.DataFrame]) -> tuple[dict[str, int], dict[str, int]]:
    in_corpus = t["papers"].in_corpus
    nodes = {"papers_corpus": int(in_corpus.sum()), "papers_cited": int((~in_corpus).sum()),
             "authors": len(t["authors"]), "institutions": len(t["institutions"]), "sources": len(t["sources"]),
             "topics": len(t["topics"])}
    target = t["cites"].citing_in_corpus
    edges = {"cites_target": int(target.sum()), "cites_context": int((~target).sum()),
             "written_by": len(t["written_by"]), "affiliated_with": len(t["affiliated_with"]),
             "has_topic": len(t["has_topic"]), "published_in": len(t["published_in"])}
    return nodes, edges


def reference_counts(papers: pd.DataFrame, cites: pd.DataFrame) -> pd.DataFrame:
    """One row per corpus article: references listed by OpenAlex (``raw``) and kept in ``cites`` (``kept``)."""
    corpus = papers.loc[papers.in_corpus, ["paper_id", "publication_year", "n_references_raw", "cited_by_count"]]
    kept = cites.loc[cites.citing_in_corpus].groupby("citing_id").size().rename("kept")
    out = corpus.merge(kept, left_on="paper_id", right_index=True, how="left")
    out["kept"] = out["kept"].fillna(0).astype(int)
    out = out.rename(columns={"n_references_raw": "raw", "publication_year": "year"}).reset_index(drop=True)
    return out.astype({"year": int, "raw": int})


def self_citation_edges(target: pd.DataFrame, written_by: pd.DataFrame) -> pd.DataFrame:
    """Edges with ``comparable`` (both papers have authors) and ``is_self`` (at least one shared author)."""
    authorship = written_by[["paper_id", "author_id"]].drop_duplicates()
    left = target[["citing_id", "cited_id"]].merge(authorship.rename(columns={"paper_id": "citing_id"}),
                                                   on="citing_id")
    shared = left.merge(authorship.rename(columns={"paper_id": "cited_id"}), on=["cited_id", "author_id"])
    pairs = shared[["citing_id", "cited_id"]].drop_duplicates()
    pairs["is_self"] = True
    out = target[["citing_id", "cited_id"]].merge(pairs, on=["citing_id", "cited_id"], how="left")
    out["is_self"] = out["is_self"].eq(True)
    has_authors = set(authorship.paper_id)
    out["comparable"] = out.citing_id.isin(has_authors) & out.cited_id.isin(has_authors)
    return out


def retracted_summary(papers: pd.DataFrame, cites: pd.DataFrame) -> dict[str, Any]:
    """Retracted works cited by corpus articles."""
    retracted = set(papers.loc[papers.is_retracted, "paper_id"])
    edges = cites.loc[cites.citing_in_corpus & cites.cited_id.isin(retracted)]
    year = papers.set_index("paper_id").publication_year
    return {
        "retracted_papers_total": len(retracted),
        "retracted_in_corpus": int(papers.loc[papers.in_corpus, "is_retracted"].sum()),
        "retracted_cited_works": int(edges.cited_id.nunique()),
        "edges": len(edges),
        "citing_articles": int(edges.citing_id.nunique()),
        "edges_by_citing_year": edges.citing_id.map(year).value_counts().sort_index().to_dict(),
    }


def quantiles(values: pd.Series) -> dict[str, float]:
    q = values.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"mean": float(values.mean()), "p5": q[0.05], "p25": q[0.25], "median": q[0.5], "p75": q[0.75],
            "p95": q[0.95], "p99": q[0.99], "min": int(values.min()), "max": int(values.max())}


# ====================================================================== figures
def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 170, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK_SOFT, "axes.edgecolor": AXIS,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def thousands(ax: plt.Axes, axis: str = "y") -> None:
    formatter = matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


def save(fig: plt.Figure, path: Path) -> str:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path.name


def year_bars(ax: plt.Axes, series: pd.Series, incomplete: tuple[int, ...] = (), short: bool = False) -> None:
    """Thin bars by year; the years flagged as incomplete get the lighter step of the same hue."""
    years = [int(y) for y in series.index]
    ax.bar(years, series.values, width=0.62, color=[BLUE_LIGHT if y in incomplete else BLUE for y in years])
    # in a narrow panel the years are written '17, '18, ... so that the labels do not touch
    ax.set_xticks(years, [f"'{y % 100:02d}" for y in years] if short else years)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["left"].set_visible(False)


def incomplete_legend(ax: plt.Axes, incomplete: tuple[int, ...]) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=BLUE_LIGHT)]
    label = f"{incomplete[0]}-{incomplete[-1]} : années incomplètes"
    ax.legend(handles, ["années complètes", label], fontsize=8, ncol=2, loc="upper left",
              bbox_to_anchor=(0, -0.2), handlelength=1.2, columnspacing=1.2)


def fig_nodes_edges(nodes: dict, edges: dict, out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.75})
    for ax, counts, labels, title in ((axes[0], nodes, NODE_LABELS, "Nœuds par type"),
                                      (axes[1], edges, EDGE_LABELS, "Arêtes par type")):
        items = sorted(counts.items(), key=lambda kv: kv[1])
        ax.scatter([v for _, v in items], range(len(items)), s=70, color=BLUE, zorder=3)
        for i, (_, value) in enumerate(items):
            ax.annotate(fmt(value), (value, i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_yticks(range(len(items)), [labels[k] for k, _ in items])
        ax.set_xscale("log")
        ax.set_xlim(min(counts.values()) / 2.5, max(counts.values()) * 12)
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("nombre (échelle logarithmique)")
    return save(fig, out / "02_nodes_edges.png")


def fig_references(refs: pd.DataFrame, out: Path, clip: int = 150) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(0, clip + 5, 5)
    ax.hist(refs.kept.clip(upper=clip), bins=bins, color=BLUE, rwidth=0.82, label="références conservées")
    counts, _ = np.histogram(refs.raw.clip(upper=clip), bins=bins)
    ax.step(bins, np.append(counts, counts[-1]), where="post", color=ORANGE, linewidth=2,
            label="références listées par OpenAlex")
    median = refs.kept.median()
    ax.axvline(median, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"médiane {median:.0f}", (median, ax.get_ylim()[1]), xytext=(5, -12), textcoords="offset points",
                fontsize=9, color=INK_SOFT)
    over = int((refs.kept > clip).sum())
    ax.set_xlabel(f"références par article du corpus (classes de 5 ; la dernière regroupe les {over} articles "
                  f"au-delà de {clip})")
    ax.set_ylabel("articles")
    ax.set_title("Distribution du nombre de références par article")
    ax.legend(fontsize=9)
    thousands(ax)
    ax.spines["left"].set_visible(False)
    return save(fig, out / "02_references_per_article.png")


def fig_articles_per_year(corpus_by_year: pd.Series, eligible: pd.Series, cited_by_year: pd.Series,
                          incomplete: tuple[int, ...], first_cited_year: int, out: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"wspace": 0.3})
    year_bars(axes[0], eligible, incomplete, short=True)
    axes[0].set_title("Articles éligibles dans OpenAlex")
    incomplete_legend(axes[0], incomplete)
    year_bars(axes[1], corpus_by_year, incomplete, short=True)
    axes[1].set_title("Articles du corpus après nettoyage")
    cited = cited_by_year[cited_by_year.index >= first_cited_year]
    axes[2].bar(cited.index.astype(int), cited.values, width=0.7, color=BLUE)
    axes[2].set_title("Travaux cités")
    axes[2].set_xlabel(f"année de publication (depuis {first_cited_year})")
    axes[2].spines["left"].set_visible(False)
    for ax in axes:
        thousands(ax)
    for ax in axes[:2]:
        ax.set_xlabel(f"année de publication ({int(eligible.index[0])}-{int(eligible.index[-1])})", labelpad=2)
        ax.xaxis.set_label_coords(0.5, -0.09)
    return save(fig, out / "02_articles_per_year.png")


def fig_self_citations(by_year: pd.Series, overall: float, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    years = by_year.index.astype(int)
    ax.plot(years, 100 * by_year.values, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(100 * overall, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"ensemble : {pct(overall)}", (years[-1], 100 * overall), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=9, color=INK_SOFT)
    for year in (years[0], years[-1]):
        ax.annotate(pct(by_year[year]), (year, 100 * by_year[year]), xytext=(0, -15), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.set_ylim(0, max(100 * by_year.max(), 100 * overall) * 1.35)
    ax.set_xticks(years)
    ax.set_ylabel("% des arêtes à classer")
    ax.set_xlabel("année de publication de l'article citant")
    ax.set_title("Part des auto-citations (au moins un auteur commun)")
    ax.spines["left"].set_visible(False)
    return save(fig, out / "02_self_citations.png")


def fig_retracted(edges_by_year: dict, years: list[int], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    series = pd.Series({y: edges_by_year.get(y, 0) for y in years})
    year_bars(ax, series)
    for year, value in series.items():
        ax.annotate(str(int(value)), (year, value), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_SOFT)
    ax.set_ylabel("citations vers un travail rétracté")
    ax.set_xlabel("année de publication de l'article citant")
    ax.set_title("Citations de travaux rétractés par les articles du corpus")
    return save(fig, out / "02_retracted_cited.png")


def fig_recent_years(per_year: pd.DataFrame, incomplete: tuple[int, ...], out: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.22})
    year_bars(axes[0], per_year.median_cited_by, incomplete)
    axes[0].set_title("Citations reçues par article (médiane)")
    incomplete_legend(axes[0], incomplete)
    year_bars(axes[1], per_year.mean_refs_raw, incomplete)
    axes[1].set_title("Références listées par article (moyenne)")
    for ax in axes:
        ax.set_xlabel("année de publication")
    return save(fig, out / "02_recent_years.png")


# ====================================================================== report
def edge_loss_lines(summary: dict) -> list[str]:
    labels = {"raw": "listées dans les données brutes", "kept": "**conservées**",
              "redirected": "… dont redirigées vers le représentant d'un doublon",
              "lost_citing_removed": "perdues : article citant retiré",
              "lost_cited_no_metadata": "perdues : cité sans métadonnées (jamais téléchargé)",
              "lost_cited_removed": "perdues : cité retiré au nettoyage",
              "lost_self_loop": "perdues : boucle créée par une fusion",
              "lost_repeated_after_merge": "perdues : arête répétée après fusion"}
    lines = ["| Citations | À classer (citant dans le corpus) | Contexte (citant hors corpus) |", "|---|---|---|"]
    lines += [f"| {labels[k]} | {fmt(summary['edges']['target'][k])} | {fmt(summary['edges']['context'][k])} |"
              for k in EDGE_COUNTERS]
    return lines


def build_report(cfg: dict) -> Path:
    cleaning = cfg["cleaning"]
    processed, raw = ROOT / cleaning["out_dir"], ROOT / cleaning["raw_dir"]
    reports = ROOT / cfg["paths"]["reports"]
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    style()

    summary = json.loads((processed / "cleaning_summary.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((raw / "checkpoint.json").read_text(encoding="utf-8"))
    extraction_date = json.loads((raw / "run_stats.json").read_text(encoding="utf-8"))["runs"][0]["started"][:10]
    extraction_year = int(extraction_date[:4])
    y0, y1 = cfg["openalex"]["year_start"], cfg["openalex"]["year_end"]
    years = list(range(y0, y1 + 1))
    incomplete = tuple(y for y in years if y >= extraction_year - 1)

    t = load_tables(processed)
    papers, cites = t["papers"], t["cites"]
    corpus, cited = papers[papers.in_corpus], papers[~papers.in_corpus]
    target = cites[cites.citing_in_corpus]
    year_of = papers.set_index("paper_id").publication_year
    nodes, edges = node_edge_counts(t)

    refs = reference_counts(papers, cites)
    q_raw, q_kept = quantiles(refs.raw), quantiles(refs.kept)
    per_year = refs.groupby("year").agg(n=("paper_id", "size"), mean_refs_raw=("raw", "mean"),
                                        mean_refs_kept=("kept", "mean"), mean_cited_by=("cited_by_count", "mean"),
                                        median_cited_by=("cited_by_count", "median"),
                                        never_cited=("cited_by_count", lambda s: float((s == 0).mean())))
    eligible = pd.Series({int(y): n for y, n in (checkpoint.get("eligible_by_year") or {}).items()}).sort_index()
    cited_by_year = cited.publication_year.dropna().astype(int).value_counts().sort_index()

    selfc = self_citation_edges(target, t["written_by"])
    comparable = selfc[selfc.comparable]
    self_share = float(comparable.is_self.mean())
    self_by_year = comparable.groupby(comparable.citing_id.map(year_of)).is_self.mean()
    retracted = retracted_summary(papers, cites)

    # ---- quantities used by the list of anomalies
    cited_year, citing_year = target.cited_id.map(year_of), target.citing_id.map(year_of)
    later = cited_year > citing_year
    n_authors = t["written_by"].groupby("paper_id").size()
    with_authors, with_source = set(t["written_by"].paper_id), set(t["published_in"].paper_id)
    complete = per_year.loc[[y for y in years if y not in incomplete]]
    odd_types = cited.type.value_counts().reindex(list(ODD_TYPES)).dropna().astype(int)
    in_corpus_targets = int(target.cited_id.isin(set(corpus.paper_id)).sum())
    languages = corpus.language.fillna("inconnue").value_counts()
    biggest = refs.loc[refs.raw.idxmax()]
    context = summary["edges"]["context"]

    figs = {
        "nodes": fig_nodes_edges(nodes, edges, figures),
        "refs": fig_references(refs, figures),
        "years": fig_articles_per_year(per_year.n, eligible, cited_by_year, incomplete, 1990, figures),
        "self": fig_self_citations(self_by_year, self_share, figures),
        "retracted": fig_retracted(retracted["edges_by_citing_year"], years, figures),
        "recent": fig_recent_years(per_year, incomplete, figures),
    }

    removed = summary["removed"]
    reasons = {"no_title": "sans titre", "short_abstract": f"résumé de moins de {summary['min_abstract_words']} mots",
               "duplicate": "doublon fusionné", "same_id": "identifiant répété"}
    lines = [
        "# Phase 2 — nettoyage, tables normalisées et statistiques",
        "",
        (f"Rapport généré par `citation_relevance.data.stats` le {now()}, à partir des tables de "
         f"`{cleaning['out_dir']}/`. Données extraites d'OpenAlex le {extraction_date}."),
        "",
        "## Nettoyage",
        "",
        "| | Articles du corpus | Travaux cités |",
        "|---|---|---|",
        f"| Lus | {fmt(summary['read']['corpus'])} | {fmt(summary['read']['cited'])} |",
        *[f"| Retirés : {label} | {fmt(removed['corpus'].get(k, 0))} | {fmt(removed['cited'].get(k, 0))} |"
          for k, label in reasons.items()],
        f"| **Gardés** | **{fmt(summary['kept']['corpus'])}** | **{fmt(summary['kept']['cited'])}** |",
        "",
        (f"- Le filtre « résumé de moins de {summary['min_abstract_words']} mots » ne s'applique qu'aux articles du "
         "corpus ; un travail cité est gardé dès qu'il a un titre."),
        ("- Doublons fusionnés : "
         f"{fmt(summary['duplicates_merged_by_rule'].get('same_doi', 0))} par DOI identique, "
         f"{fmt(summary['duplicates_merged_by_rule'].get('same_title_year_author', 0))} par titre normalisé + année "
         "+ auteur commun. Les citations vers un doublon sont redirigées vers le travail gardé."),
        "",
        *edge_loss_lines(summary),
        "",
        "## Nœuds et arêtes par type",
        "",
        "| Nœuds | Nombre |",
        "|---|---|",
        *[f"| {NODE_LABELS[k]} | {fmt(v)} |" for k, v in nodes.items()],
        f"| **Articles au total** | **{fmt(len(papers))}** |",
        "",
        "| Arêtes | Nombre |",
        "|---|---|",
        *[f"| {EDGE_LABELS[k]} | {fmt(v)} |" for k, v in edges.items()],
        "",
        (f"- `affiliated_with` compte les triplets (article, auteur, institution) ; cela représente "
         f"{fmt(len(t['affiliated_with'].drop_duplicates(['author_id', 'institution_id'])))} paires "
         "auteur-institution distinctes."),
        (f"- Parmi les {fmt(edges['cites_target'])} arêtes à classer, {fmt(in_corpus_targets)} "
         f"({pct(in_corpus_targets / edges['cites_target'])}) pointent vers un autre article du corpus."),
        "",
        f"![Nœuds et arêtes par type](figures/{figs['nodes']})",
        "",
        "## Références par article du corpus",
        "",
        "| | Moyenne | P5 | P25 | Médiane | P75 | P95 | P99 | Min | Max |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *[f"| {label} | {num(q['mean'])} | {q['p5']:.0f} | {q['p25']:.0f} | {q['median']:.0f} | {q['p75']:.0f} | "
          f"{q['p95']:.0f} | {q['p99']:.0f} | {q['min']} | {fmt(q['max'])} |"
          for label, q in (("Listées par OpenAlex", q_raw), ("Conservées dans `cites`", q_kept))],
        "",
        (f"- Part des références conservées : {pct(refs.kept.sum() / refs.raw.sum())} "
         f"({fmt(refs.kept.sum())} sur {fmt(refs.raw.sum())})."),
        (f"- Articles passés sous 10 références conservées : {fmt((refs.kept < 10).sum())}, dont "
         f"{fmt((refs.kept == 0).sum())} sans aucune."),
        "",
        f"![Distribution du nombre de références](figures/{figs['refs']})",
        "",
        "## Articles par année",
        "",
        ("| Année | Éligibles dans OpenAlex | Corpus après nettoyage | Références listées (moy.) | "
         "Citations reçues (médiane) | Citations reçues (moy.) | Jamais cités |"),
        "|---|---|---|---|---|---|---|",
        *[f"| {y} | {fmt(eligible.get(y, 0))} | {fmt(per_year.n.get(y, 0))} | {num(per_year.mean_refs_raw[y])} | "
          f"{per_year.median_cited_by[y]:.0f} | {num(per_year.mean_cited_by[y])} | {pct(per_year.never_cited[y])} |"
          for y in years],
        "",
        f"![Articles par année](figures/{figs['years']})",
        "",
        "## Auto-citations",
        "",
        ("Une arête est une auto-citation quand l'article citant et le travail cité ont au moins un auteur commun "
        "(même identifiant d'auteur OpenAlex)."),
        "",
        (f"- Arêtes à classer dont les deux articles ont des auteurs : {fmt(len(comparable))} sur "
         f"{fmt(len(selfc))}."),
        f"- Auto-citations : **{fmt(comparable.is_self.sum())}**, soit **{pct(self_share)}** de ces arêtes.",
        (f"- Par année du citant : de {pct(self_by_year.min())} ({int(self_by_year.idxmin())}) à "
         f"{pct(self_by_year.max())} ({int(self_by_year.idxmax())})."),
        (f"- Articles du corpus avec au moins une auto-citation : "
         f"{fmt(comparable.loc[comparable.is_self, 'citing_id'].nunique())} sur {fmt(len(corpus))}."),
        ("- La part baisse avec l'année du citant. Cause non établie : ce peut être une évolution réelle ou un "
         "identifiant d'auteur moins bien consolidé par OpenAlex pour les publications récentes."),
        "",
        f"![Part des auto-citations](figures/{figs['self']})",
        "",
        "## Articles rétractés cités",
        "",
        f"- Travaux rétractés cités par le corpus : **{fmt(retracted['retracted_cited_works'])}**.",
        (f"- Citations vers ces travaux : **{fmt(retracted['edges'])}**, faites par "
         f"{fmt(retracted['citing_articles'])} articles du corpus."),
        f"- Articles du corpus eux-mêmes rétractés : {fmt(retracted['retracted_in_corpus'])}.",
        "",
        f"![Citations de travaux rétractés](figures/{figs['retracted']})",
        "",
        "## Anomalies",
        "",
        f"### Années récentes incomplètes ({incomplete[0]}-{incomplete[-1]})",
        "",
        (f"- L'extraction date du {extraction_date} : l'année {extraction_year} n'est pas terminée et l'indexation "
         f"d'OpenAlex a du retard sur les publications récentes. Les {fmt(eligible.get(extraction_year, 0))} articles "
         f"éligibles de {extraction_year} sont un minimum provisoire."),
        *[(f"- {y} : médiane de {per_year.median_cited_by[y]:.0f} citations reçues par article, contre "
           f"{complete.median_cited_by.median():.0f} (médiane des années {complete.index[0]}-{complete.index[-1]}) ; "
           f"{pct(per_year.never_cited[y])} des articles n'ont encore jamais été cités.") for y in incomplete],
        (f"- Les moyennes de citations sont tirées par quelques articles très cités (maximum "
         f"{fmt(corpus.cited_by_count.max())} citations, 99e centile {fmt(corpus.cited_by_count.quantile(0.99))}) : "
         "préférer la médiane."),
        (f"- Références listées par article : {num(per_year.mean_refs_raw[incomplete[-1]])} en {incomplete[-1]}, "
         f"contre {num(per_year.mean_refs_raw[incomplete[0] - 1])} en {incomplete[0] - 1}. Les listes de références "
         "des articles récents peuvent être encore partielles."),
        ("- Conséquence : `cited_by_count` n'est pas comparable entre années, et toute variable ou étiquette fondée "
         "sur les citations reçues doit tenir compte de l'âge de l'article."),
        "",
        f"![Années récentes](figures/{figs['recent']})",
        "",
        "### Échantillonnage",
        "",
        (f"- Le corpus contient {fmt(cfg['extraction']['per_year'])} articles par année par construction (tirage "
         f"aléatoire), alors que la population éligible passe de {fmt(eligible.iloc[0])} en {eligible.index[0]} à "
         f"{fmt(eligible.iloc[-1])} en {eligible.index[-1]}. Le taux de sondage va donc de "
         f"{pct(per_year.n.iloc[0] / eligible.iloc[0])} à {pct(per_year.n.iloc[-1] / eligible.iloc[-1])} : les années "
         "anciennes sont sur-représentées par rapport à la production réelle."),
        (f"- Seules {fmt(in_corpus_targets)} arêtes à classer relient deux articles du corpus : le graphe interne au "
         "corpus est très peu dense, presque toutes les arêtes pointent vers des travaux cités hors corpus."),
        (f"- Les arêtes de contexte sont partielles : sur {fmt(context['raw'])} références listées par les travaux "
         f"cités, seules {fmt(context['kept'])} ({pct(context['kept'] / context['raw'])}) pointent vers un article "
         "présent dans les tables."),
        "",
        "### Dates",
        "",
        (f"- Arêtes à classer dont le travail cité est postérieur à l'article citant : {fmt(later.sum())}, dont "
         f"{fmt((cited_year - citing_year >= 2).sum())} avec deux ans d'écart ou plus (préprints datés avant leur "
         "version finale, erreurs de date)."),
        (f"- Travaux cités sans année de publication : {fmt(cited.publication_year.isna().sum())} ; antérieurs à "
         f"1900 : {fmt((cited.publication_year < 1900).sum())} (le plus ancien : "
         f"{int(cited.publication_year.min())}) ; postérieurs à {extraction_year} : "
         f"{fmt((cited.publication_year > extraction_year).sum())}."),
        "",
        "### Contenu",
        "",
        (f"- Articles du corpus non anglais : {fmt(len(corpus) - languages.get('en', 0))} "
         f"({pct(1 - languages.get('en', 0) / len(corpus))}) ; principales langues : "
         + ", ".join(f"{k} {fmt(v)}" for k, v in languages.drop('en', errors='ignore').head(5).items()) + "."),
        (f"- Résumés de plus de 1 000 mots dans le corpus : {fmt((corpus.abstract_n_words > 1000).sum())} "
         f"(maximum {fmt(corpus.abstract_n_words.max())} mots) ; probablement du texte intégral ou plusieurs "
         "résumés concaténés."),
        (f"- Travaux cités sans résumé : {fmt((cited.abstract_n_words == 0).sum())} "
         f"({pct((cited.abstract_n_words == 0).mean())}) ; avec un résumé de moins de "
         f"{summary['min_abstract_words']} mots : "
         f"{fmt(((cited.abstract_n_words > 0) & (cited.abstract_n_words < summary['min_abstract_words'])).sum())}. "
         f"{fmt(int(target.cited_id.isin(set(cited.loc[cited.abstract_n_words == 0, 'paper_id'])).sum()))} arêtes à "
         "classer pointent vers un travail sans résumé."),
        ("- Types inhabituels parmi les travaux cités : "
         + (", ".join(f"{k} {fmt(v)}" for k, v in odd_types.items()) or "aucun") + "."),
        (f"- Travaux cités masqués par défaut dans les listes d'OpenAlex (qualité de métadonnées moindre) : "
         f"{fmt(papers.hidden_by_default.sum())}."),
        "",
        "### Auteurs et sources",
        "",
        (f"- Articles sans aucun auteur identifié : {fmt((~corpus.paper_id.isin(with_authors)).sum())} dans le corpus, "
         f"{fmt((~cited.paper_id.isin(with_authors)).sum())} parmi les cités. L'auto-citation est indéterminable "
         f"pour {fmt(len(selfc) - len(comparable))} arêtes à classer."),
        (f"- Listes d'auteurs plafonnées : {fmt((n_authors >= 100).sum())} articles ont 100 auteurs, le maximum "
         "renvoyé par l'API ; leur liste est tronquée."),
        (f"- Articles sans source : {fmt((~corpus.paper_id.isin(with_source)).sum())} dans le corpus, "
         f"{fmt((~cited.paper_id.isin(with_source)).sum())} parmi les cités."),
        "",
        "### Doublons et valeurs extrêmes",
        "",
        (f"- Paires « même titre, auteur commun, années différentes » non fusionnées (préprint et version publiée) : "
         f"{fmt(summary['same_title_shared_author_other_year_not_merged'])}. Une citation du préprint et une de la "
         "version publiée comptent comme deux travaux cités distincts."),
        (f"- Article du corpus avec le plus de références : `{biggest.paper_id}` ({fmt(biggest.raw)} références, "
         f"{int(biggest.year)}) ; {fmt((refs.raw > 200).sum())} articles en listent plus de 200."),
        "",
    ]
    path = reports / "02_stats.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
