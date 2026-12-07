"""Feature distributions and separability -> ``reports/04_features.md`` and its figures.

Every metric is given per thematic category: a type of negative against the positives of the same
category. Models are trained on the train split and scored on the test split.

Stop point: the AUC of a gradient boosting on the structural features alone must not exceed
``features.structure_auc_stop`` in any category.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from citation_relevance.data.extract import fmt, now
from citation_relevance.data.labels import CATEGORIES, NEG_TYPES
from citation_relevance.data.labels_report import CATEGORY_FR, within
from citation_relevance.data.stats import AXIS, BLUE, GRID, INK_SOFT, ORANGE, num, pct, save, style
from citation_relevance.features.edge_features import BOOLEAN_FEATURES, FEATURES, STRUCTURE, TEXT
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("features_report")

AQUA = "#00b894"
KEYS = ("global", *NEG_TYPES)
FEATURE_FR = {
    "cosine_similarity": "similarité cosinus", "year_gap": "écart d'années",
    "cited_citation_percentile": "rang centile de citations du cité", "topic_jaccard": "Jaccard des topics",
    "shares_author": "auteur commun", "same_source": "même revue", "bibliographic_coupling": "couplage bibliographique",
    "co_citation": "co-citation", "n_references_citing": "autres références citant le cité",
    "cocitation_with_references": "co-citation avec les autres références",
}
SETS = {"Texte seul": TEXT, "Structure seule": STRUCTURE, "Ensemble": FEATURES}


def judgeable(frame: pd.DataFrame, papers: pd.DataFrame, min_words: int) -> pd.Series:
    """Pairs a human can judge on the text: both papers in English, cited abstract of at least ``min_words`` words."""
    info = papers.set_index("paper_id")
    english = info.language == "en"
    return (frame.citing_id.map(english) & frame.cited_id.map(english)
            & (frame.cited_id.map(info.abstract_n_words) >= min_words)).astype(bool)


def auc_by_type(score: pd.Series, test: pd.DataFrame) -> dict[str, float]:
    out = {"global": float(roc_auc_score(test.label, score))}
    for kind in NEG_TYPES:
        part = within(test, kind)
        out[kind] = float(roc_auc_score(part.label, score.loc[part.index]))
    return out


def boosting_auc(frame: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """AUC on the test split of a gradient boosting trained on the train split."""
    train, test = frame[frame.split == "train"], frame[frame.split == "test"]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    model.fit(train[columns].astype(float), train.label)
    return auc_by_type(pd.Series(model.predict_proba(test[columns].astype(float))[:, 1], index=test.index), test)


def distribution_rows(frame: pd.DataFrame) -> list[tuple[str, list[str]]]:
    """For each feature, a few statistics for the positives of each category and the negatives of its type."""
    groups = []
    for kind in NEG_TYPES:
        part = within(frame, kind)
        groups += [part[part.label == 1], part[part.label == 0]]
    rows = []
    for name in FEATURES:
        label = FEATURE_FR[name]
        if name in BOOLEAN_FEATURES:
            rows.append((f"{label} : part", [pct(g[name].mean(), 2) for g in groups]))
        elif name in STRUCTURE:
            rows.append((f"{label} : part > 0", [pct((g[name] > 0).mean()) for g in groups]))
            rows.append((f"{label} : moyenne", [num(g[name].mean(), 2) for g in groups]))
            rows.append((f"{label} : P90", [num(g[name].quantile(0.9), 0) for g in groups]))
        else:
            digits = 0 if name == "year_gap" else 3
            for stat, q in (("P10", 0.1), ("médiane", 0.5), ("P90", 0.9)):
                rows.append((f"{label} : {stat}", [num(g[name].quantile(q), digits) for g in groups]))
    return rows


# ====================================================================== figures
def fig_feature_auc(single: dict[str, dict[str, float]], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = sorted(FEATURES, key=lambda n: single[n]["global"])
    for kind, color, marker in zip(NEG_TYPES, (BLUE, ORANGE, AQUA), ("o", "s", "D"), strict=True):
        ax.scatter([single[n][kind] for n in names], range(len(names)), s=55, color=color, marker=marker, zorder=3,
                   label=f"{kind} contre les positifs de sa catégorie", edgecolor="white", linewidth=1)
    ax.axvline(0.5, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(range(len(names)), [FEATURE_FR[n] for n in names])
    ax.set_xlim(0.4, 1)
    ax.set_xlabel("AUC de la caractéristique seule, sur le test (0,5 = aucun pouvoir de séparation)")
    ax.set_title("Ce que chaque caractéristique sépare, par catégorie thématique")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.spines["left"].set_visible(False)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, handletextpad=0.3)
    return save(fig, out / "04_feature_auc.png")


def fig_cosine(frame: pd.DataFrame, out: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), sharex=True, gridspec_kw={"wspace": 0.18})
    low, high = frame.cosine_similarity.quantile([0.001, 0.999])
    bins = np.linspace(low, high, 46)
    for ax, kind in zip(axes, NEG_TYPES, strict=True):
        part = within(frame, kind)
        for label, color in ((1, BLUE), (0, ORANGE)):
            ax.hist(part.loc[part.label == label, "cosine_similarity"], bins=bins, density=True, histtype="step",
                    linewidth=2, color=color)
        ax.set_title(f"{CATEGORY_FR[CATEGORIES[NEG_TYPES.index(kind)]].capitalize()} ({kind})")
        ax.set_xlabel("similarité cosinus (SPECTER2)")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("densité", color=INK_SOFT)
    handles = [plt.Line2D([], [], color=BLUE, linewidth=2), plt.Line2D([], [], color=ORANGE, linewidth=2)]
    fig.legend(handles, ["vraies références de la catégorie", "négatifs injectés du type correspondant"], fontsize=9,
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    return save(fig, out / "04_cosine_similarity.png")


def fig_models(models: dict[str, dict[str, float]], stop: float, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = list(models)
    for kind, color, marker in zip(NEG_TYPES, (BLUE, ORANGE, AQUA), ("o", "s", "D"), strict=True):
        ax.scatter([models[n][kind] for n in names], range(len(names)), s=70, color=color, marker=marker, zorder=3,
                   label=kind, edgecolor="white", linewidth=1)
    ax.axvline(stop, color=AXIS, linewidth=1)
    ax.annotate(f"point d'arrêt {num(stop, 2)}", (stop, len(names) - 0.55), xytext=(-4, 0), textcoords="offset points",
                ha="right", fontsize=8, color=INK_SOFT)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.5, 1)
    ax.set_xlabel("AUC sur le test du gradient boosting, type contre positifs de sa catégorie")
    ax.set_title("Texte, structure, ensemble")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    return save(fig, out / "04_models.png")


# ====================================================================== report
def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, ann = cfg_all["features"], cfg_all["annotation"]
    frame = pq.read_table(ROOT / cfg["out_dir"] / "edge_features.parquet").to_pandas()
    papers = pq.read_table(ROOT / cfg["tables_dir"] / "papers.parquet",
                           columns=["paper_id", "language", "abstract_n_words"]).to_pandas()
    reports = ROOT / cfg_all["paths"]["reports"]
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    style()
    test = frame[frame.split == "test"]
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    stops: list[str] = []

    single = {name: auc_by_type(test[name].astype(float), test) for name in FEATURES}
    models = {label: boosting_auc(frame, columns) for label, columns in SETS.items()}
    limit = cfg["structure_auc_stop"]
    for kind in NEG_TYPES:
        if models["Structure seule"][kind] > limit:
            stops.append(f"AUC de la structure seule = {num(models['Structure seule'][kind], 3)} dans la catégorie "
                         f"« {CATEGORY_FR[CATEGORIES[NEG_TYPES.index(kind)]]} » (type `{kind}`), au-dessus de "
                         f"{num(limit, 2)}.")

    can_judge = judgeable(test, papers, ann["min_cited_abstract_words"])
    judge_rows = [("Tout le test", test, can_judge)]
    for kind in NEG_TYPES:
        part = within(test, kind)
        judge_rows.append((CATEGORY_FR[CATEGORIES[NEG_TYPES.index(kind)]].capitalize(), part, can_judge.loc[part.index]))

    figs = {"auc": fig_feature_auc(single, figures), "cosine": fig_cosine(frame, figures),
            "models": fig_models(models, limit, figures)}
    columns = []
    for kind in NEG_TYPES:
        columns += [f"Positifs, {CATEGORY_FR[CATEGORIES[NEG_TYPES.index(kind)]]}", f"`{kind}`"]
    counts = frame.groupby(["split", "label"]).size().unstack()

    lines = [
        "# Phase 4 — caractéristiques des arêtes",
        "",
        (f"Rapport généré par `citation_relevance.features.report` le {now()}, à partir de `{cfg['out_dir']}/`."),
        "",
        "## Point d'arrêt",
        "",
        *([f"- **{s}**" for s in stops] or
          [f"- Non déclenché : l'AUC de la structure seule reste sous {num(limit, 2)} dans chaque catégorie."]),
        "",
        "## Ce qui est calculé",
        "",
        (f"- {fmt(len(frame))} arêtes étiquetées ("
         + ", ".join(f"{s} {fmt(counts.loc[s].sum())}" for s in cfg_all["labels"]["splits"]) + f"), {len(FEATURES)} "
         "caractéristiques."),
        (f"- Embeddings : `{cfg['embedding_model']}` avec l'adaptateur `{cfg['embedding_adapter']}`, texte « titre "
         "[SEP] résumé », titre seul quand le cité n'a pas de résumé."),
        ("- **Visibilité** : les quatre caractéristiques de structure sont calculées sur le graphe observé restreint "
         "aux arêtes visibles au split de l'article (train ; train + val ; tout). Les références mises de côté n'y "
         "figurent pas ; les négatifs injectés y figurent comme les vraies références."),
        ("- Aucune caractéristique n'utilise `cited_by_count` brut : seul le rang centile dans l'année de publication "
         "est utilisé."),
        ("- Normalisation (`edge_features_normalized.parquet`) : `log1p` pour les comptages et l'écart d'années, puis "
         "moyenne et écart-type ajustés sur le train uniquement (`scaler.json`)."),
        ("- **Lecture** : chaque type de négatif est comparé aux seuls positifs de la même catégorie thématique. Les "
         "modèles sont entraînés sur le train et évalués sur le test."),
        "",
        "| Caractéristique | Définition |",
        "|---|---|",
        "| similarité cosinus | cosinus entre les embeddings du citant et du cité |",
        "| écart d'années | année du citant − année du cité |",
        "| rang centile de citations du cité | rang parmi les travaux de la même année de publication |",
        "| Jaccard des topics | topics communs / topics de l'un ou l'autre |",
        "| auteur commun, même revue | booléens |",
        "| couplage bibliographique | nombre de références communes au citant et au cité |",
        "| co-citation | nombre d'articles citant à la fois le citant et le cité |",
        "| autres références citant le cité | nombre d'autres références de l'article qui citent le cité |",
        ("| co-citation avec les autres références | nombre de travaux tiers citant le cité et au moins une autre "
         "référence de l'article |"),
        "",
        "## Distribution de chaque caractéristique, par label et par type (tous splits)",
        "",
        "| | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
        *[row(label, values) for label, values in distribution_rows(frame)],
        "",
        f"![Similarité cosinus par catégorie](figures/{figs['cosine']})",
        "",
        "## AUC de chaque caractéristique seule (test)",
        "",
        ("La valeur brute de la caractéristique sert de score. Une AUC sous 0,5 signifie que la caractéristique est "
         "plus élevée chez les négatifs."),
        "",
        "| Caractéristique | Global | facile | dur | tres_dur |",
        "|---|---|---|---|---|",
        *[row(FEATURE_FR[name], [num(single[name][k], 3) for k in KEYS])
          for name in sorted(FEATURES, key=lambda n: -single[n]["global"])],
        "",
        f"![AUC de chaque caractéristique](figures/{figs['auc']})",
        "",
        "## Gradient boosting : texte, structure, ensemble (test)",
        "",
        "| Variables | Global | facile | dur | tres_dur |",
        "|---|---|---|---|---|",
        *[row(f"{label} ({len(SETS[label])})", [num(models[label][k], 3) for k in KEYS]) for label in SETS],
        "",
        ("- Texte seul : similarité cosinus. Structure seule : couplage bibliographique, co-citation, autres "
         "références citant le cité, co-citation avec les autres références. Ensemble : les dix caractéristiques."),
        "",
        f"![Texte, structure, ensemble](figures/{figs['models']})",
        "",
        "## Paires jugeables dans le test",
        "",
        (f"Une paire est jugeable sur le texte quand le citant et le cité sont en anglais et que le cité a un résumé "
         f"d'au moins {ann['min_cited_abstract_words']} mots. L'annotation humaine est tirée parmi ces paires ; le "
         "taux de références non pertinentes qu'elle estime vaut pour cette sous-population."),
        "",
        "| | Arêtes | Jugeables | Part | Vraies références jugeables | Part |",
        "|---|---|---|---|---|---|",
        *[row(label, [fmt(len(part)), fmt(mask.sum()), pct(mask.mean()), fmt(mask[part.label == 1].sum()),
                      pct(mask[part.label == 1].mean())]) for label, part, mask in judge_rows],
        "",
    ]
    path = reports / "04_features.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path, stops


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path, stops = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    if stops:
        print("POINT D'ARRÊT :")
        for stop in stops:
            print(" -", stop)
    else:
        print("point d'arrêt non déclenché")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

