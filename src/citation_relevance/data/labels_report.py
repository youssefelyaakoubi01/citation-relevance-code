"""Shortcut diagnostics of the labeled edges -> ``reports/03_labels.md``.

Every metric is given per type of negative, and a type is always compared with the positives of the
same thematic category (the category the type inherits). Two models trained on the train split and
scored on the test split look for shortcuts: one on the matching variables alone (its AUC must stay
close to 0.5), one with the topic, subfield, source and author variables added.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from citation_relevance.data.extract import fmt, now
from citation_relevance.data.labels import (
    CATEGORIES,
    LEVELS,
    NEG_TYPES,
    Papers,
    class_edges,
    load_papers,
    shares_author,
)
from citation_relevance.data.stats import num, pct
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("labels_report")

MATCHING = ["percentile", "age", "has_abstract"]            # plus the document type
RELATION = ["same_topic", "same_subfield", "same_source", "shares_author"]
CATEGORY_FR = {"autre_sous_domaine": "autre sous-domaine", "meme_sous_domaine_autre_topic": "même sous-domaine, autre topic",
               "meme_topic": "même topic"}
VARIABLES_FR = {"percentile": "rang centile de citations", "age": "écart d'années", "has_abstract": "résumé présent",
                "same_topic": "même topic", "same_subfield": "même sous-domaine", "same_source": "même revue",
                "shares_author": "auteur commun", "cited_by_a_reference": "cité par une autre référence visible"}
KEYS = ("global", *NEG_TYPES)


def edge_features(p: Papers, citing: np.ndarray, cited: np.ndarray) -> pd.DataFrame:
    """The variables of the controls for a set of (citing, cited) pairs."""
    return pd.DataFrame({
        "percentile": p.percentile[cited],
        "age": (p.year[citing] - p.year[cited]).astype(float),
        "has_abstract": p.has_abstract[cited],
        "doc_type": p.doc_type[cited],
        "same_topic": (p.topic[citing] >= 0) & (p.topic[citing] == p.topic[cited]),
        "same_subfield": (p.subfield[citing] >= 0) & (p.subfield[citing] == p.subfield[cited]),
        "same_source": (p.source[citing] >= 0) & (p.source[citing] == p.source[cited]),
        "shares_author": shares_author(p, citing, cited),
    })


def within(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The negatives of a type and the positives of the same thematic category."""
    return frame[frame.thematic_category == CATEGORIES[NEG_TYPES.index(kind)]]


def design(frame: pd.DataFrame, columns: list[str], doc_types: list[str]) -> pd.DataFrame:
    """Numeric matrix: the chosen variables and one indicator per frequent document type."""
    x = frame[columns].astype(float)
    for doc_type in doc_types:
        x[f"type:{doc_type}"] = (frame.doc_type == doc_type).astype(float)
    return x


def auc_by_type(score: pd.Series, test: pd.DataFrame) -> dict[str, float]:
    """AUC on the test split: all edges, then each type against the positives of its category."""
    out = {"global": float(roc_auc_score(test.label, score))}
    for kind in NEG_TYPES:
        part = within(test, kind)
        out[kind] = float(roc_auc_score(part.label, score.loc[part.index]))
    return out


def control(frame: pd.DataFrame, columns: list[str], doc_types: list[str], nonlinear: bool = False) -> dict[str, Any]:
    """Fit on the train split, score the test split."""
    train, test = frame[frame.split == "train"], frame[frame.split == "test"]
    x_train, x_test = design(train, columns, doc_types), design(test, columns, doc_types)
    if nonlinear:
        model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x_train, train.label)
        return {"auc": auc_by_type(pd.Series(model.predict_proba(x_test)[:, 1], index=test.index), test)}
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(x_train), train.label)
    score = pd.Series(model.predict_proba(scaler.transform(x_test))[:, 1], index=test.index)
    return {"auc": auc_by_type(score, test),
            "coefficients": dict(zip(x_train.columns, model.coef_[0].tolist(), strict=True))}


def rule_scores(part: pd.DataFrame, rule: str) -> dict[str, float]:
    """« rule ⇒ positive » on a set of edges: precision, recall, specificity, balanced accuracy."""
    fired, positive = part[rule].to_numpy(dtype=bool), (part.label == 1).to_numpy()
    recall, specificity = fired[positive].mean(), (~fired[~positive]).mean()
    return {"precision": float(positive[fired].mean()) if fired.any() else float("nan"), "recall": float(recall),
            "accepted_negatives": float(1 - specificity), "specificity": float(specificity),
            "balanced_accuracy": float((recall + specificity) / 2)}


def describe(frame: pd.DataFrame) -> dict[str, float]:
    return {"n": len(frame), "percentile_median": frame.percentile.median(), "percentile_mean": frame.percentile.mean(),
            "top_1_percent": (frame.percentile > 0.99).mean(), "age_median": frame.age.median(),
            "age_mean": frame.age.mean(), "same_year": (frame.age == 0).mean(),
            "no_abstract": 1 - frame.has_abstract.mean(), "article": (frame.doc_type == "article").mean(),
            "same_source": frame.same_source.mean(), "shares_author": frame.shares_author.mean(),
            "cited_by_a_reference": frame.cited_by_a_reference.mean(), "cited_retracted": frame.cited_retracted.mean(),
            "cited_non_english": frame.cited_non_english.mean()}


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg = cfg_all["labels"]
    tables, out = ROOT / cfg["tables_dir"], ROOT / cfg["out_dir"]
    p = load_papers(tables, class_edges(cfg))
    labeled = pq.read_table(out / "edges_labeled.parquet").to_pandas()
    summary = json.loads((out / "labels_summary.json").read_text(encoding="utf-8"))
    frame = pd.concat([labeled, edge_features(p, p.index_of(labeled.citing_id), p.index_of(labeled.cited_id))], axis=1)
    test = frame[frame.split == "test"]
    alerts: list[str] = []
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"

    # ---- counts
    splits = list(cfg["splits"])
    neg = frame[frame.label == 0]
    n_neg = neg.groupby(["split", "neg_type"]).size().unstack(fill_value=0).reindex(index=splits, columns=list(NEG_TYPES))
    n_pos = frame[frame.label == 1].groupby("split").size().reindex(splits)
    pos_cat = (frame[frame.label == 1].groupby(["split", "thematic_category"]).size().unstack(fill_value=0)
               .reindex(index=splits, columns=list(CATEGORIES), fill_value=0))
    articles = frame.groupby("split").citing_id.nunique().reindex(splits)

    # ---- relaxation
    relax = neg.groupby(["neg_type", "relaxation"]).size().unstack(fill_value=0)
    relax = relax.reindex(index=list(NEG_TYPES), columns=list(LEVELS), fill_value=0)
    relax_share = relax.div(relax.sum(axis=1), axis=0)
    free_year = relax_share[["annee_libre", "classe_libre"]].sum(axis=1)
    for kind, share in free_year.items():
        if share > cfg["alert_free_year_share"]:
            alerts.append(f"Relâchement : {pct(share)} des négatifs `{kind}` atteignent l'année libre "
                          f"(seuil {pct(cfg['alert_free_year_share'], 0)}).")
    not_replaced = {k: v.get("non_remplacee", 0) for k, v in summary["relaxation"].items()}
    if sum(not_replaced.values()):
        alerts.append(f"{sum(not_replaced.values())} références n'ont pas pu être remplacées : {not_replaced}.")

    # ---- variable by variable, inside each category
    columns: list[tuple[str, pd.DataFrame]] = []
    for kind in NEG_TYPES:
        part = within(frame, kind)
        columns += [(f"Positifs, {CATEGORY_FR[CATEGORIES[NEG_TYPES.index(kind)]]}", part[part.label == 1]),
                    (f"`{kind}`", part[part.label == 0])]
    stats = [describe(part) for _, part in columns]
    ks = {}
    for kind in NEG_TYPES:
        part = within(frame, kind)
        a, b = part[part.label == 0], part[part.label == 1]
        ks[kind] = (float(ks_2samp(a.percentile, b.percentile).statistic), float(ks_2samp(a.age, b.age).statistic))
    top_types = frame.doc_type.value_counts().head(6).index.tolist()

    by_split = {}
    for variable in ("shares_author", "same_source"):
        by_split[variable] = {(s, kind): (within(frame[frame.split == s], kind).groupby("label")[variable].mean())
                              for s in splits for kind in NEG_TYPES}

    # ---- controls
    train_types = frame.loc[frame.split == "train", "doc_type"].value_counts(normalize=True)
    doc_types = train_types[train_types >= 0.005].index.tolist()
    matching = control(frame, MATCHING, doc_types)
    matching_nl = control(frame, MATCHING, doc_types, nonlinear=True)
    joint = control(frame, MATCHING + RELATION, doc_types)
    joint_nl = control(frame, MATCHING + RELATION, doc_types, nonlinear=True)
    tolerance = cfg["matching_auc_tolerance"]
    for name, result in (("régression logistique", matching), ("gradient boosting", matching_nl)):
        for key, auc in result["auc"].items():
            if abs(auc - 0.5) > tolerance:
                alerts.append(f"Contrôle de l'appariement ({name}) : AUC {num(auc, 3)} pour « {key} », "
                              f"hors de 0,5 ± {num(tolerance, 2)}.")
    for name, result in (("régression logistique", joint), ("gradient boosting", joint_nl)):
        for key, auc in result["auc"].items():
            limit = cfg["joint_auc_alert_global"] if key == "global" else cfg["joint_auc_alert_type"]
            if auc > limit:
                alerts.append(f"Contrôle conjoint ({name}) : AUC {num(auc, 3)} pour « {key} », au-dessus de "
                              f"{num(limit, 2)}.")

    # ---- trivial rules on the test split
    rules = {rule: {kind: rule_scores(within(test, kind), rule) for kind in NEG_TYPES}
             for rule in ("cited_by_a_reference", "shares_author", "same_source")}
    topic_before = rule_scores(test[(test.label == 1) | test.neg_type.isin(["facile", "dur"])], "same_topic")
    topic_after = rule_scores(test, "same_topic")

    attributes, moved = summary["attributes"], summary["moved_to_context"]
    share = lambda kind, key: attributes[kind].get(key, 0) / max(1, attributes[kind].get("negatives", 0))
    head = "| | " + " | ".join(label for label, _ in columns) + " |"
    sep = "|---|" + "---|" * len(columns)
    stat_row = lambda label, key, f: row(label, [f(s[key]) for s in stats])

    lines = [
        "# Phase 3 — arêtes étiquetées",
        "",
        (f"Rapport généré par `citation_relevance.data.labels_report` le {now()}, à partir de `{cfg['out_dir']}/` "
         f"(graine {summary['seed']})."),
        "",
        "## Alertes",
        "",
        *([f"- **{a}**" for a in alerts] or ["- Aucune."]),
        "",
        "## Construction",
        "",
        ("- Positifs (label 1) : citations réelles faites par un article du corpus vers un travail daté et non "
         "postérieur à lui."),
        (f"- Négatifs (label 0) : {pct(summary['negative_share'], 0)} des références de chaque article sont retirées "
         "et remplacées chacune par un article non cité. Les références retirées n'apparaissent ni dans les arêtes "
         "étiquetées ni dans le graphe."),
        ("- Chaque négatif hérite de la **catégorie thématique** de la référence qu'il remplace, et son type en "
         "découle : `facile` (cité dans un autre sous-domaine que le citant), `dur` (même sous-domaine, autre topic "
         "principal), `tres_dur` (même topic principal). La catégorie n'est jamais relâchée."),
        ("- Il est aussi apparié sur la classe du rang centile de citations dans l'année "
         f"({len(class_edges(cfg)) + 1} classes, fines au-dessus de 0,95), l'année de publication "
         f"(± {cfg['year_window']} ans) et la présence d'un résumé. Il n'est jamais postérieur au citant, jamais un "
         "travail réellement cité ni une autre version d'un tel travail."),
        ("- Il partage un auteur avec le citant, ou est dans sa revue, quand la référence remplacée le faisait (dans "
         "la limite des candidats), et jamais sinon."),
        f"- Découpage selon l'année du citant : {', '.join(f'{k} {v[0]}-{v[1]}' for k, v in cfg['splits'].items())}.",
        ("- **Lecture des métriques par type** : un type de négatif est toujours comparé aux seuls positifs de la "
         "même catégorie thématique."),
        "",
        "## Effectifs",
        "",
        "| Split | Articles | Positifs | facile | dur | tres_dur | Négatifs | Part de négatifs |",
        "|---|---|---|---|---|---|---|---|",
        *[row(s, [fmt(articles[s]), fmt(n_pos[s]), *[fmt(n_neg.loc[s, k]) for k in NEG_TYPES], fmt(n_neg.loc[s].sum()),
                  pct(n_neg.loc[s].sum() / (n_neg.loc[s].sum() + n_pos[s]))]) for s in splits],
        row("**Total**", [fmt(articles.sum()), fmt(n_pos.sum()), *[fmt(n_neg[k].sum()) for k in NEG_TYPES],
                          fmt(n_neg.to_numpy().sum()), pct(n_neg.to_numpy().sum() / len(frame))]),
        "",
        "| Split | Positifs, autre sous-domaine | Positifs, même sous-domaine et autre topic | Positifs, même topic |",
        "|---|---|---|---|",
        *[row(s, [f"{fmt(pos_cat.loc[s, c])} ({pct(pos_cat.loc[s, c] / n_pos[s])})" for c in CATEGORIES]) for s in splits],
        "",
        ("- Répartition des négatifs par type : "
         + ", ".join(f"`{k}` {pct(n_neg[k].sum() / n_neg.to_numpy().sum())}" for k in NEG_TYPES)
         + ". Elle suit celle des vraies références, puisque la catégorie est héritée."),
        f"- Citations faites par le corpus : {fmt(summary['target_edges'])} ; éligibles : {fmt(summary['eligible_edges'])}.",
        (f"- Retirées de la classification et gardées comme contexte : {fmt(moved['cited_after_citing'])} dont le cité "
         f"est postérieur au citant, {fmt(moved['cited_without_year'])} dont le cité n'a pas d'année."),
        (f"- Références éligibles sans catégorie (cité sans topic) : {fmt(summary['eligible_without_topic'])} ; elles "
         "restent des positifs, ne sont jamais retirées, et ne comptent dans aucune métrique par type."),
        (f"- Références mises de côté : {fmt(summary['held_out'])}. Graphe observé : "
         f"{fmt(summary['graph_edges'].get('supervisee', 0))} arêtes supervisées, "
         f"{fmt(summary['graph_edges'].get('contexte', 0))} arêtes de contexte."),
        "",
        "## Niveau de relâchement de l'appariement",
        "",
        "| Type | " + " | ".join(LEVELS) + " | année libre ou au-delà |",
        "|---|" + "---|" * (len(LEVELS) + 1),
        *[row(kind, [*[f"{pct(relax_share.loc[kind, lv])} ({fmt(relax.loc[kind, lv])})" for lv in LEVELS],
                     pct(free_year[kind])]) for kind in NEG_TYPES],
        "",
        ("- `exact` : même classe, ± 2 ans. `classes_voisines` : ± 1 classe. `annees_4` : ± 4 ans. `annee_libre` : "
         "année libre, toujours ≤ citant. `classe_libre` : filet de sécurité. La catégorie thématique et la présence "
         "de résumé ne sont jamais relâchées."),
        "",
        "## Auteur commun et même revue",
        "",
        "| | facile | dur | tres_dur |",
        "|---|---|---|---|",
        row("Références remplacées partageant un auteur avec le citant", [pct(share(k, "reference_shares_author"))
                                                                          for k in NEG_TYPES]),
        row("Négatifs partageant un auteur avec le citant", [pct(share(k, "negative_shares_author")) for k in NEG_TYPES]),
        row("Références remplacées dans la revue du citant", [pct(share(k, "reference_same_source"), 2)
                                                              for k in NEG_TYPES]),
        row("Négatifs dans la revue du citant", [pct(share(k, "negative_same_source"), 2) for k in NEG_TYPES]),
        "",
        "Par split, positifs de la catégorie contre négatifs du type :",
        "",
        "| Split | Variable | facile : positifs / négatifs | dur : positifs / négatifs | tres_dur : positifs / négatifs |",
        "|---|---|---|---|---|",
        *[row(s, [VARIABLES_FR[v], *[f"{pct(by_split[v][(s, k)].get(1, 0), 2)} / {pct(by_split[v][(s, k)].get(0, 0), 2)}"
                                     for k in NEG_TYPES]]) for s in splits for v in ("shares_author", "same_source")],
        "",
        "## Diagnostic variable par variable (tous splits, à l'intérieur de chaque catégorie)",
        "",
        head, sep,
        stat_row("Effectif", "n", fmt),
        stat_row("Rang centile de citations, médiane", "percentile_median", lambda v: num(v, 3)),
        stat_row("Rang centile de citations, moyenne", "percentile_mean", lambda v: num(v, 3)),
        stat_row("Rang centile au-dessus de 0,99", "top_1_percent", pct),
        stat_row("Écart d'années citant − cité, médiane", "age_median", lambda v: num(v, 0)),
        stat_row("Écart d'années, moyenne", "age_mean", lambda v: num(v, 2)),
        stat_row("Même année que le citant", "same_year", pct),
        stat_row("Sans résumé", "no_abstract", pct),
        stat_row("Type « article »", "article", pct),
        stat_row("Même revue", "same_source", lambda v: pct(v, 2)),
        stat_row("Auteur commun", "shares_author", lambda v: pct(v, 2)),
        stat_row("Cité par une autre référence visible", "cited_by_a_reference", pct),
        stat_row("Cité rétracté", "cited_retracted", lambda v: pct(v, 2)),
        stat_row("Cité non anglais", "cited_non_english", pct),
        *[row(f"Type de document : {t}", [pct((part.doc_type == t).mean()) for _, part in columns]) for t in top_types],
        "",
        ("- Écart de distribution entre les négatifs d'un type et les positifs de sa catégorie (statistique de "
         "Kolmogorov-Smirnov, 0 = identiques) — rang centile : "
         + ", ".join(f"{k} {num(v[0], 3)}" for k, v in ks.items()) + " ; écart d'années : "
         + ", ".join(f"{k} {num(v[1], 3)}" for k, v in ks.items()) + "."),
        "",
        "## Contrôle de l'appariement",
        "",
        ("Modèles entraînés sur le train avec **seulement** le rang centile, l'écart d'années, la présence de résumé "
         f"et le type de document, évalués sur le test. Attendu : AUC à 0,5 ± {num(tolerance, 2)}."),
        "",
        "| AUC sur le test | Global | facile | dur | tres_dur |",
        "|---|---|---|---|---|",
        row("Régression logistique", [num(matching["auc"][k], 3) for k in KEYS]),
        row("Gradient boosting (contrôle non linéaire, ajouté)", [num(matching_nl["auc"][k], 3) for k in KEYS]),
        "",
        "## Contrôle conjoint",
        "",
        ("Modèles entraînés sur le train avec les variables précédentes plus même topic, même sous-domaine, même "
         f"revue et auteur commun. Seuils d'alerte : {num(cfg['joint_auc_alert_global'], 2)} en global, "
         f"{num(cfg['joint_auc_alert_type'], 2)} par type."),
        "",
        "| AUC sur le test | Global | facile | dur | tres_dur |",
        "|---|---|---|---|---|",
        row("Régression logistique", [num(joint["auc"][k], 3) for k in KEYS]),
        row("Gradient boosting (contrôle non linéaire, ajouté)", [num(joint_nl["auc"][k], 3) for k in KEYS]),
        "",
        "| Variable (standardisée) | Coefficient de la régression logistique |",
        "|---|---|",
        *[row(VARIABLES_FR.get(k, k.replace("type:", "type de document : ")), [num(v, 3)])
          for k, v in sorted(joint["coefficients"].items(), key=lambda kv: -abs(kv[1]))],
        "",
        "Un coefficient positif pousse vers « citation réelle ».",
        "",
        "## Règles triviales sur le test",
        "",
        ("Pour chaque règle « … ⇒ positif » : part des positifs de la catégorie acceptés, part des négatifs du type "
         "acceptés, exactitude équilibrée."),
        "",
        "| Règle | facile | dur | tres_dur |",
        "|---|---|---|---|",
        *[row(VARIABLES_FR[rule] + " ⇒ positif",
              [f"{pct(v[k]['recall'])} / {pct(v[k]['accepted_negatives'])} / {pct(v[k]['balanced_accuracy'])}"
               for k in NEG_TYPES]) for rule, v in rules.items()],
        "",
        "Baseline « même topic ⇒ positif » sur tout le test, avant et après l'ajout du type `tres_dur` :",
        "",
        "| Négatifs considérés | Précision | Rappel | Spécificité | Exactitude équilibrée |",
        "|---|---|---|---|---|",
        row("facile + dur (avant)", [pct(topic_before[k]) for k in ("precision", "recall", "specificity",
                                                                    "balanced_accuracy")]),
        row("facile + dur + tres_dur (après)", [pct(topic_after[k]) for k in ("precision", "recall", "specificity",
                                                                               "balanced_accuracy")]),
        "",
        "## Limites connues",
        "",
        ("- Un négatif `tres_dur` (même topic) peut être réellement pertinent : c'est un bruit d'étiquette, à mesurer "
         "par les contrôles cachés de l'annotation (fin de phase 4)."),
        ("- « Cité par une autre référence visible » sépare fortement positifs et négatifs. C'est un signal de "
         "structure légitime, pas une fuite : la colonne sert à l'analyse."),
        ("- Le rang centile est calculé parmi les articles des tables (travaux cités par le corpus et corpus), pas "
         "parmi tout OpenAlex."),
        ("- `cited_non_english`, `citing_non_english` et `cited_retracted` sont des colonnes de signalement pour les "
         "analyses séparées de la phase 10 ; elles ne servent jamais de label."),
        "",
    ]
    path = ROOT / cfg_all["paths"]["reports"] / "03_labels.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path, alerts


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path, alerts = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    print(f"{len(alerts)} alerte(s)")
    for alert in alerts:
        print(" -", alert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
