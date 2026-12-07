"""Evaluation of the graph-free models -> ``reports/06_baselines.md``.

No model of the tables is trained here: the report reads the scores saved by every model in the
common format, computes the metrics per thematic category on the test split, their paired-bootstrap
intervals on the citing articles, and the gap of every model to the reference model.

Main table: the models trained on the **main set** (edges whose cited paper has another visible
citer; a negative is kept or dropped together with the reference it replaces), evaluated on the main
set of the test split. Secondary table: the models of the first pass,
trained and evaluated on every edge, kept to document the sampling artifact that the main set
removes. The joint control of phase 3 is recomputed on the main set.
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
from sklearn.ensemble import HistGradientBoostingClassifier

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.data.labels import CATEGORIES, class_edges, load_papers
from citation_relevance.data.labels_report import MATCHING, RELATION, control
from citation_relevance.data.labels_report import edge_features as control_variables
from citation_relevance.data.stats import BLUE, GRID, INK_SOFT, ORANGE, num, pct, save, style
from citation_relevance.eval.metrics import (
    CATEGORY_KEYS,
    MAIN,
    EvalSet,
    article_draws,
    average_precision,
    bootstrap,
    compare,
    evaluate,
    interval,
    roc_auc,
)
from citation_relevance.eval.scores import available_models, load_eval_sets, load_scores
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_baselines")

ORDER = ["cosine_threshold", "logistic_regression_10", "logistic_regression_11", "gradient_boosting_10",
         "gradient_boosting_11", "mlp_features_10", "mlp_features_11", "mlp_embeddings_10", "mlp_embeddings_11",
         "mlp_cited_only", "mlp_citing_only"]
LABELS = {
    "cosine_threshold": "Seuil sur la similarité cosinus", "logistic_regression_10": "Régression logistique, 10 car.",
    "logistic_regression_11": "Régression logistique, 11 car.", "gradient_boosting_10": "Gradient boosting, 10 car.",
    "gradient_boosting_11": "Gradient boosting, 11 car.", "mlp_features_10": "MLP caractéristiques, 10 car.",
    "mlp_features_11": "MLP caractéristiques, 11 car.", "mlp_embeddings_10": "MLP embeddings + 10 car.",
    "mlp_embeddings_11": "MLP embeddings + 11 car.", "mlp_cited_only": "MLP cité seul (plancher)",
    "mlp_citing_only": "MLP citant seul",
}
SHORT = {"logistic_regression_11": "Régression logistique", "gradient_boosting_11": "Gradient boosting",
         "mlp_features_11": "MLP caractéristiques", "mlp_embeddings_11": "MLP embeddings"}
CONTROLS = {"matching": ("Variables d'appariement seules", MATCHING), "joint": ("Contrôle conjoint", MATCHING + RELATION)}
CONTROL_MODELS = {"logistic": "régression logistique", "boosting": "gradient boosting"}
SCOPES = {"main_set": "principal (règle par paires)", "first_rule": "première définition (même règle pour les deux labels)",
          "all_edges": "toutes les arêtes"}
PAIRS_10_11 = [("logistic_regression_11", "logistic_regression_10"), ("gradient_boosting_11", "gradient_boosting_10"),
               ("mlp_features_11", "mlp_features_10"), ("mlp_embeddings_11", "mlp_embeddings_10")]


def evaluate_model(directory: Path, model: str, sets: dict[str, EvalSet], draws: np.ndarray | None,
                   masks: dict[str, np.ndarray] | None = None, tag: str = "", workers: int = 1,
                   seeds: list[int] | None = None) -> dict[str, Any]:
    """Per-seed metrics on val and test, their mean and standard deviation, and the bootstrap samples on test.

    ``masks`` restricts the evaluation to a subset of the edges of each split (the models are not retrained);
    ``tag`` names that subset in the bootstrap cache. Without ``draws``, no bootstrap is run. ``workers`` is the
    number of processes of the bootstrap; ``seeds`` keeps only some seeds of the model (it must be reflected in
    ``tag``, which names the cache).
    """
    scores, meta = load_scores(directory, model, sets)
    seeds = sorted(scores) if seeds is None else [seed for seed in sorted(scores) if seed in seeds]
    thresholds = [meta["thresholds"][str(seed)] for seed in seeds]
    if masks is not None:
        scores = {seed: {split: scores[seed][split][masks[split]] for split in scores[seed]} for seed in seeds}
        sets = {split: sets[split].restrict(masks[split]) for split in sets}
    per_seed = {split: [evaluate(scores[seed][split], sets[split], t) for seed, t in zip(seeds, thresholds, strict=True)]
                for split in ("val", "test")}
    keys = per_seed["test"][0].keys()
    summary = {split: {key: {"mean": float(np.mean([m[key] for m in per_seed[split]])),
                             "std": float(np.std([m[key] for m in per_seed[split]])) if len(seeds) > 1 else None}
                       for key in keys} for split in per_seed}
    samples = None if draws is None else cached_bootstrap(
        directory, model + tag, [scores[seed]["test"] for seed in seeds], sets["test"], thresholds, draws,
        directory / f"{model}.parquet", workers)
    return {"seeds": seeds, "meta": meta, "summary": summary, "samples": samples}


def cached_bootstrap(directory: Path, model: str, scores: list[np.ndarray], data: EvalSet, thresholds: list[dict],
                     draws: np.ndarray, source: Path, workers: int = 1,
                     categories: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Bootstrap samples of a model, kept on disk: they only change with its scores, the edges kept, the draws or
    the categories measured (``categories``, every category when None)."""
    stamp = (f"{source.stat().st_size}-{source.stat().st_mtime_ns}-{draws.shape}-{int(draws.astype(np.int64).sum())}"
             f"-{int(draws[0, :50].sum())}-{len(data.rows)}-{int(data.rows.sum())}-{len(scores)}")
    if categories is not None:
        stamp += "-" + "+".join(categories)
    cache = directory / "bootstrap" / f"{model}.npz"
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        if str(saved["stamp"]) == stamp:
            return {key: saved[key] for key in saved.files if key != "stamp"}
    samples = bootstrap(scores, data, thresholds, draws, workers=workers, categories=categories)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, stamp=np.array(stamp), **samples)
    return samples


def single_feature_boosting(frame: Any, data: EvalSet, keep: np.ndarray | None) -> dict[str, dict[str, float]]:
    """A gradient boosting on ``cited_in_degree`` alone (it captures a non-monotone effect), trained on the train
    edges allowed by ``keep`` and scored on ``data``; AUC per category."""
    train = (frame.split == "train").to_numpy() & (np.ones(len(frame), dtype=bool) if keep is None else keep)
    x = frame.cited_in_degree.to_numpy(dtype=float).reshape(-1, 1)
    model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(x[train], 1 - frame.label.to_numpy()[train])
    score = model.predict_proba(x[data.rows])[:, 1]
    out = {}
    for c, name in enumerate(CATEGORY_KEYS):
        idx = data.subset(c)
        out[name] = {"auc_roc": float(roc_auc(data.y[idx], score[idx])[0]), "auc_pr": float(average_precision(data.y[idx], score[idx])[0])}
    return out


def joint_control(cfg_all: dict, scopes: dict[str, np.ndarray]) -> dict[str, dict]:
    """The shortcut controls of phase 3 (same variables, same models, train -> test) on several sets of labeled
    edges: ``out[scope][control][model]`` is the AUC on the test split, global and per type in its category."""
    cfg = cfg_all["labels"]
    papers = load_papers(ROOT / cfg["tables_dir"], class_edges(cfg))
    labeled = pq.read_table(ROOT / cfg["out_dir"] / "edges_labeled.parquet").to_pandas()
    frame = pd.concat([labeled, control_variables(papers, papers.index_of(labeled.citing_id), papers.index_of(labeled.cited_id))],
                      axis=1)
    out: dict[str, dict] = {}
    for scope, mask in scopes.items():
        part = frame[mask]
        shares = part.loc[part.split == "train", "doc_type"].value_counts(normalize=True)
        doc_types = shares[shares >= 0.005].index.tolist()
        out[scope] = {name: {"logistic": control(part, columns, doc_types)["auc"],
                             "boosting": control(part, columns, doc_types, nonlinear=True)["auc"]}
                      for name, (_, columns) in CONTROLS.items()}
    return out


def fig_main_metric(results: dict[str, dict], models: list[str], reference: str, chance: float, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(models) + 1.6))
    order = sorted(models, key=lambda m: results[m]["summary"]["test"][MAIN]["mean"])
    for i, model in enumerate(order):
        low, high = interval(results[model]["samples"][MAIN])
        color = ORANGE if model == reference else BLUE
        ax.plot([low, high], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([results[model]["summary"]["test"][MAIN]["mean"]], [i], s=55, color=color, zorder=3, edgecolor="white",
                   linewidth=1)
    ax.axvline(chance, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("hasard", (chance, len(order) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK_SOFT)
    ax.set_yticks(range(len(order)), [LABELS.get(m, m) for m in order])
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel("moyenne des trois AUC-PR sur le test (point : moyenne des graines ; trait : intervalle bootstrap à 95 %)")
    ax.set_title("Métrique principale des modèles sans graphe, ensemble principal")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=ORANGE, marker="o", linewidth=2), plt.Line2D([], [], color=BLUE, marker="o", linewidth=2)]
    ax.legend(handles, ["référence pour la suite", "autres modèles"], fontsize=8, loc="lower right")
    return save(fig, out / "06_main_metric.png")


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg = cfg_all["evaluation"]
    directory, first_pass = ROOT / cfg["scores_dir"], ROOT / cfg["all_edges_scores_dir"]
    reports = ROOT / cfg_all["paths"]["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    style()
    every = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"], ("train", "val", "test"))
    sets = {split: every[split] for split in ("val", "test")}
    frame = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                          columns=["cited_in_degree", "split", "label", "cited_citation_percentile", "year_gap",
                                   MAIN_SET]).to_pandas()
    main = frame[MAIN_SET].to_numpy(dtype=bool)
    masks = {split: main[data.rows] for split, data in every.items()}
    kept = {split: data.restrict(masks[split]) for split, data in every.items()}
    test, test_main = sets["test"], kept["test"]
    draws = article_draws(test.n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    reference, floor, level = cfg["reference_model"], cfg["floor_model"], cfg["confidence_level"]
    alerts: list[str] = []
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    listed = lambda folder: [m for m in ORDER if m in available_models(folder)]      # graph-free models only

    # ---- the models retrained on the main set, evaluated on the main set of the test split
    models = listed(directory)
    eval_masks = {split: masks[split] for split in sets}
    workers = cfg.get("bootstrap_workers", 1)
    results = {m: evaluate_model(directory, m, sets, draws, eval_masks, "__main_set", workers) for m in models}
    for m in models:
        if results[m]["meta"].get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{m} n'a pas été entraîné sur l'ensemble principal actuel : relancer les modèles avant le rapport")
    # ---- the models of the first pass (trained on every edge): every edge, and the main set
    old_models = listed(first_pass) if first_pass.exists() else []
    old = {m: evaluate_model(first_pass, m, sets, draws, workers=workers) for m in old_models}
    old_main = {m: evaluate_model(first_pass, m, sets, None, eval_masks) for m in old_models}

    def cell(model: str, key: str, digits: int = 3, source: dict | None = None) -> str:
        value = (source or results)[model]["summary"]["test"][key]
        return num(value["mean"], digits) + (f" ± {num(value['std'], digits)}" if value["std"] is not None else "")

    def ci(model: str, key: str, source: dict | None = None) -> str:
        low, high = interval((source or results)[model]["samples"][key], level)
        return f"[{num(low, 3)} ; {num(high, 3)}]"

    def gap(a: str, b: str, key: str, source: dict | None = None) -> str:
        source = source or results
        c = compare(source[a]["samples"][key], source[b]["samples"][key], level)
        mark = "" if c["excludes_zero"] else " (n.s.)"
        signed = lambda v: ("+" if v >= 0 else "−") + num(abs(v), 3)
        return f"{signed(c['difference'])} [{signed(c['low'])} ; {signed(c['high'])}]{mark}"

    def metric_table(metric: str, title: str) -> list[str]:
        return [f"### {title}", "", "| Modèle | facile | dur | tres_dur | Moyenne |", "|---|---|---|---|---|",
                *[row(LABELS.get(m, m), [cell(m, f"{metric}/{k}") for k in (*CATEGORY_KEYS, "mean")]) for m in models], ""]

    def counts_of(data: EvalSet) -> dict[str, tuple[int, int]]:
        """(negatives, positives) of every category."""
        return {name: (int(data.y[data.subset(c)].sum()), int((1 - data.y[data.subset(c)]).sum()))
                for c, name in enumerate(CATEGORY_KEYS)}

    share = lambda pair: pair[0] / max(1, pair[0] + pair[1])
    counts_all = {split: counts_of(data) for split, data in every.items()}
    counts_main = {split: counts_of(data) for split, data in kept.items()}
    prevalence = {name: share(counts_main["test"][name]) for name in CATEGORY_KEYS}        # chance level of the AUC-PR
    prevalence_all = {name: share(counts_all["test"][name]) for name in CATEGORY_KEYS}
    chance, chance_all = float(np.mean(list(prevalence.values()))), float(np.mean(list(prevalence_all.values())))

    # ---- the sampling artifact that the main set removes: cited works with no other visible citer
    in_degree = frame.cited_in_degree.to_numpy()
    scopes = {"main_set": main, "first_rule": in_degree > 0, "all_edges": np.ones(len(frame), dtype=bool)}
    dropped = json.loads((ROOT / cfg_all["features"]["out_dir"] / "main_set_summary.json").read_text(encoding="utf-8"))
    by_category = lambda split, key: [dropped[split][category][key] for category in CATEGORIES]

    # ---- matching inside each set: median citation rank and year gap of positives and negatives, on the test split
    medians: dict[str, dict] = {}
    for scope, mask in scopes.items():
        medians[scope] = {}
        for c, name in enumerate(CATEGORY_KEYS):
            rows = test.rows[test.subset(c)]
            rows = rows[mask[rows]]
            part = frame.iloc[rows]
            medians[scope][name] = {f"{column}_{label}": float(part.loc[part.label == value, column].median())
                                    for column in ("cited_citation_percentile", "year_gap")
                                    for label, value in (("positives", 1), ("negatives", 0))}
    zero = {}
    for c, name in enumerate(CATEGORY_KEYS):
        idx = test.subset(c)
        isolated, y = in_degree[test.rows][idx] == 0, test.y[idx]
        zero[name] = {"positives": float(isolated[y == 0].mean()), "negatives": float(isolated[y == 1].mean()),
                      "auc_roc": float(roc_auc(y, (~isolated).astype(float))[0])}

    # ---- residual signal of cited_in_degree alone (accepted limit)
    boosted = {"ensemble principal": single_feature_boosting(frame, test_main, main),
               "toutes les arêtes": single_feature_boosting(frame, test, None)}

    # ---- the citing article alone must stay close to chance
    tolerance = cfg_all["labels"]["matching_auc_tolerance"]
    if "mlp_citing_only" in results:
        for name in CATEGORY_KEYS:
            value = results["mlp_citing_only"]["summary"]["test"][f"auc_roc/{name}"]["mean"]
            if abs(value - 0.5) > tolerance:
                alerts.append(f"Le modèle « citant seul » atteint une AUC-ROC de {num(value, 3)} dans la catégorie "
                              f"`{name}` : il s'écarte du hasard de plus de {num(tolerance, 2)}.")

    # ---- the controls of phase 3, recomputed on the main set
    controls = joint_control(cfg_all, scopes)
    limits = cfg_all["labels"]
    for model, label in CONTROL_MODELS.items():
        for key, auc in controls["main_set"]["matching"][model].items():
            if abs(auc - 0.5) > tolerance:
                alerts.append(f"Ensemble principal, variables d'appariement seules ({label}) : AUC {num(auc, 3)} pour "
                              f"« {key} », hors de 0,5 ± {num(tolerance, 2)}.")
        for key, auc in controls["main_set"]["joint"][model].items():
            limit = limits["joint_auc_alert_global"] if key == "global" else limits["joint_auc_alert_type"]
            if auc > limit:
                alerts.append(f"Ensemble principal, contrôle conjoint ({label}) : AUC {num(auc, 3)} pour « {key} », "
                              f"au-dessus de {num(limit, 2)}.")

    fig = fig_main_metric(results, models, reference, chance, reports / "figures")
    n_configs = sum(results[m]["meta"].get("configurations_tried", 0) for m in models)
    search_seconds = sum(results[m]["meta"].get("search_seconds", 0) for m in models)
    grid_seconds = sum(sum(t["seconds"] for t in results[m]["meta"].get("selection", [])) for m in models)
    total = lambda pairs: sum(n + q for n, q in pairs.values())
    keys = (MAIN, *[f"auc_pr/{k}" for k in CATEGORY_KEYS])
    control_keys = ("global", *CATEGORY_KEYS)

    lines = [
        "# Phase 6 — cadre d'évaluation et modèles sans graphe",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_baselines` le {now()}, à partir des scores de "
         f"`{cfg['scores_dir']}/` (modèles entraînés sur l'ensemble principal) et de `{cfg['all_edges_scores_dir']}/` "
         "(première passe, entraînée sur toutes les arêtes). Aucun de ces modèles n'est réentraîné pour produire ce rapport."),
        "",
        "## Alertes",
        "",
        *([f"- **{a}**" for a in alerts] or ["- Aucune."]),
        "",
        "## Cadre d'évaluation",
        "",
        ("- **Classe à détecter : la référence non pertinente** (label 0). Un score est une probabilité de "
         "non-pertinence."),
        ("- **Par catégorie thématique** : les négatifs d'un type contre les seuls positifs de la même catégorie ; "
         "« Moyenne » est la moyenne des trois catégories."),
        "- **Métrique principale : moyenne des trois AUC-PR.** Elle guide l'arrêt anticipé et toute sélection.",
        ("- F1 : au seuil qui maximise le F1 sur la validation, un par catégorie. Précision parmi les k plus suspectes : "
         "par article, k = son nombre de négatifs dans la catégorie."),
        (f"- **Intervalles** : bootstrap apparié sur les articles citants, {cfg['bootstrap_draws']} tirages (graine "
         f"{cfg['bootstrap_seed']}), les mêmes pour tous les modèles ; intervalle à {pct(level, 0)} par percentiles. "
         "Pour un modèle à plusieurs graines, la métrique est moyennée sur les graines à chaque tirage."),
        ("- « ± » : écart-type entre les graines (absent pour un modèle déterministe). Le gradient boosting est lancé "
         "sur 5 graines mais ne dépend pas de la graine avec ces réglages, d'où un écart-type nul."),
        "",
        "## Ensemble principal",
        "",
        ("**Règle (`in_main_set`).** Une arête n'est supervisée et évaluée que si elle est dans l'ensemble principal :"),
        "",
        ("- un **positif** y est quand son cité a au moins un autre citant visible à la vue du split de l'article "
         "(`cited_in_degree` > 0) ;"),
        ("- un **négatif** y est quand son cité a au moins un autre citant visible **et** que le cité de la référence "
         "qu'il remplace (`held_out_references`) en avait au moins un, dans la même vue."),
        "",
        ("Un négatif et la référence qu'il remplace forment une paire appariée : quand le filtre écarte l'une, il "
         "écarte l'autre. La règle n'est donc pas la même pour les deux labels ; elle doit seulement ne créer aucun "
         "indice de label, ce que vérifient les contrôles plus bas. La colonne n'est jamais une caractéristique. Les "
         "arêtes écartées restent dans le graphe, sans label, et chaque modèle leur attribue quand même un score (les "
         "fichiers de scores couvrent toutes les arêtes de la validation et du test)."),
        "",
        ("**Pourquoi.** Un travail cité n'est dans les tables que parce qu'un article du corpus le cite. Pour une vraie "
         "référence, cet article peut être le seul ; un négatif injecté, lui, a forcément été apporté par un autre "
         "article. « Aucun autre citant » désignait donc presque toujours une vraie référence (voir la dernière "
         "section). Une première définition, identique pour les deux labels, écartait surtout des positifs peu cités "
         "et défaisait l'appariement de la phase 3 ; la règle par paires le rétablit. Le jeu de la phase 3 n'est pas "
         "modifié."),
        "",
        "| Split | Arêtes étiquetées | Dans l'ensemble principal | Part gardée | Usage |",
        "|---|---|---|---|---|",
        *[row(split, [str(len(every[split].rows)), str(len(kept[split].rows)),
                      pct(len(kept[split].rows) / len(every[split].rows)), usage])
          for split, usage in (("train", "entraînement"), ("val", "arrêt anticipé, sélection, seuils de F1"),
                               ("test", "évaluation"))],
        "",
        (f"Les métriques par catégorie laissent de côté les arêtes sans catégorie thématique "
         f"({len(test_main.rows) - total(counts_main['test'])} dans l'ensemble principal du test)."),
        "",
        "Ce que le filtre écarte sur le test, par catégorie :",
        "",
        "| Test | facile | dur | tres_dur |",
        "|---|---|---|---|",
        row("Positifs gardés", [f"{k} sur {n} ({pct(k / n)})" for k, n in zip(by_category("test", "positives_kept"),
                                                                              by_category("test", "positives"), strict=True)]),
        row("Négatifs gardés", [f"{k} sur {n} ({pct(k / n)})" for k, n in zip(by_category("test", "negatives_kept"),
                                                                              by_category("test", "negatives"), strict=True)]),
        row("Négatifs écartés : leur cité n'a aucun autre citant",
            [str(v) for v in by_category("test", "negatives_dropped_own_cited_without_other_citer")]),
        row("Négatifs écartés : le cité de la référence remplacée n'en avait aucun",
            [str(v) for v in by_category("test", "negatives_dropped_replaced_cited_without_other_citer")]),
        "",
        "Part de négatifs par catégorie (c'est aussi le niveau du hasard pour l'AUC-PR) :",
        "",
        "| Split | Ensemble | facile | dur | tres_dur |",
        "|---|---|---|---|---|",
        *[row(split, [label, *[pct(share(source[split][k])) for k in CATEGORY_KEYS]])
          for split in ("train", "val", "test")
          for label, source in (("principal", counts_main), ("toutes les arêtes", counts_all))],
        "",
        ("Effectifs du test dans l'ensemble principal (négatifs / positifs) : "
         + ", ".join(f"`{k}` {n} / {q}" for k, (n, q) in counts_main["test"].items())
         + f" ; {test.n_articles} articles citants. Niveau du hasard de la métrique principale : {num(chance, 3)} "
         f"({num(chance_all, 3)} sur toutes les arêtes)."),
        "",
        "## Résultats sur le test, ensemble principal",
        "",
        "Modèles entraînés, sélectionnés et évalués sur l'ensemble principal.",
        "",
        "### Métrique principale et AUC-PR par catégorie",
        "",
        "| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|",
        *[row(LABELS.get(m, m), [str(len(results[m]["seeds"])), f"**{cell(m, MAIN)}**", ci(m, MAIN),
                                 *[cell(m, f"auc_pr/{k}") for k in CATEGORY_KEYS]]) for m in models],
        row("Hasard", ["", num(chance, 3), "", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]]),
        "",
        f"![Métrique principale des modèles sans graphe](figures/{fig})",
        "",
        "### Intervalles bootstrap des AUC-PR par catégorie",
        "",
        "| Modèle | facile | dur | tres_dur |",
        "|---|---|---|---|",
        *[row(LABELS.get(m, m), [ci(m, f"auc_pr/{k}") for k in CATEGORY_KEYS]) for m in models],
        "",
        *metric_table("auc_roc", "AUC-ROC"),
        *metric_table("f1", "F1 au seuil choisi sur la validation"),
        *metric_table("precision_at_k", "Précision parmi les k références les plus suspectes de chaque article"),
        f"## Écart de chaque modèle à la référence ({LABELS.get(reference, reference)})",
        "",
        ("Écart = modèle − référence, sur les mêmes tirages ; entre crochets, l'intervalle à 95 %. « n.s. » : "
         "l'intervalle contient zéro."),
        "",
        "| Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|",
        *[row(LABELS.get(m, m), [gap(m, reference, key) for key in keys]) for m in models if m != reference],
        "",
        "## Onzième caractéristique : `cited_in_degree`",
        "",
        ("Nombre d'autres travaux qui citent le cité, sur les arêtes visibles au split de l'article. Gain qu'elle apporte "
         "sur l'ensemble principal (onze − dix, bootstrap apparié) :"),
        "",
        "| Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|",
        *[row(SHORT[a], [gap(a, b, key) for key in keys]) for a, b in PAIRS_10_11 if a in results and b in results],
        "",
        ("**Signal résiduel, accepté comme limite.** Seule, par un gradient boosting à une variable (il capte un effet "
         "non linéaire), entraîné et évalué sur l'ensemble indiqué :"),
        "",
        "| `cited_in_degree` seule | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|",
        *[row(label, [*[num(values[k]["auc_roc"], 3) for k in CATEGORY_KEYS], *[num(values[k]["auc_pr"], 3) for k in CATEGORY_KEYS]])
          for label, values in boosted.items()],
        row("hasard, ensemble principal", ["0,500", "0,500", "0,500", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]]),
        "",
        ("Sur l'ensemble principal, la règle « aucun autre citant » ne peut plus servir, mais le nombre de citants "
         "peut garder un signal (tableau ci-dessus). Les candidats négatifs restent tirés parmi les travaux déjà cités "
         "par le corpus, ce qui peut suffire à l'expliquer ; ce rapport ne permet pas de dire quelle part est un vrai "
         "signal. Ce reste est accepté et documenté comme limite du pilote. Au passage à l'échelle, les candidats négatifs seront "
         "tirés au-delà des seuls travaux déjà cités par le corpus. Les modèles à graphe voient ce signal dans le degré "
         "entrant du cité : ils sont comparés aux références à onze caractéristiques, qui le voient aussi."),
        "",
        "## Modèles « un seul côté »",
        "",
        ("Sur le modèle des contrôles de la phase 3 : que peut-on prédire sans regarder la paire ? Le cité seul sert "
         "de plancher pour tous les tableaux à venir ; le citant seul doit rester proche du hasard."),
        "",
        "| Modèle | Métrique principale | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|---|",
        *[row(LABELS[m], [f"{cell(m, MAIN)} {ci(m, MAIN)}", *[cell(m, f"auc_roc/{k}") for k in CATEGORY_KEYS],
                          *[cell(m, f"auc_pr/{k}") for k in CATEGORY_KEYS]])
          for m in (floor, "mlp_citing_only") if m in results],
        row("Hasard", [num(chance, 3), "0,500", "0,500", "0,500", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]]),
        "",
        "## Appariement dans l'ensemble principal",
        "",
        ("Rang centile de citations et écart d'années du cité : médianes des positifs et des négatifs sur le test, par "
         "catégorie. La phase 3 apparie chaque négatif à la référence qu'il remplace sur ces deux variables."),
        "",
        ("| Ensemble | Rang centile médian, facile (pos. / nég.) | dur | tres_dur "
         "| Écart d'années médian, facile (pos. / nég.) | dur | tres_dur |"),
        "|---|---|---|---|---|---|---|",
        *[row(label, [*[f"{num(medians[scope][k]['cited_citation_percentile_positives'], 3)} / "
                        f"{num(medians[scope][k]['cited_citation_percentile_negatives'], 3)}" for k in CATEGORY_KEYS],
                      *[f"{num(medians[scope][k]['year_gap_positives'], 0)} / {num(medians[scope][k]['year_gap_negatives'], 0)}"
                        for k in CATEGORY_KEYS]]) for scope, label in SCOPES.items()],
        "",
        "## Contrôles de la phase 3 recalculés sur l'ensemble principal",
        "",
        ("Mêmes variables et mêmes modèles que dans `reports/03_labels.md`, entraînés sur le train et évalués sur le "
         "test : rang centile, écart d'années, résumé présent et type de document (variables d'appariement), puis, pour "
         "le contrôle conjoint, même topic, même sous-domaine, même revue et auteur commun en plus. AUC globale, puis "
         "par type à l'intérieur de sa catégorie. Seuils d'alerte : 0,5 ± "
         f"{num(tolerance, 2)} pour l'appariement ; {num(limits['joint_auc_alert_global'], 2)} en global et "
         f"{num(limits['joint_auc_alert_type'], 2)} par type pour le contrôle conjoint."),
        "",
        "| AUC sur le test | Ensemble | Global | facile | dur | tres_dur |",
        "|---|---|---|---|---|---|",
        *[row(f"{title}, {CONTROL_MODELS[model]}", [label, *[num(controls[scope][name][model][k], 3) for k in control_keys]])
          for name, (title, _) in CONTROLS.items() for model in CONTROL_MODELS
          for scope, label in SCOPES.items()],
        "",
        ("Les lignes « toutes les arêtes » refont les contrôles de la phase 3 avec le même code. Les lignes « première "
         "définition » montrent ce que donnait le filtre appliqué de la même façon aux deux labels ; elles sont gardées "
         "pour documenter le choix de la règle par paires. Les alertes ne portent que sur l'ensemble principal."),
        "",
        "## Tableau secondaire : toutes les arêtes (première passe)",
        "",
        ("Modèles de la première passe, entraînés et évalués sur **toutes** les arêtes. Ils sont conservés pour "
         "documenter l'artefact d'échantillonnage ; ils ne servent plus de référence."),
        "",
        "| Sur le test, toutes les arêtes | facile | dur | tres_dur |",
        "|---|---|---|---|",
        row("Positifs dont le cité n'a aucun autre citant visible", [pct(zero[k]["positives"]) for k in CATEGORY_KEYS]),
        row("Négatifs dont le cité n'a aucun autre citant visible", [pct(zero[k]["negatives"]) for k in CATEGORY_KEYS]),
        row("AUC-ROC de la règle « au moins un autre citant ⇒ non pertinente »", [num(zero[k]["auc_roc"], 3)
                                                                                 for k in CATEGORY_KEYS]),
        row("AUC-PR du hasard", [num(prevalence_all[k], 3) for k in CATEGORY_KEYS]),
        "",
        ("| Modèle | Métrique principale, toutes les arêtes | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur "
         "| Mêmes modèles, évalués sur l'ensemble principal | Modèles réentraînés, ensemble principal |"),
        "|---|---|---|---|---|---|---|---|",
        *[row(LABELS.get(m, m), [f"**{cell(m, MAIN, source=old)}**", ci(m, MAIN, old),
                                 *[cell(m, f"auc_pr/{k}", source=old) for k in CATEGORY_KEYS],
                                 cell(m, MAIN, source=old_main), cell(m, MAIN) if m in results else "–"]) for m in old_models],
        row("Hasard", [num(chance_all, 3), "", *[num(prevalence_all[k], 3) for k in CATEGORY_KEYS], num(chance, 3),
                       num(chance, 3)]),
        "",
        "Gain de la onzième caractéristique sur la métrique principale (onze − dix, bootstrap apparié) :",
        "",
        "| Modèle | Première passe, toutes les arêtes | Modèles réentraînés, ensemble principal |",
        "|---|---|---|",
        *[row(SHORT[a], [gap(a, b, MAIN, old), gap(a, b, MAIN) if a in results and b in results else "–"])
          for a, b in PAIRS_10_11 if a in old and b in old],
        "",
        "## Réglages retenus et budget consommé",
        "",
        ("La recherche a été refaite sur l'ensemble principal avec le même budget que la première passe. "
         f"Budget annoncé : 64 configurations et au plus une heure. **Consommé : {n_configs} configurations**, "
         f"{num(search_seconds / 60, 1)} min de recherche pour les MLP et {num(grid_seconds / 60, 1)} min pour les grilles "
         "des références. Toute sélection est faite sur la validation ; le test n'est pas chargé pendant la recherche."),
        "",
        "| Modèle | Hyperparamètres retenus | Configurations essayées | Métrique principale en validation | Durée de l'entraînement final |",
        "|---|---|---|---|---|",
        *[row(LABELS.get(m, m), [
            ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in results[m]["meta"]["hyperparameters"].items())
            + (f" (repris de `{results[m]['meta']['hyperparameters_from']}`)"
               if results[m]["meta"].get("hyperparameters_from") not in (None, m) else "") or "–",
            str(results[m]["meta"].get("configurations_tried", 0)),
            num(results[m]["summary"]["val"][MAIN]["mean"], 3),
            f"{num(results[m]['meta'].get('seconds', 0), 0)} s"]) for m in models],
        "",
        "Seuils de F1 choisis sur la validation (première graine) :",
        "",
        "| Modèle | facile | dur | tres_dur |",
        "|---|---|---|---|",
        *[row(LABELS.get(m, m), [num(results[m]["meta"]["thresholds"][str(results[m]["seeds"][0])][k], 3)
                                 for k in CATEGORY_KEYS]) for m in models],
        "",
    ]
    path = reports / "06_baselines.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_json_atomic(directory / "evaluation_summary.json", {
        "generated": now(), "reference": reference, "floor": floor, "evaluated_on": "main_set",
        "chance_auc_pr": prevalence, "chance_auc_pr_all_edges": prevalence_all,
        "edges": {split: {"all": len(every[split].rows), "main_set": len(kept[split].rows)} for split in every},
        "negative_share": {split: {"main_set": {k: share(counts_main[split][k]) for k in CATEGORY_KEYS},
                                   "all_edges": {k: share(counts_all[split][k]) for k in CATEGORY_KEYS}} for split in every},
        "models": {m: {"seeds": results[m]["seeds"], "test": results[m]["summary"]["test"], "val": results[m]["summary"]["val"],
                       "interval_main": interval(results[m]["samples"][MAIN], level)} for m in models},
        "first_pass_all_edges": {m: {"test": old[m]["summary"]["test"], "interval_main": interval(old[m]["samples"][MAIN], level),
                                     "test_main_set": old_main[m]["summary"]["test"]} for m in old_models},
        "no_other_citer": zero, "cited_in_degree_boosting": boosted, "phase3_controls": controls,
        "matching_medians_test": medians, "main_set_rule": MAIN_SET_RULE, "main_set_counts": dropped})
    return path, alerts


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path, alerts = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)} ; {len(alerts)} alerte(s)")
    for alert in alerts:
        print(" -", alert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

