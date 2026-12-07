"""Phase 10 -> ``reports/10_subgroups.md``: the saved scores on subgroups of the test split.

Nothing is trained and nothing is selected here: these analyses are exploratory. Three of them, each
apart: non-English articles (two cuts, by the citing article and by the cited paper), citations to
retracted works, and edges with or without an author shared by the citing and the cited paper.
``analyse`` computes everything and returns a summary; the summary is saved in
``<scores dir>/subgroups/summary.json`` and ``render`` writes the report from that summary alone.
The rules (threshold per thematic category, main set, paired bootstrap) are in ``eval/subgroups.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from citation_relevance.data.extract import fmt, now, write_json_atomic
from citation_relevance.data.stats import num, pct
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, EvalSet, article_draws
from citation_relevance.eval.report_baselines import cached_bootstrap
from citation_relevance.eval.scores import load_eval_sets, load_scores
from citation_relevance.eval.subgroups import (
    ALL,
    SHARED_AUTHOR,
    analyse_group,
    counts,
    describe,
    flagged_share,
    load_flags,
    mean_score,
    score_gap,
)
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_subgroups")

# analysis -> title and cuts (column, label of the subgroup, label of its complement, measure the complement)
ANALYSES: dict[str, dict[str, Any]] = {
    "non_english": {"title": "Articles non anglais", "cuts": [
        ("citing_non_english", "Citant non anglais", "Citant anglais ou de langue inconnue", True),
        ("cited_non_english", "Cité non anglais", "Cité anglais ou de langue inconnue", True)]},
    "retracted": {"title": "Citations vers des travaux rétractés", "cuts": [
        ("cited_retracted", "Cité rétracté", "Cité non rétracté", False)]},
    "shared_author": {"title": "Auteur commun entre le citant et le cité", "cuts": [
        (SHARED_AUTHOR, "Avec auteur commun", "Sans auteur commun", True)]},
}
ROLES = {"main": "GAT retenu, modèle principal", "best_han": "meilleur HAN", "standard_han": "HAN standard, cinq relations",
         "plain": "meilleur modèle sans graphe", "reference": "référence", "floor": "plancher : le cité seul"}
WHOLE = "Ensemble principal entier"
SHOWN = ("0.25", "0.5", "0.75")          # quantiles the report prints: median and quartiles


# ====================================================================== computation
def analyse(directory: Path, sets: dict[str, EvalSet], flags: pd.DataFrame, models: dict[str, str], seeds: list[int],
            draws: np.ndarray, min_count: int, quantiles: list[float], level: float, workers: int = 1) -> dict[str, Any]:
    """Every number of the report. ``flags`` has one row per edge of ``sets["test"]``, in its order; ``models``
    maps a role (keys of ``ROLES``) to a model saved in ``directory``. Only the test scores are used."""
    test, main = sets["test"], flags[MAIN_SET].to_numpy(dtype=bool)
    if len(flags) != len(test.rows):
        raise ValueError("les colonnes de signalement ne sont pas alignées sur les arêtes du test")
    scores: dict[str, list[np.ndarray]] = {}
    thresholds: dict[str, list[dict[str, float]]] = {}
    for model in models.values():
        by_seed, meta = load_scores(directory, model, sets)
        if sorted(by_seed) != sorted(seeds):
            raise SystemExit(f"{model} : graines {sorted(by_seed)} au lieu de {sorted(seeds)}")
        if meta.get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        scores[model] = [by_seed[seed]["test"] for seed in seeds]
        thresholds[model] = [meta["thresholds"][str(seed)] for seed in seeds]
    pairs = [(models["main"], models["plain"]), (models["main"], models["best_han"])]

    def group(mask: np.ndarray, tag: str, label: str, measure: bool = True) -> dict[str, Any]:
        data = test.restrict(mask)
        if not measure:
            return {"label": label, "counts": counts(data), "measured": False}

        def sampler(model: str, by_seed: list[np.ndarray], part: EvalSet, kept: tuple[str, ...]) -> dict[str, np.ndarray]:
            return cached_bootstrap(directory, model + tag, by_seed, part, thresholds[model], draws,
                                    directory / f"{model}.parquet", workers, None if kept == CATEGORY_KEYS else kept)

        logger.info("%s : %d arêtes", label, int(mask.sum()))
        block = analyse_group(data, {model: [s[mask] for s in by_seed] for model, by_seed in scores.items()}, pairs,
                              sampler, min_count, quantiles, level)
        return {"label": label, "measured": True, **block}

    out: dict[str, Any] = {"generated": now(), "split": "test", "seeds": list(seeds), "draws": len(draws), "level": level,
                           "min_count": min_count, "quantiles": list(quantiles), "models": models,
                           "pairs": [list(pair) for pair in pairs],
                           "main_set": group(main, "__main_set", WHOLE), "analyses": {}}
    for key, analysis in ANALYSES.items():
        cuts = []
        for column, inside, outside, measure in analysis["cuts"]:
            flag = flags[column].to_numpy(dtype=bool)
            cuts.append({"column": column, "inside": group(main & flag, f"__sub_{column}_in", inside),
                         "outside": group(main & ~flag, f"__sub_{column}_out", outside, measure)})
        out["analyses"][key] = {"cuts": cuts}

    citing, cited = (flags[name].to_numpy(dtype=bool) for name in ("citing_non_english", "cited_non_english"))
    out["analyses"]["non_english"]["cross"] = [
        {"citing_non_english": a, "cited_non_english": b, "counts": counts(test.restrict(main & (citing == a) & (cited == b)))}
        for a in (True, False) for b in (True, False)]

    # real references to a retracted work against the other real references, for the main model
    model = models["main"]
    whole = test.restrict(main)
    retracted, real = flags["cited_retracted"].to_numpy(dtype=bool)[main], whole.y == 0
    by_seed = [s[main] for s in scores[model]]
    score = mean_score(by_seed)
    side = lambda mask: describe(score[mask], quantiles)
    out["analyses"]["retracted"]["reference_scores"] = {
        "model": model,
        "global": {"group": side(real & retracted), "other": side(real & ~retracted),
                   **score_gap(score, whole, retracted, draws, level),
                   "flagged_group": flagged_share(by_seed, thresholds[model], whole, real & retracted),
                   "flagged_other": flagged_share(by_seed, thresholds[model], whole, real & ~retracted)},
        "by_category": {name: {"group": side(real & retracted & (whole.category == c)),
                               "other": side(real & ~retracted & (whole.category == c))}
                        for c, name in enumerate(CATEGORY_KEYS)}}
    return out


# ====================================================================== rendering
def signed(value: float, digits: int = 3) -> str:
    return ("+" if value >= 0 else "−") + num(abs(value), digits)


def row(label: str, values: list[str]) -> str:
    return f"| {label} | " + " | ".join(values) + " |"


def size_cell(part: dict[str, Any], measured: bool = True) -> str:
    if part["prevalence"] is None:
        return "0 / 0"
    return f"{fmt(part['references'])} / {fmt(part['negatives'])} ({pct(part['prevalence'])})" + ("" if measured else " †")


def size_table(blocks: list[dict[str, Any]], min_count: int) -> list[str]:
    """Real references / negatives (prevalence) per category; a dagger marks a category under the threshold."""
    lines = [row("Sous-groupe", ["Articles citants", *[f"{name} : vraies références / négatifs (prévalence)" for name in CATEGORY_KEYS],
                                 "Trois catégories"]), "|---|---|---|---|---|---|"]
    for block in blocks:
        size = block["counts"]
        enough = lambda part: min(part["references"], part["negatives"]) >= min_count
        lines.append(row(block["label"], [fmt(size["articles"]),
                                          *[size_cell(size["categories"][name], enough(size["categories"][name])) for name in CATEGORY_KEYS],
                                          size_cell(size["total"])]))
    return lines


def metric_cell(block: dict[str, Any], model: str, key: str) -> str:
    value = block["models"][model].get(key)
    return "—" if value is None else f"{num(value['mean'], 3)} [{num(value['low'], 3)} ; {num(value['high'], 3)}]"


def metric_table(blocks: list[dict[str, Any]], models: dict[str, str]) -> list[str]:
    """One block of rows per measured subgroup: every model, then the chance level (the prevalence)."""
    lines = [row("Sous-groupe", ["Modèle", "Métrique principale", *[f"AUC-PR {name}" for name in CATEGORY_KEYS],
                                 "AUC-ROC " + " / ".join(CATEGORY_KEYS)]), "|---|---|---|---|---|---|---|"]
    for block in blocks:
        if not block.get("measured") or not block["eligible"]:
            continue
        for model in models.values():
            rocs = [block["models"][model].get(f"auc_roc/{name}") for name in CATEGORY_KEYS]
            lines.append(row(block["label"], [f"`{model}`", metric_cell(block, model, MAIN),
                                              *[metric_cell(block, model, f"auc_pr/{name}") for name in CATEGORY_KEYS],
                                              " / ".join("—" if v is None else num(v["mean"], 3) for v in rocs)]))
        chance = {key: num(value, 3) for key, value in block["chance"].items()}
        lines.append(row(block["label"], ["Hasard", chance.get(MAIN, "—"),
                                          *[chance.get(f"auc_pr/{name}", "—") for name in CATEGORY_KEYS],
                                          " / ".join(num(0.5, 3) if name in block["eligible"] else "—" for name in CATEGORY_KEYS)]))
    return lines


def gap_cell(comparison: dict[str, Any] | None) -> str:
    if comparison is None:
        return "—"
    text = f"{signed(comparison['difference'])} [{signed(comparison['low'])} ; {signed(comparison['high'])}]"
    return text + ("" if comparison["excludes_zero"] else " (n.s.)")


def gap_table(blocks: list[dict[str, Any]], pairs: list[list[str]]) -> list[str]:
    lines = [row("Sous-groupe", ["Écart", "Métrique principale", *[f"AUC-PR {name}" for name in CATEGORY_KEYS]]),
             "|---|---|---|---|---|---|"]
    for block in blocks:
        if not block.get("measured") or not block["eligible"]:
            continue
        for a, b in pairs:
            gaps = block["gaps"][f"{a}_minus_{b}"]
            lines.append(row(block["label"], [f"`{a}` − `{b}`", gap_cell(gaps.get(MAIN)),
                                              *[gap_cell(gaps.get(f"auc_pr/{name}")) for name in CATEGORY_KEYS]]))
    return lines


def spread(part: dict[str, Any]) -> list[str]:
    """Count, mean, median and quartiles of a set of scores."""
    if not part["n"]:
        return ["0", "—", "—"]
    low, median, high = (part["quantiles"][q] for q in SHOWN)
    return [fmt(part["n"]), num(part["mean"], 3), f"{num(median, 3)} [{num(low, 3)} ; {num(high, 3)}]"]


def distribution_table(blocks: list[dict[str, Any]], models: dict[str, str]) -> list[str]:
    """Scores (averaged over the seeds) where the threshold forbids a metric."""
    lines = [row("Sous-groupe", ["Catégorie", "Modèle", "Vraies références", "Score moyen", "Médiane [Q1 ; Q3]", "Négatifs",
                                 "Score moyen", "Médiane [Q1 ; Q3]"]), "|---|---|---|---|---|---|---|---|---|"]
    for block in blocks:
        for name in (*CATEGORY_KEYS, ALL):
            for model in models.values() if name in block.get("distributions", {}) else ():
                part = block["distributions"][name][model]
                lines.append(row(block["label"], ["toutes" if name == ALL else name, f"`{model}`", *spread(part["references"]),
                                                  *spread(part["negatives"])]))
    return lines


def tally(blocks: list[dict[str, Any]], pair: list[str]) -> str:
    """In words: in how many measured cells (subgroup x category) a gap is above zero, unclear or below zero."""
    cells = [(f"{block['label'].lower()}, {name}", block["gaps"]["_minus_".join(pair)][f"auc_pr/{name}"])
             for block in blocks if block.get("measured") for name in block["eligible"]]
    above = [label for label, c in cells if c["low"] > 0]
    below = [label for label, c in cells if c["high"] < 0]
    unclear = [label for label, c in cells if not c["excludes_zero"]]
    if not cells:
        return f"l'écart `{pair[0]}` − `{pair[1]}` n'est mesuré dans aucune case"
    gaps = [c["difference"] for _, c in cells]
    text = (f"l'écart `{pair[0]}` − `{pair[1]}` est positif avec un intervalle hors de zéro dans {len(above)} des {len(cells)} "
            f"cases mesurées (sous-groupe × catégorie ; AUC-PR, de {signed(min(gaps))} à {signed(max(gaps))})")
    if unclear:
        text += f" ; non significatif dans : {' ; '.join(unclear)}"
    if below:
        text += f" ; négatif dans : {' ; '.join(below)}"
    return text


def unmeasured(blocks: list[dict[str, Any]]) -> str:
    missing = [f"{block['label'].lower()}, {name}" for block in blocks if block.get("measured")
               for name in CATEGORY_KEYS if name not in block["eligible"]]
    return "" if not missing else f" Cases sous le seuil, sans métrique : {' ; '.join(missing)}."


def prevalences(blocks: list[dict[str, Any]]) -> str:
    return " ; ".join(f"{block['label'].lower()} {pct(block['counts']['total']['prevalence'])}" for block in blocks)


def render(summary: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The lines of the report and its conclusions, from the summary alone."""
    models, pairs, minimum = summary["models"], summary["pairs"], summary["min_count"]
    whole, analyses = summary["main_set"], summary["analyses"]
    blocks = {key: [side for cut in analyses[key]["cuts"] for side in (cut["inside"], cut["outside"])] for key in analyses}
    level = pct(summary["level"], 0)

    # ---- conclusions, one sentence per analysis
    language, authors = blocks["non_english"], blocks["shared_author"]
    retracted, others = blocks["retracted"]
    ref = analyses["retracted"]["reference_scores"]
    glob = ref["global"]
    total = retracted["counts"]["total"]
    if retracted["eligible"]:
        raise ValueError("le sous-groupe des travaux rétractés atteint le seuil : sa section du rapport est à revoir")
    verdict = ("aucun écart établi entre les deux groupes" if not glob["standardized"]["excludes_zero"] else
               f"`{ref['model']}` juge les références vers un travail rétracté "
               + ("plus" if glob["standardized"]["difference"] > 0 else "moins") + " suspectes que les autres")
    stray = glob["n_other"] + glob["n_group"] - sum(ref["by_category"][name][side]["n"] for name in CATEGORY_KEYS
                                                    for side in ("group", "other"))
    conclusions = [
        (f"**Articles non anglais** (prévalence : {prevalences(language)}) : {tally(language, pairs[0])} ; "
         f"{tally(language, pairs[1])}.{unmeasured(language)}"),
        (f"**Travaux rétractés** : {fmt(total['references'])} vraies références et {fmt(total['negatives'])} négatifs, sous le seuil "
         f"de {minimum} : aucune métrique. Score moyen de `{ref['model']}` sur les vraies références vers un travail rétracté : "
         f"{num(glob['mean_group'], 3)} contre {num(glob['mean_other'], 3)} pour les autres vraies références ; écart "
         f"{gap_cell(glob['raw'])}, et {gap_cell(glob['standardized'])} à mélange de catégories égal : {verdict}."),
        (f"**Auteur commun** (prévalence : {prevalences(authors)} ; les AUC-PR des deux groupes ne se comparent pas "
         f"directement) : {tally(authors, pairs[0])} ; {tally(authors, pairs[1])}.{unmeasured(authors)}"),
    ]

    cross = {(cell["citing_non_english"], cell["cited_non_english"]): cell["counts"]["total"] for cell in analyses["non_english"]["cross"]}
    share = lambda kind: cross[(True, True)][kind] / max(cross[(True, True)][kind] + cross[(False, True)][kind], 1)
    cross_label = lambda a, b: f"Citant {'non anglais' if a else 'anglais'}, cité {'non anglais' if b else 'anglais'}"

    lines = [
        "# Phase 10 — analyses par sous-groupe",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_subgroups` le {summary['generated']}, à partir des scores de "
         "`data/processed/pilot_scores/` et du résumé `subgroups/summary.json`. Aucun modèle n'est réentraîné."),
        "",
        ("**Ces analyses sont exploratoires : aucune décision de modèle n'en dépend.** Elles décrivent le comportement des "
         "modèles déjà retenus sur trois sous-populations du test."),
        "",
        (f"Test de l'ensemble principal seulement ; graines {summary['seeds']} pour tous les modèles ; métriques calculées à "
         f"l'intérieur de la catégorie thématique ; intervalles à {level} et écarts par bootstrap apparié sur les articles citants "
         f"({summary['draws']} tirages, les mêmes que dans les phases précédentes, restreints au sous-groupe ; « n.s. » : "
         "l'intervalle contient zéro)."),
        "",
        "Modèles : " + " ; ".join(f"`{model}` ({ROLES[role]})" for role, model in models.items()) + ".",
        "",
        "## Conclusions",
        "",
        *[f"- {conclusion}" for conclusion in conclusions],
        "",
        "## Mises en garde",
        "",
        ("- **L'AUC-PR dépend de la prévalence.** Deux sous-groupes ne se comparent sur une AUC-PR ou sur la métrique principale "
         "qu'avec leur prévalence, donnée dans chaque tableau d'effectifs et sur chaque ligne « Hasard ». L'AUC-ROC n'en dépend "
         "pas."),
        (f"- **Seuil de {minimum} par catégorie** (décision du 2026-12-01) : une catégorie d'un sous-groupe n'est mesurée que si "
         f"elle contient au moins {minimum} vraies références et {minimum} négatifs ; sinon le rapport donne les effectifs et la "
         "distribution des scores, sans métrique ni intervalle (cases « † » et « — »). La métrique principale, moyenne des trois "
         "AUC-PR, n'est donnée que si les trois catégories sont mesurées."),
        ("- **Un négatif appartient au sous-groupe de son propre cité**, pas à celui de la référence qu'il remplace : les "
         "colonnes sont appliquées telles quelles. La prévalence d'un sous-groupe défini par le cité n'est donc pas celle de la "
         "construction du jeu."),
        ("- **Comparaisons multiples** : les intervalles ne sont pas corrigés pour le nombre de sous-groupes et de catégories "
         "regardés ; un écart isolé à la limite de zéro ne se lit pas comme un résultat."),
        ("- « Anglais » inclut les travaux de langue inconnue ; `citing_non_english`, `cited_non_english` et `cited_retracted` "
         "sont des colonnes de signalement, jamais des labels ni des entrées d'un modèle ; l'auteur commun (`shares_author`) "
         "est en revanche une des onze caractéristiques vues par tous les modèles."),
        "",
        "## Repère : ensemble principal entier",
        "",
        *size_table([whole], minimum),
        "",
        (f"{fmt(whole['counts']['uncategorized'])} arêtes de l'ensemble principal du test n'ont pas de catégorie thématique connue : "
         "elles ne sont comptées dans aucune colonne et ne sont mesurées nulle part."),
        "",
        *metric_table([whole], models),
        "",
        *gap_table([whole], pairs),
        "",
        f"## 1. {ANALYSES['non_english']['title']}",
        "",
        ("Deux coupes séparées : selon la langue de l'article citant, puis selon celle du travail cité. Effectifs : vraies "
         f"références / négatifs (prévalence) ; « † » : catégorie sous le seuil de {minimum}."),
        "",
        *size_table(language, minimum),
        "",
        "Croisement des deux colonnes, en effectifs seulement :",
        "",
        row("Arêtes", ["Articles citants", *CATEGORY_KEYS, "Trois catégories"]),
        "|---|---|---|---|---|---|",
        *[row(cross_label(cell["citing_non_english"], cell["cited_non_english"]),
              [fmt(cell["counts"]["articles"]), *[size_cell(cell["counts"]["categories"][name]) for name in CATEGORY_KEYS],
               size_cell(cell["counts"]["total"])]) for cell in analyses["non_english"]["cross"]],
        "",
        (f"Quand le cité est non anglais, {pct(share('references'))} des vraies références ont aussi un citant non anglais, contre "
         f"{pct(share('negatives'))} des négatifs : dans ce sous-groupe, la langue du citant est à elle seule un indice du label, "
         "que les modèles ne voient pas directement mais que le texte des embeddings peut porter."),
        "",
        "Métriques (moyenne des graines, intervalle du bootstrap entre crochets) :",
        "",
        *metric_table(language, models),
        "",
        "Écarts dans chaque sous-groupe :",
        "",
        *gap_table(language, pairs),
        "",
        "Catégories sous le seuil : distribution des scores (score moyen des graines par arête), sans métrique.",
        "",
        *distribution_table(language, models),
        "",
        f"**Conclusion.** {conclusions[0]}",
        "",
        f"## 2. {ANALYSES['retracted']['title']}",
        "",
        *size_table([retracted, others], minimum),
        "",
        (f"Aucune catégorie du sous-groupe n'atteint le seuil de {minimum} vraies références et {minimum} négatifs : ni métrique "
         "ni intervalle. "
         "Distribution des scores, toutes catégories réunies (score moyen des graines par arête ; un score élevé désigne une "
         "référence jugée non pertinente) :"),
        "",
        *distribution_table([{**retracted, "distributions": {ALL: retracted["distributions"][ALL]}}], models),
        "",
        (f"Vraies références seulement, `{ref['model']}` : celles dont le cité est rétracté contre les autres vraies références "
         f"du test. Les {fmt(glob['n_group'])} vraies références vers un travail rétracté dépassent {minimum} : l'écart de score "
         "moyen porte un intervalle en global seulement, brut puis après avoir donné aux autres références le mélange de "
         "catégories thématiques des références vers un travail rétracté."
         + (f" Le global brut compte aussi {fmt(stray)} vraies références de catégorie inconnue, absentes des lignes par catégorie."
            if stray else "")),
        "",
        row("Portée", ["Vers un rétracté", "Score moyen", "Médiane [Q1 ; Q3]", "Autres vraies références", "Score moyen",
                       "Médiane [Q1 ; Q3]", "Écart de score moyen"]),
        "|---|---|---|---|---|---|---|---|",
        row("Global, brut", [*spread(glob["group"]), *spread(glob["other"]), gap_cell(glob["raw"])]),
        row("Global, mélange de catégories égal", [*spread(glob["group"]), fmt(glob["n_other"]),
                                                   num(glob["mean_other_standardized"], 3), "—", gap_cell(glob["standardized"])]),
        *[row(name, [*spread(ref["by_category"][name]["group"]), *spread(ref["by_category"][name]["other"]), "—"])
          for name in CATEGORY_KEYS],
        "",
        (f"Part des vraies références dont le score atteint le seuil de F1 de leur catégorie (choisi sur la validation, moyenne "
         f"des graines) : {pct(glob['flagged_group'])} vers un travail rétracté, {pct(glob['flagged_other'])} pour les autres."),
        "",
        f"**Conclusion.** {conclusions[1]}",
        "",
        f"## 3. {ANALYSES['shared_author']['title']}",
        "",
        ("Auteur commun : `shares_author`, au moins un auteur partagé par le citant et le cité. L'écart de prévalence entre les "
         "deux groupes vient de la construction du jeu (limite connue du pilote : trop peu de candidats négatifs partageant un "
         f"auteur). « † » : catégorie sous le seuil de {minimum}."),
        "",
        *size_table(authors, minimum),
        "",
        "Métriques (moyenne des graines, intervalle du bootstrap entre crochets) :",
        "",
        *metric_table(authors, models),
        "",
        "Écarts dans chaque sous-groupe :",
        "",
        *gap_table(authors, pairs),
        "",
        "Catégories sous le seuil : distribution des scores (score moyen des graines par arête), sans métrique.",
        "",
        *distribution_table(authors, models),
        "",
        f"**Conclusion.** {conclusions[2]}",
        "",
    ]
    return lines, conclusions


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, sub = cfg_all["evaluation"], cfg_all["subgroups"]
    directory = ROOT / cfg["scores_dir"]
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    closure = read(directory / "han" / "best.json")
    models = {"main": read(directory / "gat" / "selection.json")["retained_model"], "best_han": closure["best_model"],
              "standard_han": closure["standard_model"], "plain": sub["best_plain_model"], "reference": cfg["reference_model"],
              "floor": cfg["floor_model"]}
    if any(q not in sub["quantiles"] for q in map(float, SHOWN)):
        raise SystemExit(f"`subgroups.quantiles` doit contenir {SHOWN}")
    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    flags = load_flags(ROOT / cfg_all["features"]["labels_dir"], ROOT / cfg_all["features"]["out_dir"])
    flags = flags.iloc[sets["test"].rows].reset_index(drop=True)
    draws = article_draws(sets["test"].n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    summary = analyse(directory, sets, flags, models, cfg_all["seeds"], draws, sub["min_count"], sub["quantiles"],
                      cfg["confidence_level"], cfg.get("bootstrap_workers", 1))

    # control: the whole main set must give back the final table of phase 9
    previous = directory / "ga" / "report_summary.json"
    if previous.exists():
        closing = read(previous)["closure"]["models"]
        for model in models.values():
            if model in closing and abs(closing[model]["test"][MAIN]["mean"] - summary["main_set"]["models"][model][MAIN]["mean"]) > 1e-9:
                raise SystemExit(f"{model} : la métrique principale sur l'ensemble principal diffère de celle de la phase 9")

    (directory / "subgroups").mkdir(parents=True, exist_ok=True)
    write_json_atomic(directory / "subgroups" / "summary.json", summary)
    lines, conclusions = render(read(directory / "subgroups" / "summary.json"))
    path = ROOT / cfg_all["paths"]["reports"] / "10_subgroups.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path, conclusions


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path, conclusions = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    for conclusion in conclusions:
        print(" -", conclusion)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
