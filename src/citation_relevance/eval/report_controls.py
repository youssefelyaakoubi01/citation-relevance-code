"""Phase 11 -> ``reports/11_controls.md``: the control experiments asked by the cold review of the article.

Nothing is trained here. The report reads the scores saved by every model, calls ``eval/controls.py``,
saves its summary in ``<scores dir>/controls/summary.json`` and writes the report from that summary
alone. The controls came after the test split had been read: nothing is selected from them, and every
one is reported whatever it gives.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from citation_relevance.data.extract import fmt, now, write_json_atomic
from citation_relevance.data.stats import num, pct
from citation_relevance.eval.controls import KEYS, PR, ROC, Evaluator, analyse, costs
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, article_draws
from citation_relevance.eval.report_baselines import PAIRS_10_11, cached_bootstrap
from citation_relevance.eval.scores import available_models, load_eval_sets, load_scores
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.models.gat import CONTROLS, architecture_models, model_name, reach_file
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_controls")

WHAT = {
    "mlp_plain": "Embedding MLP sans les cinq comptages de structure (six caractéristiques d'arête : texte et métadonnées)",
    "gat_plain": "GAT retenu, classifieur sans les cinq comptages de structure",
    "gat_cited": "GAT retenu, classifieur lisant la seule représentation du travail cité, sans caractéristique d'arête",
    "gat_cited_noedge": "même contrôle, les deux messages entre le citant et le cité de chaque arête à classer retirés du mini-lot",
    "gat_citing": "GAT retenu, classifieur lisant la seule représentation de l'article citant, sans caractéristique d'arête",
    "gat_cited_alone": ("« cité seul », un sous-graphe échantillonné par arête à classer, semé depuis le travail cité, d'où "
                        "l'article citant est retiré à tous les sauts"),
    "base_plain": ("réseau à zéro saut (le code du GAT sans passage de messages), classifieur sans les cinq comptages de "
                   "structure ; le modèle à zéro saut qui les lit est complété aux mêmes graines"),
}
ROLE_LABELS = {
    "gat": "GAT retenu", "gat_plain": "GAT sans les comptages", "mlp": "Embedding MLP", "mlp_plain": "Embedding MLP sans les comptages",
    "gat_cited": "GAT, cité seul", "gat_cited_noedge": "GAT, cité seul, sans l'arête à classer", "gat_citing": "GAT, citant seul",
    "mlp_cited": "MLP cité seul (plancher)", "mlp_citing": "MLP citant seul",
    "gat_cited_alone": "GAT, cité seul, citant retiré de son sous-graphe (contrôle 5)",
    "base": "Zéro saut", "base_plain": "Zéro saut sans les comptages",
}
GAP_LABELS = {
    "total": "Total : comptages et passage de messages",
    "counts_without_messages": "Comptages, sans passage de messages",
    "messages_with_counts": "Passage de messages, comptages lus",
    "messages_without_counts": "Passage de messages, sans comptages",
    "counts_with_messages": "Comptages, avec passage de messages",
}
FEATURE_LABELS = {
    "pair_counts": "Quatre comptages de paires, sans le degré entrant",
    "in_degree": "Degré entrant du cité, seul",
    "counts_vs_text": "Comptages sans texte contre texte sans comptages",
}
ARCHITECTURE_LABELS = {      # control 6: the same differences, the network with zero hops in the place of the perceptron
    "total": "Total : comptages et passage de messages",
    "counts_without_messages": "Comptages, sans passage de messages (zéro saut avec − sans)",
    "messages_with_counts": "Passage de messages, comptages lus (GAT − zéro saut)",
    "messages_without_counts": "Passage de messages, sans comptages (GAT sans comptages − zéro saut sans comptages)",
    "counts_with_messages": "Comptages, avec passage de messages",
}
ORDER_LABELS = {"counts_first": "comptages d'abord, puis passage de messages",
                "messages_first": "passage de messages d'abord, puis comptages"}


# ====================================================================== formatting
def signed(value: float, digits: int = 3) -> str:
    return ("+" if value >= 0 else "−") + num(abs(value), digits)


def row(label: str, values: list[str]) -> str:
    return f"| {label} | " + " | ".join(values) + " |"


def bracket(low: float, high: float, digits: int = 3, sign: bool = False) -> str:
    cell = signed if sign else num
    return f"[{cell(low, digits)} ; {cell(high, digits)}]"


def value_cell(entry: dict[str, Any], key: str) -> str:
    return f"{num(entry['test'][key]['mean'], 3)} {bracket(*entry['interval'][key])}"


def gap_cell(gap: dict[str, Any], key: str) -> str:
    part = gap["keys"][key]
    return f"{signed(part['difference'])} {bracket(part['low'], part['high'], sign=True)}" + ("" if part["excludes_zero"] else " (ns)")


def seeds_cell(values: list[float], digits: int = 4, sign: bool = False) -> str:
    return " / ".join((signed if sign else num)(value, digits) for value in values)


def std_cell(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else num(value, digits)


def name_cell(first: str, second: str) -> str:
    return f"`{first}` − `{second}`"


# ====================================================================== tables
def model_table(block: dict[str, Any], roles: list[str], chance: dict[str, float], roc: bool = False) -> list[str]:
    head = ["Modèle", "Graines", "Validation", "Métrique principale", *[f"AUC-PR {name}" for name in CATEGORY_KEYS],
            "Écart-type entre graines"]
    if roc:
        head.append("AUC-ROC " + " / ".join(CATEGORY_KEYS))
    lines = [row("Rôle", head), "|" + "---|" * (len(head) + 1)]
    for role in roles:
        entry = block["models"][role]
        cells = [f"`{entry['model']}`", str(len(entry["seeds"])), num(entry["val"][MAIN]["mean"], 4), value_cell(entry, MAIN),
                 *[value_cell(entry, key) for key in PR], std_cell(entry["test"][MAIN]["std"])]
        if roc:
            cells.append(" / ".join(num(entry["test"][key]["mean"], 3) for key in ROC))
        lines.append(row(ROLE_LABELS[role], cells))
    cells = ["", "", "", num(chance[MAIN], 3), *[num(chance[key], 3) for key in PR], ""]
    if roc:
        cells.append("0,500 / 0,500 / 0,500")
    lines.append(row("Hasard (prévalence)", cells))
    return lines


def gap_table(gaps: dict[str, dict[str, Any]], labels: dict[str, str] | None = None) -> list[str]:
    """One row per paired difference; with ``labels``, a first column says what each difference measures."""
    head = ["Modèles", "Métrique principale", *[f"AUC-PR {name}" for name in CATEGORY_KEYS], "Par graine (métrique principale)"]
    head = ["Écart", *head] if labels else head
    lines = [row(head[0], head[1:]), "|" + "---|" * len(head)]
    for name, gap in gaps.items():
        cells = [name_cell(gap["first"], gap["second"]), *[gap_cell(gap, key) for key in KEYS],
                 seeds_cell(gap["keys"][MAIN]["by_seed"]["per_seed"], sign=True)]
        cells = [labels[name], *cells] if labels else cells
        lines.append(row(cells[0], cells[1:]))
    return lines


def seed_gap_table(gaps: list[dict[str, Any]]) -> list[str]:
    lines = [row("Écart", ["Graines", "Bootstrap apparié", "Écart par graine", "Minimum", "Maximum", "Graines du signe de la moyenne",
                           "Écart-type du premier", "Écart-type du second", "Sous la tolérance entre graines"]),
             "|---|---|---|---|---|---|---|---|---|---|"]
    for gap in gaps:
        by_seed = gap["keys"][MAIN]["by_seed"]
        within = "—" if gap["within_tolerance"] is None else ("oui" if gap["within_tolerance"] else "non")
        lines.append(row(name_cell(gap["first"], gap["second"]),
                         [str(len(gap["seeds"])), gap_cell(gap, MAIN), seeds_cell(by_seed["per_seed"], sign=True),
                          signed(by_seed["min"], 4), signed(by_seed["max"], 4), f"{by_seed['same_sign']} sur {by_seed['n']}",
                          std_cell(gap["std_first"]), std_cell(gap["std_second"]), within]))
    return lines


def std_table(models: dict[str, dict[str, Any]]) -> list[str]:
    lines = [row("Modèle", ["Graines", "Métrique principale par graine", "Moyenne", "Écart-type", "Écart-type (n − 1)", "Minimum",
                            "Maximum", "Écart-type AUC-PR " + " / ".join(CATEGORY_KEYS)]), "|---|---|---|---|---|---|---|---|---|"]
    for model, entry in models.items():
        main = entry["test"][MAIN]
        lines.append(row(f"`{model}`", [str(len(entry["seeds"])), seeds_cell(main["per_seed"]), num(main["mean"], 4),
                                        std_cell(main["std"]), std_cell(main["std_sample"]), num(main["min"], 4), num(main["max"], 4),
                                        " / ".join(std_cell(entry["test"][key]["std"]) for key in PR)]))
    return lines


def reach_table(block: dict[str, Any]) -> list[str]:
    cell = lambda part: "—" if part["share"] is None else f"{pct(part['share'])} de {fmt(part['n'])}"
    lines = [row("Catégorie", ["Vraies références", "Négatifs"]), "|---|---|---|"]
    for name in CATEGORY_KEYS:
        lines.append(row(name, [cell(block["categories"][name]["references"]), cell(block["categories"][name]["negatives"])]))
    lines.append(row("Trois catégories", [cell(block["total"]["references"]), cell(block["total"]["negatives"])]))
    return lines


def cost_table(block: dict[str, Any]) -> list[str]:
    opt = lambda value, digits=1: "—" if value is None else num(value, digits)
    lines = [row("Modèle", ["Graines", "Durée totale (min)", "Par entraînement (min)", "Époques", "Époque retenue", "Époque (s)",
                            "Pic de mémoire (Gio)"]), "|---|---|---|---|---|---|---|---|"]
    for model, entry in block.items():
        peak = None if entry["peak_gpu_mib"] is None else entry["peak_gpu_mib"] / 1024
        lines.append(row(f"`{model}`", [str(len(entry["seeds"])), num(entry["seconds"] / 60, 1), num(entry["run_seconds"] / 60, 1),
                                        opt(entry["epochs_run"]), opt(entry["best_epoch"]), opt(entry["epoch_seconds"]), opt(peak)]))
    return lines


# ====================================================================== rendering
def share_sentence(block: dict[str, Any], order: str) -> str:
    """The two parts of an order as shares of the total, on the main metric (ratios of mean differences, no interval)."""
    total = block["gaps"]["total"]["keys"][MAIN]["difference"]
    parts = [(name, block["gaps"][name]["keys"][MAIN]["difference"]) for name in block["orders"][order]]
    return (f"{ORDER_LABELS[order]} : " + " ; ".join(f"{GAP_LABELS[name].lower()} {signed(value)} ({pct(value / total, 0)} du total)"
                                                     for name, value in parts))


def rule_sentence(five: dict[str, Any]) -> str:
    """What the rule of control 5, fixed before its launch, says of the measured difference."""
    main, threshold = five["gap"]["keys"][MAIN], num(five["threshold"], 2)
    if five["verdict"] == "none":
        why = ("l'intervalle contient zéro" if not main["excludes_zero"] else f"l'écart est sous le seuil de {threshold}")
        return f"aucun indice venant du voisinage du cité n'est détecté au-delà du plancher ({why})"
    return f"indice résiduel venant du voisinage du cité (intervalle hors de zéro et écart d'au moins {threshold})"


def neighbourhood_conclusion(five: dict[str, Any]) -> str:
    return (f"**Contrôle 5, voisinage du cité sans l'article citant** ({len(five['seeds'])} graines) : métrique principale "
            f"{num(five['model']['test'][MAIN]['mean'], 3)} pour `{five['control']}` ; écart apparié avec le plancher "
            f"`{five['floor']}` : {gap_cell(five['gap'], MAIN)}. Règle fixée avant le lancement : **{rule_sentence(five)}**.")


def neighbourhood_section(five: dict[str, Any], end: dict[str, Any], chance: dict[str, float], names: dict[str, str]) -> list[str]:
    """Control 5: the cited work alone, on a subgraph from which its citing article is removed at every hop."""
    block = {"models": {**end["models"], "gat_cited_alone": five["model"]}}
    setting = (
        f"Demandé après lecture des contrôles 1 à 4. `{five['control']}` : le classifieur lit la seule représentation du travail "
        "cité, sans caractéristique d'arête, comme au contrôle 3 ; mais chaque arête à classer a son propre sous-graphe "
        "échantillonné, semé depuis le seul travail cité, et tout message qui entre dans l'article citant ou en sort y est "
        "supprimé. L'article citant ne peut donc atteindre le cité à aucun saut, à l'entraînement comme à l'évaluation. Mêmes "
        "nombres de voisins par saut, mêmes hyperparamètres et même profondeur que le GAT retenu. Le retrait se fait après le "
        "tirage : une place que l'article citant occupait parmi les citants échantillonnés n'est pas tirée de nouveau, pour les "
        "vraies références comme pour les négatifs. Les sous-graphes d'un mini-lot n'ont aucun nœud commun : le mini-lot est "
        f"coupé en {five['disjoint_split']} sous-lots dont les gradients s'accumulent en un seul pas d'optimiseur, celui du "
        "mini-lot entier.")
    rule = (
        f"**Règle fixée avant le lancement** (`controls.neighbourhood_rule`) : écart apparié avec `{five['floor']}` sur les mêmes "
        f"graines, métrique principale ; un intervalle qui contient zéro ou un écart sous {num(five['threshold'], 2)} : aucun "
        "indice venant du voisinage du cité n'est détecté au-delà du plancher ; sinon : indice résiduel, rapporté avec sa valeur. "
        f"**Résultat : {gap_cell(five['gap'], MAIN)} ; {rule_sentence(five)}.**")
    floor = (
        f"**Les deux modèles n'ont pas les mêmes entrées.** Le plancher `{five['floor']}` lit l'embedding du cité, son rang "
        f"centile, son nombre d'autres citants et son année de publication. `{five['control']}` lit les embeddings du cité et "
        "de ses voisins échantillonnés, et aucune de ces trois caractéristiques. L'écart compare donc deux jeux d'entrées ; il "
        "n'isole pas ce que le voisinage ajouterait à un jeu d'entrées fixe. La règle fixée avant le lancement et son verdict "
        "ne changent pas. Une vraie référence perd ici un vrai citant (l'article citant) ; un négatif perd le citant injecté.")
    sampled = [] if not five["sampled"] else [
        ("Part des arêtes du test de l'ensemble principal dont l'article citant avait été échantillonné dans le sous-graphe du "
         f"cité, à n'importe quel saut, avant son retrait (passage retiré avec les mêmes réglages, graines "
         f"{seeds_cell(five['sampled']['seeds'], 0)}) :"), "", *reach_table(five["sampled"]), ""]
    gaps = {"alone_minus_floor": five["gap"], "noedge_minus_alone": five["indirect"]}
    labels = {"alone_minus_floor": "Voisinage du cité sans le citant, au-dessus du plancher (règle)",
              "noedge_minus_alone": "Chemins indirects venant du citant (messages directs seuls retirés − citant retiré)"}
    return [
        "### Contrôle 5 : le travail cité seul, l'article citant retiré de son sous-graphe",
        "",
        setting,
        "",
        *model_table(block, ["gat_cited_alone", "gat_cited_noedge", "gat_cited", "mlp_cited"], chance, roc=True),
        "",
        *gap_table(gaps, labels),
        "",
        rule,
        "",
        floor,
        "",
        *sampled,
    ]


def equal_sentence(block: dict[str, Any]) -> str:
    """The two contributions at the same position, and the one paired difference both comparisons are."""
    part = lambda name: signed(block["gaps"][name]["keys"][MAIN]["difference"])
    equal = block["equal"]
    return (f"seuls, les comptages apportent {part('counts_without_messages')} et le passage de messages "
            f"{part('messages_without_counts')} ; en second, {part('counts_with_messages')} et {part('messages_with_counts')} ; "
            f"dans les deux cas l'écart est {name_cell(equal['first'], equal['second'])} = {gap_cell(equal, MAIN)}")


def architecture_verdict(six: dict[str, Any]) -> str:
    """What the rule of control 6, fixed before its launch, says of the decomposition at equal architecture."""
    if six["holds"]:
        return "à architecture égale aussi, les comptages apportent plus que le passage de messages à position égale"
    return ("à architecture égale, « à position égale, les comptages apportent plus » n'est pas confirmé : le texte de "
            "l'article n'est pas modifié avant décision de l'auteur")


def architecture_conclusion(six: dict[str, Any]) -> str:
    roles = six["roles"]
    return (f"**Contrôle 6, décomposition à architecture égale** ({len(six['seeds'])} graines) : avec `{roles['mlp']}` et "
            f"`{roles['mlp_plain']}` à la place du perceptron, le total est {gap_cell(six['gaps']['total'], MAIN)} ; "
            f"{equal_sentence(six)}. Règle fixée avant le lancement : **{architecture_verdict(six)}**.")


def architecture_section(six: dict[str, Any], dec: dict[str, Any], chance: dict[str, float]) -> list[str]:
    """Control 6: the decomposition of controls 1 and 2 with the network with zero hops in the place of the perceptron."""
    roles = six["roles"]
    block = {"models": {"gat": six["models"]["gat"], "gat_plain": six["models"]["gat_plain"], "base": six["models"]["mlp"],
                        "base_plain": six["models"]["mlp_plain"]}}
    setting = (
        "Demandé après la relecture de cohérence de l'article (phase R8), donc après lecture des contrôles 1 à 5 et du test. "
        "Dans la décomposition ci-dessus, le modèle sans passage de messages est un perceptron (`"
        f"{dec['roles']['mlp']}`, `{dec['roles']['mlp_plain']}`) : les écarts « passage de messages » y comparent un GAT à "
        "un perceptron, donc deux architectures et deux jeux d'hyperparamètres. Ici le modèle sans passage de messages est le "
        f"réseau à zéro saut : le code du GAT sans aucune couche de messages, avec les hyperparamètres du GAT retenu. "
        f"`{roles['mlp_plain']}` est ce réseau sans les cinq comptages ; `{roles['mlp']}`, qui les lit, existait sur "
        f"{six['added']['kept']} graines et a été complété aux graines {seeds_cell(six['added']['seeds'], 0)} "
        f"({num(six['added']['seconds'], 0)} s d'entraînement), ses graines antérieures étant gardées telles quelles. "
        "Aucune recherche, aucune sélection.")
    rule = (
        f"**Règle fixée avant le lancement** (`controls.architecture_rule`) : {six['rule']} "
        f"**Résultat : {equal_sentence(six)} ; {architecture_verdict(six)}.**")
    side = lambda name: [GAP_LABELS[name], gap_cell(dec["gaps"][name], MAIN), gap_cell(six["gaps"][name], MAIN)]
    return [
        "### Contrôle 6 : la même décomposition à architecture égale",
        "",
        setting,
        "",
        f"Les quatre modèles sur les mêmes graines ({seeds_cell(six['seeds'], 0)}) :",
        "",
        *model_table(block, ["gat", "gat_plain", "base", "base_plain"], chance),
        "",
        "Écarts appariés :",
        "",
        *gap_table({**six["gaps"], "equal": six["equal"]},
                   {**ARCHITECTURE_LABELS, "equal": "Position égale : zéro saut avec les comptages − GAT sans les comptages"}),
        "",
        rule,
        "",
        "Les deux décompositions côte à côte, métrique principale :",
        "",
        row("Écart", ["Contre le perceptron (contrôles 1 et 2)", "À architecture égale (contrôle 6)"]), "|---|---|---|",
        *[row(cells[0], cells[1:]) for cells in map(side, GAP_LABELS)],
        row("Position égale", [gap_cell(dec["equal"], MAIN), gap_cell(six["equal"], MAIN)]),
        "",
        ("Les chiffres de l'article restent ceux mesurés contre le perceptron. Dans chaque ordre, les deux parts redonnent le "
         "total par construction."),
        "",
    ]


def feature_section(features: list[dict[str, Any]]) -> list[str]:
    if not features:
        return []
    return [
        ("Écarts appariés entre modèles déjà entraînés, sur leurs graines communes. Les quatre comptages de paires portent sur le "
         "citant et le cité ensemble (couplage bibliographique, co-citation, références du citant qui citent le cité, co-citation "
         "avec les autres références) ; le degré entrant (`cited_in_degree`, nombre d'autres citants) est une propriété du seul "
         "travail cité. `mlp_embeddings_10` et `mlp_embeddings_6` ont les mêmes hyperparamètres ; `mlp_embeddings_11` a ceux de sa "
         "propre recherche."),
        "",
        *gap_table({str(i): gap for i, gap in enumerate(features)}, {str(i): FEATURE_LABELS[gap["what"]] for i, gap in enumerate(features)}),
        "",
    ]


def citing_sentence(varying: dict[str, Any], names: dict[str, str]) -> str:
    """Do the citing-only models give nearly the same score to every edge?"""
    cell = lambda role: (f"`{names[role]}` : écart-type {num(varying[role]['std'], 4)}, du 5ᵉ au 95ᵉ centile de "
                         f"{num(varying[role]['quantiles']['0.05'], 3)} à {num(varying[role]['quantiles']['0.95'], 3)}, "
                         + ("part de la variance entre articles citants non définie" if varying[role]["between_articles"] is None
                            else f"{pct(varying[role]['between_articles'])} de la variance entre articles citants"))
    return ("**Scores côté citant.** Sur les arêtes du test de l'ensemble principal, moyenne des graines : " + cell("gat_citing") + " ; "
            + cell("mlp_citing") + f" ; pour comparaison, {cell('gat')}. Un modèle qui ne lit que l'article citant donne presque le même "
            "score à toutes les références d'un même article ; ses scores varient peu d'un article à l'autre au regard de ceux du "
            "modèle retenu.")


def render(summary: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The lines of the report and its conclusions, from the summary alone."""
    dec, end, chance = summary["decomposition"], summary["one_end"], summary["chance"]
    level, small = pct(summary["level"], 0), summary["small_gap"]
    gaps, names, cost = summary["paper_gaps"], summary["names"], summary["costs"]
    main = lambda gap: gap["keys"][MAIN]
    total = dec["gaps"]["total"]
    small_gaps = [gap for gap in gaps if gap["small"]]
    large_gaps = [gap for gap in gaps if not gap["small"]]
    within = [gap for gap in small_gaps if gap["within_tolerance"]]
    mixed = [gap for gap in small_gaps if main(gap)["by_seed"]["same_sign"] < main(gap)["by_seed"]["n"]]
    crossing = [gap for gap in small_gaps if not main(gap)["excludes_zero"]]
    listing = lambda found: ", ".join(name_cell(gap["first"], gap["second"]) for gap in found) if found else "aucun"
    end_value = lambda role, key=MAIN: num(end["models"][role]["test"][key]["mean"], 3)
    planned = summary["planned_seeds"]
    five, features, varying = summary.get("neighbourhood"), summary.get("feature_gaps") or [], end.get("score_spread")
    six = summary.get("architecture")
    short = {model: (len(entry["seeds"]), planned[model]) for model, entry in cost.items() if len(entry["seeds"]) < planned.get(model, 0)}

    conclusions = [
        (f"**Apport du graphe, en deux parts** ({len(dec['seeds'])} graines) : `{dec['roles']['gat']}` dépasse "
         f"`{dec['roles']['mlp_plain']}`, qui ne lit ni comptage ni message, de {gap_cell(total, MAIN)}. "
         f"Dans l'ordre « {share_sentence(dec, 'counts_first')} ». Dans l'ordre « {share_sentence(dec, 'messages_first')} ». "
         "Les deux ordres ne donnent pas les mêmes parts : les deux apports se recouvrent."),
        (f"**Travail cité seul, voisinage compris** ({len(end['seeds'])} graines) : métrique principale {end_value('gat_cited')} pour "
         f"`{names['gat_cited']}`, {end_value('gat_cited_noedge')} pour `{names['gat_cited_noedge']}`, contre "
         f"{end_value('mlp_cited')} pour `{names['mlp_cited']}` et un hasard de {num(chance[MAIN], 3)} ; côté citant, "
         f"{end_value('gat_citing')} pour `{names['gat_citing']}` contre {end_value('mlp_citing')} pour `{names['mlp_citing']}`. "
         f"Écarts appariés : {name_cell(names['gat_cited'], names['mlp_cited'])} = {gap_cell(end['gaps']['gat_cited_minus_mlp_cited'], MAIN)} ; "
         f"{name_cell(names['gat_cited_noedge'], names['mlp_cited'])} = "
         f"{gap_cell(end['gaps']['gat_cited_noedge_minus_mlp_cited'], MAIN)}."),
        *([neighbourhood_conclusion(five)] if five else []),
        *([architecture_conclusion(six)] if six else []),
        *([("**Comptages de paires, degré entrant, texte** (sans entraînement) : " + " ; ".join(
            f"{FEATURE_LABELS[gap['what']].lower()} ({name_cell(gap['first'], gap['second'])}) : {gap_cell(gap, MAIN)}"
            for gap in features) + ".")] if features else []),
        (f"**Variation entre graines** : {len(small_gaps)} des {len(gaps)} écarts de l'article sont sous {num(small, 2)} en valeur "
         f"absolue ; {len(within)} d'entre eux ne dépassent pas le plus grand des deux écarts-types entre graines des modèles comparés "
         f"({listing(within)}) ; {len(mixed)} changent de signe d'une graine à l'autre ({listing(mixed)}) ; {len(crossing)} ont un "
         f"intervalle du bootstrap qui contient zéro ({listing(crossing)})."),
    ]

    source = (f"Rapport généré le {summary['generated']} par `citation_relevance.eval.report_controls`, à partir de "
              "`pilot_scores/controls/summary.json` seul. Aucun chiffre n'est saisi à la main.")
    after_test = (
        "**Ces contrôles viennent après lecture du test.** Ils ont été demandés par la relecture à froid de l'article "
        "(`paper/PLAN.md`, section 14, points M1, M2 et M4) et, pour le contrôle 6, par sa relecture de cohérence (section 16, "
        "point 5), alors que les résultats du test de tous les modèles étaient connus. "
        "Ils ne servent à aucune sélection : mêmes données, mêmes graines, hyperparamètres et profondeur des modèles retenus, "
        "aucune recherche. Ils sont rapportés quels que soient leurs résultats.")
    measure = (
        "Tout est mesuré sur le test de l'ensemble principal, par catégorie thématique. Intervalles : bootstrap apparié sur les "
        f"articles citants ({fmt(summary['draws'])} tirages, niveau {level}), les graines étant moyennées dans chaque tirage ; un "
        "écart entre deux modèles est la moyenne de ses tirages, sur les mêmes graines des deux côtés ; « (ns) » : l'intervalle "
        "contient zéro. Les écarts « par graine » sont calculés sur le test entier, graine par graine : leur moyenne peut différer "
        "de celle du bootstrap à la quatrième décimale.")
    counts = (
        "Les cinq comptages de structure sont les caractéristiques calculées sur les citations visibles : couplage bibliographique, "
        "co-citation, références de l'article citant qui citent aussi le cité, co-citation avec les autres références, nombre "
        "d'autres citants du cité. Un modèle « sans les comptages » garde la similarité cosinus et les cinq caractéristiques de "
        "métadonnées. Le contrôle 4 n'entraîne rien.")
    incomplete = ("**Contrôles incomplets** : " + " ; ".join(f"`{model}` a {have} graines sur {want}" for model, (have, want) in short.items())
                  + ". Les tableaux portent sur les graines présentes.")
    two_orders = (
        "Le total se décompose de deux façons, selon ce qui est ajouté en premier au modèle qui ne lit ni comptage ni message "
        "(parts de la métrique principale : rapports de deux écarts moyens, sans intervalle) :")
    one_side = (
        f"Graines {seeds_cell(end['seeds'], 0)}. Le classifieur ne reçoit ni l'autre extrémité ni aucune caractéristique d'arête. "
        "Les deux MLP sont ceux de la phase 6 : « cité seul » lit l'embedding du cité, son rang centile, son nombre d'autres citants "
        "et son année ; « citant seul » lit l'embedding du citant.")
    reading = (
        f"**Ce que chaque variante contrôle.** L'arête à classer est aussi une arête de messages : dans `{names['gat_cited']}`, la "
        "représentation du cité reçoit le message de son citant quand celui-ci est tiré parmi les citants échantillonnés. Ce modèle "
        "ne sépare donc pas un indice porté par le voisinage du cité de l'information que le citant apporte comme voisin. "
        f"`{names['gat_cited_noedge']}` retire les deux messages entre le citant et le cité de chaque arête à "
        "classer du mini-lot, à l'entraînement comme à l'évaluation ; le citant peut encore atteindre le cité en deux sauts, par une "
        "de ses autres références qui cite ce travail. Côté citant, toutes les arêtes d'un même article reçoivent la même "
        "représentation : le contrôle ne peut ordonner les références d'un article entre elles.")
    reached = [] if not end["reach"] else [
        ("Part des arêtes du test de l'ensemble principal dont le cité reçoit le message de son citant (passage des mini-lots "
         f"d'évaluation retiré avec les mêmes réglages, graines {seeds_cell(end['reach']['seeds'], 0)} ; ce n'est pas le passage "
         "qui a produit les scores enregistrés) :"), "", *reach_table(end["reach"]), ""]
    spread_text = (
        "Métrique principale du test de l'ensemble principal, graine par graine, pour tous les modèles de l'article. Écart-type : "
        "convention du projet (`np.std`, division par n), et écart-type d'échantillon (n − 1) à côté. Un modèle à une graine n'a pas "
        "d'aléa d'entraînement.")
    small_text = (
        f"**Écarts de l'article sous {num(small, 2)} en valeur absolue** ({len(small_gaps)} sur {len(gaps)}). « Sous la tolérance » : "
        "la valeur absolue de l'écart ne dépasse pas le plus grand des deux écarts-types entre graines, la règle des choix faits sur "
        "la validation appliquée ici au test, pour décrire et non pour décider. Les graines de deux modèles ne sont appariées que "
        "par leur numéro.")
    outside = ("Hors de ces tableaux : les écarts de fitness de la recherche de configuration (validation, deux graines, sans "
               "intervalle) et les écarts par sous-groupe de la phase 10.")
    eleventh = {str(i): gap for i, gap in enumerate(summary["eleventh"])}
    constant = [] if not varying else [citing_sentence(varying, names), ""]
    control_rows = [("1", "mlp_plain"), ("2", "gat_plain"), ("3", "gat_cited"), ("3", "gat_cited_noedge"), ("3", "gat_citing"),
                    *([("5", "gat_cited_alone")] if five else []), *([("6", "base_plain")] if six else [])]
    hours = summary["announced_hours"]
    later = summary.get("announced_hours_nociting")
    duration = (f"Durée annoncée avant le lancement : {num(hours['expected'], 1)} heures attendues, {num(hours['max'], 1)} au pire"
                + (f" pour les contrôles 1 à 3 ; {num(later['expected'], 1)} attendues, {num(later['max'], 1)} au pire pour le "
                   "contrôle 5" if five and later else "")
                + f". Durée d'entraînement mesurée : {num(sum(entry['seconds'] for entry in cost.values()) / 3600, 2)} heures.")
    if six:
        minutes = summary["announced_minutes_architecture"]
        trained = cost[names["base_plain"]]["seconds"] + six["added"]["seconds"]
        duration += (f" Contrôle 6, annoncé avant son lancement : {num(minutes['expected'], 0)} minutes attendues, "
                     f"{num(minutes['max'], 0)} au pire, rapport compris ; entraînement mesuré : {num(trained / 60, 1)} minutes.")
    lines = [
        "# Phase 11 : expériences de contrôle",
        "",
        source,
        "",
        after_test,
        "",
        measure,
        "",
        "## Ce que disent les contrôles",
        "",
        *[f"{i}. {text}" for i, text in enumerate(conclusions, 1)],
        "",
        "## 1. Modèles de contrôle",
        "",
        row("Contrôle", ["Identifiant", "Ce qui change", "Graines", "Hyperparamètres de"]), "|---|---|---|---|---|",
        *[row(number, [f"`{names[role]}`", WHAT[role], f"{len(cost[names[role]]['seeds'])} sur {planned[names[role]]} prévues",
                       f"`{cost[names[role]]['hyperparameters_from']}`"])
          for number, role in control_rows],
        "",
        counts,
        "",
        *([incomplete, ""] if short else []),
        "## 2. Contrôles 1 et 2 : comptages de structure et passage de messages",
        "",
        f"Les quatre modèles sur les mêmes graines ({seeds_cell(dec['seeds'], 0)}) :",
        "",
        *model_table(dec, ["gat", "gat_plain", "mlp", "mlp_plain"], chance),
        "",
        "Écarts appariés :",
        "",
        *gap_table(dec["gaps"], GAP_LABELS),
        "",
        two_orders,
        "",
        f"- {share_sentence(dec, 'counts_first')} ;",
        f"- {share_sentence(dec, 'messages_first')}.",
        "",
        "Dans chaque ordre, les deux parts redonnent le total par construction. Le rapport ne préfère aucun des deux ordres.",
        "",
        f"À position égale : {equal_sentence(dec)}.",
        "",
        *(architecture_section(six, dec, chance) if six else []),
        "## 3. Contrôle 3 : un seul côté de l'arête",
        "",
        one_side,
        "",
        *model_table(end, ["gat_cited", "gat_cited_noedge", "gat_citing", "mlp_cited", "mlp_citing"], chance, roc=True),
        "",
        "Écarts appariés :",
        "",
        *gap_table(end["gaps"]),
        "",
        reading,
        "",
        *reached,
        *constant,
        *(neighbourhood_section(five, end, chance, names) if five else []),
        "## 4. Comptages de paires, degré entrant et texte (sans entraînement)",
        "",
        *feature_section(features),
        "Le même modèle avec et sans le nombre d'autres citants du cité (`cited_in_degree`), pour les quatre familles de la phase 6 :",
        "",
        *gap_table(eleventh),
        "",
        "## 5. Contrôle 4 : variation entre graines sur le test",
        "",
        spread_text,
        "",
        *std_table(summary["models"]),
        "",
        small_text,
        "",
        *seed_gap_table(small_gaps),
        "",
        f"Les autres écarts de l'article ({len(large_gaps)}) :",
        "",
        *seed_gap_table(large_gaps),
        "",
        outside,
        "",
        "## 6. Coût des contrôles",
        "",
        *cost_table(cost),
        "",
        duration,
        "",
    ]
    return lines, conclusions


# ====================================================================== computation
def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, controls = cfg_all["evaluation"], cfg_all["controls"]
    directory = ROOT / cfg["scores_dir"]
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    retained = read(directory / "gat" / "selection.json")
    hops = retained["depth"]
    names = {"gat": retained["retained_model"], "gat_plain": model_name(hops, "nocounts"), "mlp": cfg_all["subgroups"]["best_plain_model"],
             "mlp_plain": controls["mlp"], "gat_cited": model_name(hops, "cited"), "gat_cited_noedge": model_name(hops, "cited_noedge"),
             "gat_citing": model_name(hops, "citing"), "mlp_cited": cfg["floor_model"], "mlp_citing": "mlp_citing_only",
             "gat_cited_alone": model_name(hops, controls["neighbourhood_rule"]["control"])}
    control_models = [controls["mlp"], *[model_name(hops, extra) for extra in CONTROLS]]
    planned = {controls["mlp"]: len(cfg_all["seeds"]), **{model_name(hops, extra): n for extra, n in controls["gat"].items()}}
    present = available_models(directory)
    zero = architecture_models(cfg_all)                          # control 6, once it is trained
    six = zero["plain"] in present
    if six:
        names |= {"base": zero["counts"], "base_plain": zero["plain"]}
        control_models.append(zero["plain"])
        planned[zero["plain"]] = controls["architecture"]["seeds"]
    missing = [model for model in control_models if model not in present]
    if missing:
        raise SystemExit(f"contrôles absents : {missing} ; lancer `make controls-bg`")
    article_models = [model for model in present if model not in control_models]

    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    main = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    masks = {split: main[data.rows] for split, data in sets.items()}
    main_sets = {split: data.restrict(masks[split]) for split, data in sets.items()}
    draws = article_draws(sets["test"].n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    workers = cfg.get("bootstrap_workers", 1)

    scores, thresholds, metas = {}, {}, {}
    for model in present:
        by_seed, meta = load_scores(directory, model, sets)
        if meta.get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        scores[model] = {seed: {split: values[masks[split]] for split, values in by_split.items()} for seed, by_split in by_seed.items()}
        thresholds[model] = {seed: meta["thresholds"][str(seed)] for seed in by_seed}
        metas[model] = meta
    # a control must have the hyper-parameters of the model it is compared with
    for control, base in ((names["mlp_plain"], names["mlp"]), *[(model_name(hops, extra), names["gat"]) for extra in CONTROLS],
                          *([(names["base_plain"], names["gat"]), (names["base"], names["gat"])] if six else [])):
        if metas[control]["hyperparameters"] != metas[base]["hyperparameters"]:
            raise SystemExit(f"{control} n'a pas les hyperparamètres de {base}")

    def sampler(model: str, seeds: list[int], by_seed: list[np.ndarray], chosen: list[dict[str, float]]) -> dict[str, np.ndarray]:
        tag = "__main_set" if seeds == sorted(scores[model]) else "__main_set_s" + "".join(str(seed) for seed in seeds)
        logger.info("%s%s", model, tag)
        return cached_bootstrap(directory, model + tag, by_seed, main_sets["test"], chosen, draws, directory / f"{model}.parquet", workers)

    def measured(extra: str) -> dict[int, np.ndarray] | None:
        """What ``control-reach`` saved for a control, on the test edges of the main set (None before it has run)."""
        path = reach_file(cfg_all, extra)
        if not path.exists():
            return None
        saved = np.load(path)
        if not np.array_equal(saved["rows"], sets["test"].rows):
            raise SystemExit(f"`controls/{path.name}` n'est pas aligné sur les arêtes du test : relancer `control-reach`")
        return {int(key.split("_")[1]): saved[key][masks["test"]] for key in saved.files if key.startswith("seed_")}

    five = controls["neighbourhood_rule"]["control"]
    batch_size = cfg_all["gat"]["batch_size"]
    # a control never trained with a smaller mini-batch
    for model in (*[model_name(hops, extra) for extra in CONTROLS], *([names["base_plain"], names["base"]] if six else [])):
        sizes = {run["batch_size"] for run in metas[model]["runs"].values()}
        if sizes != {batch_size}:
            raise SystemExit(f"{model} : mini-lots de {sorted(sizes)} arêtes au lieu de {batch_size}")
    evaluator = Evaluator(scores, thresholds, main_sets, sampler, cfg["confidence_level"])
    summary = analyse(evaluator, controls, names, article_models, cfg_all["seeds"], PAIRS_10_11, measured("cited"), measured(five))
    summary["neighbourhood"]["disjoint_split"] = metas[names["gat_cited_alone"]]["disjoint_split"]
    if six:
        block, wanted = summary["architecture"], cfg_all["seeds"][:controls["architecture"]["seeds"]]
        if block["seeds"] != wanted:
            raise SystemExit(f"contrôle 6 : graines {block['seeds']} au lieu de {wanted} ; lancer `make controls-architecture-bg`")
        # the network with zero hops was completed: the seeds of the depth ablation must be those the article reports
        ablation = read(directory / "gat" / "report_summary.json")
        earlier_seeds = ablation["depth_seeds"]
        before = ablation["ablation"][names["base"]]["test"][MAIN]["mean"]
        if abs(evaluator.entry(names["base"], earlier_seeds)["test"][MAIN]["mean"] - before) > 1e-9:
            raise SystemExit(f"{names['base']} : les graines {earlier_seeds} ne sont plus celles de la phase 7")
        added = [seed for seed in wanted if seed not in earlier_seeds]
        block["added"] = {"model": names["base"], "kept": len(earlier_seeds), "seeds": added,
                          "seconds": float(sum(metas[names["base"]]["runs"][str(seed)]["seconds"] for seed in added))}
        block["rule"] = " ".join(controls["architecture_rule"]["statement"].split())
    summary |= {"generated": now(), "draws": len(draws), "planned_seeds": planned, "announced_hours": controls["announced_hours"],
                "announced_hours_nociting": controls["announced_hours_nociting"],
                "announced_minutes_architecture": controls["announced_minutes_architecture"],
                "costs": costs({model: metas[model] for model in control_models})}

    # consistency: the retained models and their difference must be those of the earlier phases
    closing = read(directory / "ga" / "report_summary.json")["closure"]["models"]
    for model in (names["gat"], names["mlp"]):
        if abs(closing[model]["test"][MAIN]["mean"] - summary["models"][model]["test"][MAIN]["mean"]) > 1e-9:
            raise SystemExit(f"{model} : la métrique principale diffère de celle de la phase 9")
    earlier = read(directory / "subgroups" / "summary.json")["main_set"]["gaps"][f"{names['gat']}_minus_{names['mlp']}"][MAIN]
    recomputed = summary["decomposition"]["gaps"]["messages_with_counts"]["keys"][MAIN]["difference"]
    if len(summary["decomposition"]["seeds"]) == len(cfg_all["seeds"]) and abs(earlier["difference"] - recomputed) > 1e-9:
        raise SystemExit("l'écart entre le GAT retenu et l'Embedding MLP diffère de celui de la phase 10")

    (directory / "controls").mkdir(parents=True, exist_ok=True)
    write_json_atomic(directory / "controls" / "summary.json", summary)
    lines, conclusions = render(read(directory / "controls" / "summary.json"))
    path = ROOT / cfg_all["paths"]["reports"] / "11_controls.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path, conclusions


def estimate(cfg_all: dict) -> dict[str, float]:
    """Duration of the control experiments, from the saved runs of the retained GAT: every control of the GAT is a
    training of that model. Expected: its mean training time; at worst: every run goes to the last epoch, at the
    slowest pace seen. To announce before the launch."""
    directory = ROOT / cfg_all["evaluation"]["scores_dir"]
    retained = json.loads((directory / "gat" / "selection.json").read_text(encoding="utf-8"))["retained_model"]
    runs = json.loads((directory / f"{retained}.json").read_text(encoding="utf-8"))["runs"].values()
    trainings = sum(cfg_all["controls"]["gat"].values())
    expected = trainings * float(np.mean([run["seconds"] for run in runs]))
    worst = trainings * cfg_all["gat"]["max_epochs"] * max(run["seconds"] / run["epochs_run"] for run in runs)
    return {"trainings": trainings, "expected_hours": expected / 3600, "max_hours": worst / 3600}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--estimate", action="store_true", help="only print the expected duration of the controls")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.estimate:
        found = estimate(load_config())
        print(f"{found['trainings']} entraînements du GAT retenu : {num(found['expected_hours'], 1)} heures attendues, "
              f"{num(found['max_hours'], 1)} au pire ; le MLP de contrôle et les deux rapports ajoutent moins d'une demi-heure")
        return 0
    path, conclusions = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    for conclusion in conclusions:
        print(" -", conclusion)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
