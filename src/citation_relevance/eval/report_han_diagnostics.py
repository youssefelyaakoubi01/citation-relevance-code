"""Diagnostics of the HAN -> ``reports/08b_han_diagnostics.md``.

Nothing is trained here. The report reads the scores saved in the common format and what the diagnostic steps of
``models.han`` wrote (``han/diagnostics.json``: empty relations, thresholds, decisions), and explains the gap between
the citation-only HAN and the GAT of the same depth: what the self-loops bring, what the hyper-parameters bring,
the second architecture test when it ran, the depth 0 with the hyper-parameters of the HAN, and the metapath
neighbours chosen by embedding similarity. Gaps are paired bootstraps on the citing articles of the test split;
every decision was taken on the validation split.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.data.stats import num, pct
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, article_draws, compare, interval
from citation_relevance.eval.report_baselines import evaluate_model
from citation_relevance.eval.report_gat import read_json
from citation_relevance.eval.scores import available_models, load_eval_sets
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.graph.build import METAPATH_FR
from citation_relevance.models.gat import model_name
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_han_diagnostics")

RELATION_FR = {"references": "références (P-P)", "cited_by": "cité par (P-P)", "pap": "P-A-P", "psp": "P-S-P", "ptp": "P-T-P"}
HP_FR = {"lr": "pas", "weight_decay": "régularisation", "classifier_width": "classifieur"}
DIFFERENCES = [
    ("1", "**Auto-boucles**", "`GATConv(add_self_loops=True)` : le nœud est l'un de ses propres voisins",
     ("aucune : le vecteur du nœud n'entre pas dans l'agrégation (son terme d'attention est le même pour tous ses voisins "
      "et s'annule presque dans le softmax) ; il n'est gardé que par la connexion résiduelle externe")),
    ("2", "**Sens des citations**",
     ("un seul softmax sur références, citants et le nœud lui-même ; le sens est un attribut d'arête qui ne modifie que "
      "le logit (un décalage par tête et par sens)"),
     "deux relations, chacune avec ses vecteurs d'attention et son propre softmax"),
    ("3", "**Agrégation entre relations**", "aucune",
     ("attention sémantique : un poids par relation pour tout le mini-lot, le même pour tous les nœuds et toutes les "
      "têtes (comme dans l'article, éq. 7)")),
    ("4", "**Résiduelle et activation**", "`h + ELU(sortie)` : mise à jour de signe quelconque",
     "ReLU dans `HANConv`, par relation, avant le mélange : mise à jour toujours positive ou nulle"),
    ("5", "**Normalisation**", "aucune couche de normalisation ; biais après l'agrégation",
     "aucune couche de normalisation ; biais dans la projection seulement"),
]


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, han_cfg = cfg_all["evaluation"], cfg_all["han"]
    directory = ROOT / cfg["scores_dir"]
    reports = ROOT / cfg_all["paths"]["reports"]
    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    main = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    masks = {split: main[data.rows] for split, data in sets.items()}
    draws = article_draws(sets["test"].n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    workers, level = cfg.get("bootstrap_workers", 1), cfg["confidence_level"]
    selection = read_json(directory / "han" / "selection.json")
    done = read_json(directory / "han" / "diagnostics.json")
    hp_han = read_json(directory / "han" / "search.json")["best_params"]
    hp_gat = read_json(directory / "gat" / "search.json")["best_params"]
    depth, seeds, retained = selection["depth"], selection["seeds"], selection["retained_model"]
    first = done["nearest"]["hops"]
    present = available_models(directory)
    seed_tag = "__main_set_s" + "".join(str(s) for s in seeds)
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    plural = lambda d: f"{d} saut{'s' if d > 1 else ''}"

    han = lambda hops, extra="none": model_name(hops, extra, "han")
    pp, loops, gathp, joint, gat = han(depth, "pp"), han(depth, "pp_loops"), han(depth, "pp_gathp"), han(depth, "pp_joint"), model_name(depth)
    pp1, nearest1, nearest2, gat1 = han(first, "pp"), han(first, "nearest"), han(depth, "nearest"), model_name(first)
    labels = {
        pp: "HAN « P-P seul »", loops: "A. « P-P seul » + auto-boucles", gathp: "H. « P-P seul », hyperparamètres du GAT",
        joint: "B. « P-P seul » + auto-boucles + softmax commun", gat: f"GAT, {plural(depth)}",
        model_name(0): "Profondeur 0, hyperparamètres du GAT (`gat_0`)", han(0): "Profondeur 0, hyperparamètres du HAN (`han_0`)",
        han(first): f"HAN complet, {plural(first)}", han(depth): f"HAN complet, {plural(depth)}", pp1: f"HAN « P-P seul », {plural(first)}",
        nearest1: f"HAN complet, voisins les plus proches, {plural(first)}", nearest2: f"HAN complet, voisins les plus proches, {plural(depth)}",
        gat1: f"GAT, {plural(first)}",
    }
    wanted = [model_name(0), han(0), gat1, gat, han(first), han(depth), pp1, pp, loops, gathp, joint, nearest1, nearest2]
    missing = [m for m in (han(0), pp1, loops, gathp, nearest1) if m not in present]
    if missing:
        raise SystemExit(f"modèles absents : {missing} ; lancer `make han-diag-bg` d'abord")

    def run(model: str) -> dict[str, Any]:
        result = evaluate_model(directory, model, sets, draws, masks, seed_tag, workers, seeds)
        if result["meta"].get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        if result["seeds"] != seeds:
            raise SystemExit(f"{model} : graines {result['seeds']} au lieu de {seeds}")
        return result

    res = {m: run(m) for m in dict.fromkeys(wanted) if m in present}
    keys = (MAIN, *[f"auc_pr/{k}" for k in CATEGORY_KEYS])
    signed = lambda v, digits=3: ("+" if v >= 0 else "−") + num(abs(v), digits)

    def cell(model: str, key: str, split: str = "test", digits: int = 3) -> str:
        value = res[model]["summary"][split][key]
        return f"{num(value['mean'], digits)} ± {num(value['std'], digits)}"

    def ci(model: str, key: str = MAIN) -> str:
        low, high = interval(res[model]["samples"][key], level)
        return f"[{num(low, 3)} ; {num(high, 3)}]"

    def gap(a: str, b: str, key: str = MAIN) -> tuple[str, dict]:
        c = compare(res[a]["samples"][key], res[b]["samples"][key], level)
        return f"{signed(c['difference'])} [{signed(c['low'])} ; {signed(c['high'])}]" + ("" if c["excludes_zero"] else " (n.s.)"), c

    def gap_row(label: str, a: str, b: str) -> str:
        return row(label, [gap(a, b, key)[0] for key in keys])

    val = lambda model: res[model]["summary"]["val"][MAIN]["mean"]
    runs = lambda model: [res[model]["meta"]["runs"][str(s)] for s in seeds]
    mean_of = lambda model, key: float(np.mean([r[key] for r in runs(model)]))
    hp_of = lambda model: res[model]["meta"]["hyperparameters"]
    hp_text = lambda hp: ", ".join(f"{HP_FR[k]} {num(hp[k], 5) if k == 'lr' else f'{hp[k]:g}'}" for k in HP_FR)
    hp_name = lambda model: "GAT" if hp_of(model) == hp_gat else "HAN" if hp_of(model) == hp_han else "autres"

    def share(variant: str) -> dict[str, Any]:
        """Part of the gap between the citation-only HAN and the GAT that a variant closes: on validation (means),
        and on the test split with the interval of the ratio over the bootstrap draws."""
        closed = res[variant]["samples"][MAIN] - res[pp]["samples"][MAIN]
        whole = res[gat]["samples"][MAIN] - res[pp]["samples"][MAIN]
        low, high = interval(closed / whole, level)
        return {"val": (val(variant) - val(pp)) / (val(gat) - val(pp)), "test": float(closed.mean() / whole.mean()),
                "test_low": low, "test_high": high}

    def variant_rows(models: list[str]) -> list[str]:
        return [row(labels[m], [hp_name(m), cell(m, MAIN, "val", 4), f"**{cell(m, MAIN)}**", ci(m),
                                *[cell(m, f"auc_pr/{k}") for k in CATEGORY_KEYS],
                                str(round(mean_of(m, "message_edges_per_batch"))), f"{num(mean_of(m, 'epoch_seconds'), 1)} s",
                                num(mean_of(m, "best_epoch"), 1), f"{num(sum(r['seconds'] for r in runs(m)) / 60, 1)} min",
                                f"{num(max(r['peak_gpu_mib'] for r in runs(m)) / 1024, 1)} Gio"]) for m in models]

    variant_head = [("| Modèle | Hyperparamètres | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % "
                     "| AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque "
                     "| Époque retenue | Durée des entraînements | Pic de mémoire GPU |"), "|" + "---|" * 13]
    gap_head = ["| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |", "|---|---|---|---|---|"]

    # ---- the gap between the citation-only HAN and the GAT, and what closes it
    tested = [m for m in (loops, gathp, joint) if m in res]
    entry = {loops: done["loops"], gathp: done["gat_hp"], **({joint: done["second"]} if joint in res else {})}
    shares = {m: share(m) for m in tested}
    threshold = done["loops"]["threshold"]
    whole_gap = gap(pp, gat)
    second = done["second"]
    for m in tested:                       # the decisions written by the steps must be those of the saved scores
        assert abs(entry[m]["val_mean"] - val(m)) < 1e-9 and entry[m]["reached"] == (val(m) >= entry[m]["threshold"]), m
    hp_share = shares[gathp]
    conclusions = [
        (f"Écart entre « P-P seul » et le GAT à {plural(depth)} : {whole_gap[0]} sur le test ; "
         f"{signed(val(pp) - val(gat), 4)} en validation ({num(val(pp), 4)} contre {num(val(gat), 4)}). "
         f"Seuil de la moitié de l'écart, en validation : {num(threshold, 4)}."),
        (f"**A, auto-boucles** : validation {num(val(loops), 4)}, seuil {'atteint' if entry[loops]['reached'] else 'non atteint'}"
         + ("" if entry[loops]["reached"] else
            f" (manqué de {num(threshold - val(loops), 4)}, pour un écart-type entre graines de "
            f"{num(res[loops]['summary']['val'][MAIN]['std'], 4)} ; la règle fixée d'avance est appliquée telle quelle)")
         + (f" ; {pct(shares[loops]['val'], 0)} de l'écart comblé en validation, {pct(shares[loops]['test'], 0)} sur le test "
            f"[{pct(shares[loops]['test_low'], 0)} ; {pct(shares[loops]['test_high'], 0)}] ; A − « P-P seul » : "
            f"{gap(loops, pp)[0]}.")),
        (f"**H, hyperparamètres du GAT** : validation {num(val(gathp), 4)}, seuil "
         f"{'atteint' if entry[gathp]['reached'] else 'non atteint'} ; **part de l'écart due aux hyperparamètres : "
         f"{pct(hp_share['test'], 0)} sur le test [{pct(hp_share['test_low'], 0)} ; {pct(hp_share['test_high'], 0)}], "
         f"{pct(hp_share['val'], 0)} en validation** ; H − « P-P seul » : {gap(gathp, pp)[0]} ; H − GAT : {gap(gathp, gat)[0]}."),
        ((f"**B, softmax commun** : lancé, ni A ni H n'ayant atteint le seuil ; validation {num(val(joint), 4)}, seuil "
          f"{'atteint' if entry[joint]['reached'] else 'non atteint'} ; {pct(shares[joint]['val'], 0)} de l'écart comblé en "
          f"validation, {pct(shares[joint]['test'], 0)} sur le test "
          f"[{pct(shares[joint]['test_low'], 0)} ; {pct(shares[joint]['test_high'], 0)}] ; B − GAT : {gap(joint, gat)[0]}. Aucun autre test "
          "d'architecture n'a été fait ensuite.") if second["run"] else
         ("**B, softmax commun** : non lancé, la règle ne le demandait pas (seuil atteint par "
          + " et ".join(name for name, key in (("A", "loops"), ("H", "gat_hp")) if second["reached_before"][key]) + ").")),
        (f"**Profondeur 0** : `han_0` − `gat_0` = {gap(han(0), model_name(0))[0]} ; apport du graphe du HAN retenu recalculé "
         f"sur `han_0` : {gap(han(depth), han(0))[0]} (contre {gap(han(depth), model_name(0))[0]} sur `gat_0`)."),
        (f"**Voisins les plus proches, {plural(first)}** : validation {num(val(nearest1), 4)} contre {num(val(han(first)), 4)} pour "
         f"`{han(first)}` (écart {signed(done['nearest']['difference'], 4)}, tolérance entre graines "
         f"{num(done['nearest']['tolerance'], 4)}) : "
         + (f"profondeur {depth} lancée." if done["nearest"]["go_deeper"] else f"pas de suite à {plural(depth)}.")
         + f" Sur le test : {gap(nearest1, han(first))[0]}."),
        f"`{retained}` reste le HAN de référence : aucune de ces variantes ne le remplace.",
    ]

    # ---- empty relations, train against validation
    empty = done["empty_relations"]
    empty_rows = [row(label, [fmt(empty["train"][key]), fmt(empty["val"][key]), delta(empty["val"][key] - empty["train"][key])])
                  for label, key, fmt, delta in (
                      ("Arêtes de l'ensemble principal", "edges", lambda v: str(v), lambda d: ""),
                      ("Citants sans aucun citant visible (relation « cité par » vide)", "citing_without_citer",
                       lambda v: pct(v, 1), lambda d: f"{signed(100 * d, 1)} points"),
                      ("Citants avec un seul citant visible", "citing_with_one_citer", lambda v: pct(v, 1),
                       lambda d: f"{signed(100 * d, 1)} points"),
                      ("Citants sans aucune référence visible", "citing_without_reference", lambda v: pct(v, 1),
                       lambda d: f"{signed(100 * d, 1)} points"),
                      ("Cités sans aucune référence visible (relation « références » vide)", "cited_without_reference",
                       lambda v: pct(v, 1), lambda d: f"{signed(100 * d, 1)} points"),
                      ("Cités sans aucun citant visible", "cited_without_citer", lambda v: pct(v, 1),
                       lambda d: f"{signed(100 * d, 1)} points"),
                      ("Références visibles du citant, médiane", "median_references_of_citing", lambda v: num(v, 0), lambda d: ""),
                      ("Citants visibles du cité, médiane", "median_citers_of_cited", lambda v: num(v, 0), lambda d: ""))]

    # ---- nearest neighbours: files, semantic weights
    built = done["nearest_metapaths"]
    nearest_rows = [row(view, [METAPATH_FR[name], str(values["edges_random"]), str(values["edges"]),
                               num(values["mean_cosine_random"], 3), num(values["mean_cosine"], 3)])
                    for view, by_name in built["views"].items() for name, values in by_name.items()]

    def applied(model: str, split: str = "val") -> dict[str, list[float]]:
        """Semantic weights applied at the last layer, per relation: one value per seed."""
        out: dict[str, list[float]] = {}
        for info in runs(model):
            last = list(info["logs"][split].values())[-1]
            for name, value in last.items():
                out.setdefault(name, []).append(value)
        return out

    one_hop = [m for m in (han(first), pp1, nearest1, gat1) if m in res]
    weight_rows = [row(labels[m], [f"{num(np.mean(w[name]), 3)} ± {num(np.std(w[name]), 3)}" if name in w else "" for name in RELATION_FR])
                   for m in (han(first), nearest1, *([nearest2] if nearest2 in res else [])) for w in [applied(m)]]

    # ---- durations
    new_models = [m for m in (han(0), loops, gathp, joint, pp1, nearest1, nearest2) if m in res]
    consumed = (sum(r["seconds"] for m in new_models for r in runs(m)) + built["step_seconds"]) / 3600
    announced = han_cfg["diagnostics"]["announced_hours"]

    lines = [
        "# Phase 8b — diagnostics du HAN",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_han_diagnostics` le {now()}, à partir des scores de "
         f"`{cfg['scores_dir']}/` et de `han/diagnostics.json`. Aucun modèle n'est réentraîné pour produire ce rapport."),
        "",
        (f"Objet : expliquer l'écart entre le HAN « P-P seul » et le GAT à {plural(depth)}, mesuré en phase 8 sur les mêmes "
         f"citations. Graines {seeds} pour tous les modèles ; lot de {han_cfg['batch_size']} ; ensemble principal ; écarts par "
         f"bootstrap apparié sur les articles citants du test ({cfg['bootstrap_draws']} tirages, intervalles à {pct(level, 0)}, "
         "« n.s. » : l'intervalle contient zéro). **Toutes les décisions ont été prises sur la validation**, avec des règles "
         "fixées avant le lancement."),
        "",
        "## Conclusions",
        "",
        *[f"- {c}" for c in conclusions],
        "",
        "## Différences entre le GAT et le HAN « P-P seul » dans le code",
        "",
        ("Identique des deux côtés : les mini-lots (même échantillonnage, mêmes graines), la projection des embeddings, le "
         "classifieur d'arête, la boucle d'entraînement, 8 têtes concaténées, pas de dropout, attention statique, connexion "
         "résiduelle externe, même transformation du message dans les deux sens de citation."),
        "",
        "| # | Différence | GAT | HAN « P-P seul » |",
        "|---|---|---|---|",
        *[row(number, [name, in_gat, in_han]) for number, name, in_gat, in_han in DIFFERENCES],
        row("6", ["**Hyperparamètres**", f"{hp_text(hp_gat)} (recherche à {plural(read_json(directory / 'gat' / 'search.json')['hops'])})",
                  f"{hp_text(hp_han)} (recherche à {plural(read_json(directory / 'han' / 'search.json')['hops'])}, sur le HAN complet)"]),
        "",
        ("Taille cachée, nombre de têtes et dropout sont les mêmes dans les deux recherches. La ligne 6 n'est pas une "
         "différence d'architecture : l'écart mesuré en phase 8 la contient, et le contrôle H la mesure."),
        "",
        ("**Voisins par méta-chemin dans l'article d'origine.** Wang et al. (2019) incluent le nœud dans ses propres voisins : "
         "« Note that the node's neighbors includes itself » (définition 3.3), et l'attention entre voisins est calculée sur "
         "« the meta-path based neighbors of node i (include itself) » (section 4.1). `HANConv` de PyG n'ajoute pas "
         "d'auto-boucle : notre HAN s'écartait de l'article sur ce point, que la variante A corrige."),
        "",
        "## Relations vides : décalage entre l'entraînement et la validation",
        "",
        ("Sans auto-boucle, une relation qui n'apporte aucun message à un nœud rend un vecteur nul, et le poids de cette "
         "relation, fixé pour tout le mini-lot, est perdu pour ce nœud. Extrémités des arêtes de l'ensemble principal, dans "
         "la vue de leur split (structure du graphe seulement, aucun label) :"),
        "",
        "| | Entraînement | Validation | Écart |",
        "|---|---|---|---|",
        *empty_rows,
        "",
        ("Un article citant de la validation est plus récent que ceux de l'entraînement : il a rarement déjà un citant dans "
         "la vue. Le HAN voit donc en validation beaucoup plus de citants dont la relation « cité par » est vide qu'à "
         "l'entraînement ; le GAT renormalise son attention sur les voisins présents et sur le nœud lui-même."),
        "",
        "## Profondeur 0 avec les hyperparamètres du HAN",
        "",
        ("`han_0` est le même code que `gat_0` (projection et classifieur, aucun passage de messages) avec les hyperparamètres "
         "du HAN : leur écart ne vient que des hyperparamètres."),
        "",
        "| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|",
        *[row(labels[m], [cell(m, MAIN, "val", 4), f"**{cell(m, MAIN)}**", ci(m), *[cell(m, f"auc_pr/{k}") for k in CATEGORY_KEYS]])
          for m in (model_name(0), han(0))],
        "",
        *gap_head,
        gap_row("`han_0` − `gat_0`", han(0), model_name(0)),
        "",
        "**Apport du graphe du HAN**, recalculé sur `han_0` (mêmes hyperparamètres des deux côtés), à côté de l'ancien calcul sur `gat_0` :",
        "",
        *gap_head,
        *[line for m in (han(first), han(depth), pp) if m in res
          for line in (gap_row(f"{labels[m]} − `han_0`", m, han(0)), gap_row(f"{labels[m]} − `gat_0` (ancien calcul)", m, model_name(0)))],
        gap_row(f"Pour comparaison : {labels[gat]} − `gat_0`", gat, model_name(0)),
        "",
        f"## Écart entre « P-P seul » et le GAT, {plural(depth)}",
        "",
        (f"Règle : une variante comble la moitié de l'écart si sa métrique principale en validation atteint "
         f"{num(threshold, 4)} = {num(val(pp), 4)} + {num(done['loops']['gap_share'], 1)} × ({num(val(gat), 4)} − {num(val(pp), 4)}). "
         "A et H sont lancés sans condition ; B seulement si ni A ni H n'atteignent ce seuil, et rien d'autre ensuite."),
        "",
        "- **A** : une auto-boucle dans chaque relation de citation, ajoutée dans le modèle ; mêmes mini-lots que « P-P seul ».",
        "- **H** : « P-P seul » sans aucun changement d'architecture, avec les hyperparamètres du GAT ; contrôle de la ligne 6.",
        ("- **B** : A, avec un seul softmax par nœud sur les arêtes des deux relations à la place d'un softmax par relation "
         "suivi de l'attention sémantique (lignes 2 et 3)."
         + ("" if second["run"] else " Non lancé.")),
        "",
        *variant_head,
        *variant_rows([pp, *tested, gat]),
        "",
        "| Variante | Validation | Seuil | Atteint | Part de l'écart comblée, validation | Part de l'écart comblée, test | Intervalle à 95 % |",
        "|---|---|---|---|---|---|---|",
        *[row(labels[m], [num(val(m), 4), num(entry[m]["threshold"], 4), "oui" if entry[m]["reached"] else "non",
                          pct(shares[m]["val"], 0), pct(shares[m]["test"], 0),
                          f"[{pct(shares[m]['test_low'], 0)} ; {pct(shares[m]['test_high'], 0)}]"]) for m in tested],
        "",
        ("Part comblée = (variante − « P-P seul ») / (GAT − « P-P seul ») ; sur le test, l'intervalle est celui du rapport "
         "calculé sur chaque tirage du bootstrap. **La part de H est celle des hyperparamètres dans l'écart de la phase 8.**"),
        "",
        "Écarts sur le test, mêmes graines, bootstrap apparié :",
        "",
        *gap_head,
        gap_row("« P-P seul » − GAT (écart à expliquer)", pp, gat),
        *[line for m, short in ((loops, "A"), (gathp, "H"), (joint, "B")) if m in res
          for line in (gap_row(f"{short} − « P-P seul »", m, pp), gap_row(f"{short} − GAT", m, gat))],
        *([gap_row("B − A", joint, loops)] if joint in res else []),
        "",
        "## Un saut : « P-P seul » et voisins les plus proches",
        "",
        (f"`{nearest1}` est le HAN complet où les {built['cap']} voisins de "
         + " et ".join(METAPATH_FR[name] for name in built["metapaths"])
         + " sont les plus proches par similarité cosinus des embeddings SPECTER2, parmi les articles visibles à la vue, au "
         "lieu d'être tirés au hasard ; P-A-P est inchangé. Les embeddings et les liens article-revue ou article-topic ne "
         "dépendent d'aucun label."),
        "",
        "| Vue | Méta-chemin | Arêtes, tirage au hasard | Arêtes, plus proches | Cosinus moyen, hasard | Cosinus moyen, plus proches |",
        "|---|---|---|---|---|---|",
        *nearest_rows,
        "",
        *variant_head,
        *variant_rows([*one_hop, *([nearest2] if nearest2 in res else [])]),
        "",
        (f"Règle : la variante passe à {plural(depth)} si elle dépasse `{han(first)}` en validation de plus que la tolérance entre "
         f"graines (le plus grand des deux écarts-types). Écart {signed(done['nearest']['difference'], 4)}, tolérance "
         f"{num(done['nearest']['tolerance'], 4)} : **"
         + (f"{plural(depth)} lancés" if done["nearest"]["go_deeper"] else f"pas de suite à {plural(depth)}") + "**."),
        "",
        "Écarts sur le test, mêmes graines, bootstrap apparié :",
        "",
        *gap_head,
        gap_row(f"Apport des métadonnées à {plural(first)} : HAN complet − « P-P seul »", han(first), pp1),
        gap_row("Voisins les plus proches − HAN complet", nearest1, han(first)),
        gap_row("Voisins les plus proches − « P-P seul »", nearest1, pp1),
        gap_row(f"« P-P seul » − GAT, {plural(first)}", pp1, gat1),
        *([gap_row(f"Voisins les plus proches − HAN complet, {plural(depth)}", nearest2, han(depth))] if nearest2 in res else []),
        "",
        "Poids de l'attention sémantique appliqués à la dernière couche, sur la validation (moyenne des mini-lots ; moyenne ± écart-type entre graines) :",
        "",
        "| Modèle | " + " | ".join(RELATION_FR.values()) + " |",
        "|---|" + "---|" * len(RELATION_FR),
        *weight_rows,
        "",
        "## Durées et mémoire",
        "",
        (f"Durée annoncée avant le lancement : {num(announced['expected'], 1)} heure attendue, {num(announced['max'], 1)} au pire. "
         f"**Consommé : {num(consumed, 2)} heure** de calcul sur le GPU (entraînements et construction des voisins les plus "
         f"proches, {num(built['step_seconds'] / 60, 1)} min)."),
        "",
        "| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |",
        "|---|---|---|---|---|---|",
        *[row(labels[m] if f"`{m}`" in labels[m] else f"`{m}` : {labels[m]}", [str(len(seeds)), f"{num(sum(r['seconds'] for r in runs(m)) / 60, 1)} min",
                                      f"{num(mean_of(m, 'epoch_seconds'), 1)} s",
                                      f"{num(max(r['peak_gpu_mib'] for r in runs(m)) / 1024, 1)} Gio",
                                      "/".join(str(b) for b in sorted({r['batch_size'] for r in runs(m)}, reverse=True))])
          for m in new_models],
        "",
        (f"Plafond de mémoire GPU : {cfg_all['graph']['loader']['gpu_memory_cap_gib']} Gio, vérifiés libres avant chaque étape. "
         "Les embeddings de tous les articles restent sur le GPU et sont compris dans les pics."),
        "",
        "## Référence",
        "",
        ("Wang, X. et al. (2019). *Heterogeneous Graph Attention Network*. The World Wide Web Conference (WWW '19). "
         "arXiv:1903.07293."),
        "",
    ]
    path = reports / "08b_han_diagnostics.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_json_atomic(directory / "han" / "diagnostics_report_summary.json", {
        "generated": now(), "seeds": seeds, "depth": depth, "retained_model": retained, "threshold": threshold,
        "models": {m: {"val": r["summary"]["val"], "test": r["summary"]["test"], "interval_main": interval(r["samples"][MAIN], level),
                       "hyperparameters": r["meta"]["hyperparameters"]} for m, r in res.items()},
        "pp_minus_gat": {key: gap(pp, gat, key)[1] for key in keys},
        "variants": {m: {"reached": entry[m]["reached"], "share": shares[m],
                         "minus_pp": {key: gap(m, pp, key)[1] for key in keys},
                         "minus_gat": {key: gap(m, gat, key)[1] for key in keys}} for m in tested},
        "second_test": second, "depth_zero_gap": {key: gap(han(0), model_name(0), key)[1] for key in keys},
        "graph_gain_on_han_0": {m: gap(m, han(0))[1] for m in (han(first), han(depth), pp)},
        "nearest": {**done["nearest"], "test_minus_full": gap(nearest1, han(first))[1]},
        "hours_consumed": consumed, "hours_announced": announced})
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
