"""Evaluation of the HAN -> ``reports/08_han.md``.

Nothing is trained here. The report reads the scores saved in the common format (HAN at every depth,
its citation-only variant, the GAT of phase 7 and the graph-free models of phase 6), evaluates them
on the main set of the test split with the paired bootstrap on the citing articles, and reads what
the HAN steps wrote: search, depth selection, duration estimate, attention weights.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.data.stats import num, pct, style
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, article_draws, compare, evaluate, interval
from citation_relevance.eval.report_baselines import evaluate_model
from citation_relevance.eval.report_gat import BASELINES, fig_models, label_of, read_json
from citation_relevance.eval.scores import available_models, load_eval_sets
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.models.gat import attention_file, load_attention, model_name
from citation_relevance.models.han import CITATIONS, RELATION_KEYS, RELATIONS
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_han")

RELATION_FR = {"references": "références (P-P)", "cited_by": "cité par (P-P)", "pap": "P-A-P", "psp": "P-S-P", "ptp": "P-T-P"}
NAMES = [RELATION_KEYS[relation] for relation in RELATIONS]
CITATION_NAMES = [RELATION_KEYS[relation] for relation in CITATIONS]
METADATA_NAMES = [name for name in NAMES if name not in CITATION_NAMES]


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, han_cfg = cfg_all["evaluation"], cfg_all["han"]
    directory = ROOT / cfg["scores_dir"]
    reports = ROOT / cfg_all["paths"]["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    style()
    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    main = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    masks = {split: main[data.rows] for split, data in sets.items()}
    main_sets = {split: data.restrict(masks[split]) for split, data in sets.items()}
    test_main = main_sets["test"]
    draws = article_draws(sets["test"].n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    workers, level = cfg.get("bootstrap_workers", 1), cfg["confidence_level"]
    reference, floor, best_plain = cfg["reference_model"], cfg["floor_model"], "mlp_embeddings_11"
    selection = read_json(directory / "han" / "selection.json")
    search = read_json(directory / "han" / "search.json")
    estimate = read_json(directory / "han" / "estimate.json")
    gat_selection = read_json(directory / "gat" / "selection.json")
    retained, depth, depth_seeds = selection["retained_model"], selection["depth"], selection["seeds"]
    gat_retained = model_name(gat_selection["depth"])                     # the GAT kept for the next phases
    present = available_models(directory)
    alerts: list[str] = []
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    seed_tag = "__main_set_s" + "".join(str(s) for s in depth_seeds)

    def run(model: str, seeds: list[int] | None = None) -> dict[str, Any]:
        result = evaluate_model(directory, model, sets, draws, masks, seed_tag if seeds else "__main_set", workers, seeds)
        if result["meta"].get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        return result

    # ---- every seed of the retained models; the depth seeds of every depth and of the variant
    full = {m: run(m) for m in (retained, gat_retained, best_plain, reference, floor)}
    depths = [d for d in han_cfg["depths"] if model_name(d, "none", "han") in present]
    pp = model_name(depth, "pp", "han")
    few_names = [model_name(0), *[model_name(d, "none", "han") for d in depths], *[model_name(d) for d in depths],
                 *([pp] if pp in present else []), best_plain]
    few = {m: run(m, depth_seeds) for m in dict.fromkeys(few_names)}
    han = lambda d: few[model_name(d, "none", "han")]

    def cell(result: dict, key: str, split: str = "test", digits: int = 3) -> str:
        value = result["summary"][split][key]
        return num(value["mean"], digits) + (f" ± {num(value['std'], digits)}" if value["std"] is not None else "")

    def ci(result: dict, key: str) -> str:
        low, high = interval(result["samples"][key], level)
        return f"[{num(low, 3)} ; {num(high, 3)}]"

    def gap(a: dict, b: dict, key: str) -> tuple[str, dict]:
        c = compare(a["samples"][key], b["samples"][key], level)
        signed = lambda v: ("+" if v >= 0 else "−") + num(abs(v), 3)
        return f"{signed(c['difference'])} [{signed(c['low'])} ; {signed(c['high'])}]" + ("" if c["excludes_zero"] else " (n.s.)"), c

    keys = (MAIN, *[f"auc_pr/{k}" for k in CATEGORY_KEYS])
    prevalence = {name: float(test_main.y[test_main.subset(c)].mean()) for c, name in enumerate(CATEGORY_KEYS)}
    chance = float(np.mean(list(prevalence.values())))
    meta = lambda m: (full.get(m) or few[m])["meta"]
    runs = lambda m, seeds: [meta(m)["runs"][str(s)] for s in seeds]
    mean_of = lambda m, key, seeds: float(np.mean([r[key] for r in runs(m, seeds)]))

    # ---- alerts
    han_vs_gat, han_vs_plain, han_vs_reference = (gap(full[retained], full[m], MAIN) for m in (gat_retained, best_plain, reference))
    if han_vs_gat[1]["high"] < 0:
        alerts.append(f"Le HAN retenu est sous le GAT retenu `{gat_retained}` : {han_vs_gat[0]}.")
    if han_vs_reference[1]["high"] < 0:
        alerts.append(f"Le HAN retenu est sous la référence `{reference}` : {han_vs_reference[0]}.")
    if selection["val_mean"]["0"] >= selection["val_mean"][str(depth)]:
        alerts.append(f"Sur la validation, la profondeur 0 ({num(selection['val_mean']['0'], 4)}) fait au moins aussi bien que la "
                      f"profondeur retenue ({num(selection['val_mean'][str(depth)], 4)}) : le passage de messages n'apporte rien.")
    for d in depths:
        tried = [size for info in meta(model_name(d, "none", "han"))["runs"].values() for size in info.get("batch_sizes_out_of_memory", [])]
        if tried:
            alerts.append(f"Profondeur {d} : mémoire GPU dépassée avec un lot de {max(tried)} ; lot réduit pour au moins une graine.")
    metadata_gain = {key: gap(han(depth), few[pp], key) for key in keys} if pp in few else None
    pp_gat_gap = {key: gap(few[pp], few[model_name(depth)], key) for key in keys} if pp in few else None
    if metadata_gain is not None and not metadata_gain[MAIN][1]["excludes_zero"]:
        alerts.append(f"L'apport des métadonnées n'est pas significatif sur la métrique principale : {metadata_gain[MAIN][0]}.")
    elif metadata_gain is not None and metadata_gain[MAIN][1]["high"] < 0:
        alerts.append(f"Les métadonnées dégradent le modèle : HAN complet − « P-P seul » = {metadata_gain[MAIN][0]}.")

    figure = fig_models({**few, **full}, [*[model_name(d, "none", "han") for d in depths if model_name(d, "none", "han") != retained],
                                         *([pp] if pp in few else []), retained, gat_retained, best_plain, reference, floor],
                        retained, chance, reports / "figures", title="HAN, GAT et modèles sans graphe : métrique principale",
                        name="08_main_metric.png", legend="HAN retenu")

    # ---- semantic attention: the weights applied (per mini-batch) and the per-node diagnostic by category
    def applied(model: str, split: str) -> dict[str, dict[str, list[float]]]:
        """Semantic weights really applied, per layer and relation: one value per seed."""
        out: dict[str, dict[str, list[float]]] = {}
        for info in meta(model)["runs"].values():
            for layer, weights in info["logs"][split].items():
                for name, value in weights.items():
                    out.setdefault(layer, {}).setdefault(name, []).append(value)
        return out

    mean_std = lambda values: f"{num(np.mean(values), 3)} ± {num(np.std(values), 3)}"
    semantic_lines: list[str] = []
    for model, names in ((retained, NAMES), *(((pp, CITATION_NAMES),) if pp in few else ())):
        weights = applied(model, "test")
        semantic_lines += [f"Poids appliqués par `{model}` sur le test (moyenne des mini-lots ; moyenne ± écart-type entre graines) :", "",
                           "| Couche | " + " | ".join(RELATION_FR[name] for name in names) + " |", "|---|" + "---|" * len(names),
                           *[row(layer.replace("layer_", "couche "), [mean_std(by_name[name]) for name in names])
                             for layer, by_name in weights.items()], ""]
    attention = load_attention(attention_file(cfg_all, retained), sets["test"].rows, "test")
    per_node = {column: np.mean([values[column] for values in attention.values()], axis=0)[masks["test"]]
                for column in [f"{end}_{name}" for end in ("citing", "cited") for name in NAMES]}
    y, category = test_main.y, test_main.category
    diagnostic_rows = []
    for c, name in enumerate(CATEGORY_KEYS):
        for value, label in ((0, "vraies références"), (1, "négatifs")):
            for end, end_fr in (("citing", "citant"), ("cited", "cité")):
                part = (category == c) & (y == value)
                diagnostic_rows.append(row(name, [label, end_fr, *[num(float(per_node[f"{end}_{rel}"][part].mean()), 3) for rel in NAMES],
                                                  num(float(sum(per_node[f"{end}_{rel}"][part].mean() for rel in METADATA_NAMES)), 3)]))
    last_layer = applied(retained, "test")[f"layer_{depth}"]
    metadata_weight = float(sum(np.mean(last_layer[name]) for name in METADATA_NAMES))

    # ---- attention between neighbours on the relation "references"
    def detectors(model: str, split: str) -> dict[str, list[dict]] | None:
        try:
            weights = load_attention(attention_file(cfg_all, model), sets[split].rows, split)
        except (ValueError, FileNotFoundError):
            return None
        scaled = [(v["share"] * v["n_references"])[masks[split]] for seed, v in sorted(weights.items()) if seed in depth_seeds]
        if not scaled:
            return None
        return {"élevée ⇒ non pertinente": [evaluate(values, main_sets[split]) for values in scaled],
                "faible ⇒ non pertinente": [evaluate(-values, main_sets[split]) for values in scaled]}

    attention_rows = []
    for model in dict.fromkeys([retained, *([pp] if pp in few else []), gat_retained]):
        for split, split_fr in (("val", "validation"), ("test", "test")):
            found = detectors(model, split)
            for direction, values in (found or {}).items():
                attention_rows.append(row(label_of(model), [split_fr, direction,
                                          *[mean_std([v[f"auc_roc/{k}"] for v in values]) for k in CATEGORY_KEYS],
                                          *[mean_std([v[f"auc_pr/{k}"] for v in values]) for k in CATEGORY_KEYS]]))

    # ---- search and durations
    states = [t["state"] for t in search["trials"]]
    hp_text = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in search["best_params"].items())
    han_models = list(dict.fromkeys([*[model_name(d, "none", "han") for d in depths], *([pp] if pp in few else []), retained]))
    consumed = (search["seconds"] + sum(r["seconds"] for m in han_models for r in meta(m)["runs"].values())) / 3600
    announced = estimate["hours"].get(str(search["best_params"]["hidden"])) if estimate else None

    lines = [
        "# Phase 8 — HAN",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_han` le {now()}, à partir des scores de `{cfg['scores_dir']}/`. "
         "Aucun modèle n'est réentraîné pour produire ce rapport."),
        "",
        "## Alertes",
        "",
        *([f"- **{a}**" for a in alerts] or ["- Aucune."]),
        "",
        "## Modèle et protocole",
        "",
        ("- **Encodeur** : embeddings SPECTER2 normalisés, projetés à la taille cachée (comme le GAT) ; une couche `HANConv` "
         "par saut, avec connexion résiduelle, sur les articles reliés par cinq relations : P-P en deux relations "
         "(« références » : un article reçoit de ses références ; « cité par » : il reçoit des articles qui le citent), "
         "P-A-P, P-S-P et P-T-P (plafonnés à 20 voisins en phase 5)."),
        "- **Classifieur d'arête** : le même que le GAT, sur [h_citant, h_cité, |différence|, produit, onze caractéristiques].",
        (f"- **Profondeur 0** : `{selection['depth_zero_model']}` de la phase 7 (même projection, même classifieur, aucun "
         "passage de messages), réutilisé comme point de comparaison ; il a les hyperparamètres du GAT."),
        ("- **« P-P seul »** : le même HAN privé de P-A-P, P-S-P et P-T-P. Apport des métadonnées = HAN complet − « P-P seul »."),
        ("- **Visibilité** : passage de messages sur la vue du split, méta-chemins compris. **Mini-lots** : toutes les "
         "références sortantes des deux extrémités ; citations entrantes et méta-chemins échantillonnés."),
        ("- **Ensemble principal** : supervision sur le train de l'ensemble principal, arrêt anticipé et sélection sur sa "
         "validation, métriques sur son test ; chaque modèle attribue un score à toutes les arêtes de val et de test."),
        (f"- **Évaluation** : classe à détecter = référence non pertinente ; métrique principale = moyenne des trois AUC-PR ; "
         f"bootstrap apparié sur les articles citants, {cfg['bootstrap_draws']} tirages, intervalles à {pct(level, 0)}. "
         f"Niveau du hasard : {num(chance, 3)} (" + ", ".join(f"`{k}` {num(v, 3)}" for k, v in prevalence.items()) + ")."),
        "",
        "## Résultats sur le test, ensemble principal",
        "",
        f"HAN retenu : **`{retained}`** ({label_of(retained)}), {len(full[retained]['seeds'])} graines.",
        "",
        "| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|",
        *[row(("**" + label_of(m) + "**") if m == retained else label_of(m),
              [str(len(full[m]["seeds"])), f"**{cell(full[m], MAIN)}**", ci(full[m], MAIN),
               *[f"{cell(full[m], f'auc_pr/{k}')} {ci(full[m], f'auc_pr/{k}')}" for k in CATEGORY_KEYS]])
          for m in (retained, gat_retained, best_plain, reference, floor)],
        row("Hasard", ["", num(chance, 3), "", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]]),
        "",
        f"![HAN, GAT et modèles sans graphe](figures/{figure})",
        "",
        *[line for metric, title in (("auc_roc", "AUC-ROC"), ("f1", "F1 au seuil choisi sur la validation"),
                                     ("precision_at_k", "Précision parmi les k références les plus suspectes de chaque article"))
          for line in (f"### {title}", "", "| Modèle | facile | dur | tres_dur | Moyenne |", "|---|---|---|---|---|",
                       *[row(label_of(m), [cell(full[m], f"{metric}/{k}") for k in (*CATEGORY_KEYS, "mean")])
                         for m in (retained, gat_retained, best_plain, reference, floor)], "")],
        "## Écarts du HAN, bootstrap apparié",
        "",
        "Écart = HAN retenu − modèle comparé, sur les mêmes tirages ; « n.s. » : l'intervalle contient zéro.",
        "",
        "| HAN retenu moins | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|",
        *[row(label_of(m), [gap(full[retained], full[m], key)[0] for key in keys]) for m in (gat_retained, best_plain, reference, floor)],
        "",
        "## Ablation des profondeurs",
        "",
        (f"Configuration retenue par la recherche, graines {depth_seeds} pour chaque profondeur. Même règle que pour le GAT, "
         "sur la validation seule : meilleure moyenne ; à écart inférieur à l'écart-type entre graines, la plus faible. "
         f"**Profondeur retenue : {depth}** (meilleure moyenne en validation : profondeur {selection['best_mean_depth']} ; "
         f"tolérance {num(selection['tolerance'], 4)})."),
        "",
        ("| Profondeur | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
         "| AUC-PR dur | AUC-PR tres_dur | GAT à la même profondeur, test | HAN − GAT à la même profondeur |"),
        "|---|---|---|---|---|---|---|---|---|",
        row(f"0 (`{model_name(0)}`)", [cell(few[model_name(0)], MAIN, "val", 4), f"**{cell(few[model_name(0)], MAIN)}**",
                                       ci(few[model_name(0)], MAIN), *[cell(few[model_name(0)], f"auc_pr/{k}") for k in CATEGORY_KEYS],
                                       "", ""]),
        *[row(f"{d}" + (" (retenue)" if d == depth else ""),
              [cell(han(d), MAIN, "val", 4), f"**{cell(han(d), MAIN)}**", ci(han(d), MAIN),
               *[cell(han(d), f"auc_pr/{k}") for k in CATEGORY_KEYS], cell(few[model_name(d)], MAIN),
               gap(han(d), few[model_name(d)], MAIN)[0]]) for d in depths],
        "",
        "**Apport du graphe** : profondeur retenue − profondeur 0, mêmes graines, bootstrap apparié.",
        "",
        "| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|",
        row(f"HAN, profondeur {depth} − profondeur 0", [gap(han(depth), few[model_name(0)], key)[0] for key in keys]),
        "",
        "Coût par profondeur (moyenne des graines) :",
        "",
        ("| Profondeur | Lot | Nœuds par mini-lot | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue "
         "| Durée d'un entraînement | Pic de mémoire GPU |"),
        "|---|---|---|---|---|---|---|---|",
        *[row(str(d), [str(int(mean_of(m, "batch_size", depth_seeds))), str(round(mean_of(m, "nodes_per_batch", depth_seeds))),
                       str(round(mean_of(m, "message_edges_per_batch", depth_seeds))),
                       f"{num(mean_of(m, 'epoch_seconds', depth_seeds), 0)} s", num(mean_of(m, "best_epoch", depth_seeds), 1),
                       f"{num(mean_of(m, 'seconds', depth_seeds) / 60, 1)} min",
                       f"{num(mean_of(m, 'peak_gpu_mib', depth_seeds) / 1024, 1)} Gio"])
          for d in depths for m in [model_name(d, "none", "han")]],
        "",
    ]
    if pp in few:
        gat_same = model_name(depth)
        lines += [
            "## Variante « P-P seul » : apport des métadonnées et écart entre « P-P seul » et le GAT",
            "",
            f"À la profondeur retenue ({depth}), mêmes graines {depth_seeds}, même lot, même configuration.",
            "",
            ("| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
             "| AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Pic de mémoire GPU |"),
            "|---|---|---|---|---|---|---|---|---|---|",
            *[row(label, [cell(few[m], MAIN, "val", 4), f"**{cell(few[m], MAIN)}**", ci(few[m], MAIN),
                          *[cell(few[m], f"auc_pr/{k}") for k in CATEGORY_KEYS],
                          str(round(mean_of(m, "message_edges_per_batch", depth_seeds))),
                          f"{num(mean_of(m, 'epoch_seconds', depth_seeds), 0)} s",
                          f"{num(mean_of(m, 'peak_gpu_mib', depth_seeds) / 1024, 1)} Gio"])
              for label, m in (("HAN complet", model_name(depth, "none", "han")), ("HAN « P-P seul »", pp),
                               (f"GAT, {depth} saut{'s' if depth > 1 else ''}", gat_same))],
            "",
            "Écarts sur le test, mêmes graines, bootstrap apparié :",
            "",
            "| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
            "|---|---|---|---|---|",
            row("**Apport des métadonnées** : HAN complet − « P-P seul »", [metadata_gain[key][0] for key in keys]),
            row(f"**Écart entre « P-P seul » et le GAT** : « P-P seul » − GAT à {depth} saut{'s' if depth > 1 else ''}",
                [pp_gat_gap[key][0] for key in keys]),
            row(f"HAN complet − GAT à {depth} saut{'s' if depth > 1 else ''}",
                [gap(han(depth), few[gat_same], key)[0] for key in keys]),
            "",
            ("« P-P seul » et le GAT n'utilisent que les citations, sur les mêmes mini-lots. Leur écart réunit les "
             "différences d'architecture (deux relations avec leur propre attention et une attention sémantique, sans "
             "auto-boucle, contre une seule couche d'attention avec le sens de la citation en attribut d'arête) et celle des "
             "hyperparamètres, chaque modèle ayant ceux de sa propre recherche ; `reports/08b_han_diagnostics.md` en mesure "
             "les parts. Le troisième écart est la somme des deux premiers."),
            "",
        ]
    lines += [
        "## Attention au niveau des méta-chemins",
        "",
        ("Dans `HANConv` (PyG), le poids d'un méta-chemin est calculé **une fois par mini-lot** : les scores sont moyennés "
         "sur tous les nœuds du lot avant le softmax. Tous les nœuds d'un mini-lot combinent donc leurs méta-chemins avec "
         "les mêmes poids."),
        "",
        *semantic_lines,
        ("**Par catégorie.** Diagnostic par nœud : le poids que la dernière couche donnerait à chaque méta-chemin pour "
         "chacune des deux extrémités d'une arête, avec la même formule mais sans la moyenne sur le lot. Ce n'est pas le "
         f"poids appliqué. Test de l'ensemble principal, `{retained}`, moyenne des graines :"),
        "",
        "| Catégorie | Arêtes | Extrémité | " + " | ".join(RELATION_FR[name] for name in NAMES) + " | Somme des métadonnées |",
        "|---|---|---|" + "---|" * (len(NAMES) + 1),
        *diagnostic_rows,
        "",
        ((f"**Poids et contribution.** À la dernière couche, les trois méta-chemins de métadonnées reçoivent ensemble un poids "
          f"de {num(metadata_weight, 3)} sur le test. L'apport mesuré des métadonnées (HAN complet − « P-P seul ») est de "
          f"{metadata_gain[MAIN][0]} sur la métrique principale. Un poids élevé ne prouve pas une contribution : seul "
          "l'écart mesuré par la variante le dit.") if metadata_gain is not None else
         f"À la dernière couche, les trois méta-chemins de métadonnées reçoivent ensemble un poids de {num(metadata_weight, 3)}."),
        "",
        "## Attention entre voisins sur la relation « références »",
        "",
        ("Poids que l'article citant accorde à chacune de ses références à la dernière couche (moyenne des têtes). Dans le "
         "HAN, l'attention de cette relation ne porte que sur les références de l'article : les poids somment à 1 sur sa "
         "liste, et l'attention relative vaut le poids multiplié par le nombre de références (1 = attention uniforme). "
         "Cette attention a la même forme que celle du GAT d'origine (un terme du nœud qui regarde, un terme du voisin) : "
         "elle est statique au sens de Brody, Alon et Yahav (2022). Le poids seul comme détecteur, dans les deux sens "
         f"(ensemble principal, graines {depth_seeds} ; moyenne ± écart-type entre graines) :"),
        "",
        ("| Modèle | Split | Attention | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur "
         "| AUC-PR tres_dur |"),
        "|---|---|---|---|---|---|---|---|---|",
        *attention_rows,
        "",
        (f"`{gat_retained}` n'a d'attention que sur le test (entraîné avant qu'elle soit enregistrée sur la validation). "
         f"Pour comparaison, le score du HAN retenu donne une AUC-ROC de "
         + " / ".join(cell(full[retained], f"auc_roc/{k}") for k in CATEGORY_KEYS) + "."),
        "",
        "## Recherche d'hyperparamètres",
        "",
        (f"- {search['hops']} saut, validation seule (le test n'est pas chargé), une graine, entraînement raccourci : "
         f"{pct(search['train_fraction'], 0)} du train de l'ensemble principal, {search['max_epochs']} époques au plus, "
         f"patience {search['patience']}, abandon des essais sous la médiane."),
        ("- Espace : celui du GAT, sauf la taille cachée, limitée à 64 : avec 128, le HAN à 3 sauts ne tient sous le plafond "
         "de mémoire avec aucune taille de lot (mesure préalable)."),
        (f"- **Consommé : {search['trials_run']} essais sur {search['trials_budget']} en {num(search['seconds'] / 60, 1)} minutes** "
         f"({states.count('complete')} menés au bout, {states.count('pruned')} abandonnés, {states.count('out_of_memory')} hors "
         "mémoire)."),
        f"- Configuration retenue : {hp_text} ; métrique principale en validation {num(search['best_val_main_metric'], 4)}.",
        "",
        "## Durées et mémoire",
        "",
        ((f"Durée de toute la phase annoncée avant le lancement : {num(announced['expected']['total_hours'], 1)} heures "
          f"attendues, {num(announced['max']['total_hours'], 1)} au pire. **Consommé : {num(consumed, 1)} heures** de calcul "
          "sur le GPU (recherche et entraînements).") if announced else f"Consommé : {num(consumed, 1)} heures de calcul sur le GPU."),
        "",
        "| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |",
        "|---|---|---|---|---|---|",
        *[row(label_of(m), [str(len(meta(m)["runs"])), f"{num(sum(r['seconds'] for r in meta(m)['runs'].values()) / 60, 1)} min",
                            f"{num(np.mean([r['epoch_seconds'] for r in meta(m)['runs'].values()]), 0)} s",
                            f"{num(max(r['peak_gpu_mib'] for r in meta(m)['runs'].values()) / 1024, 1)} Gio",
                            "/".join(str(b) for b in sorted({r['batch_size'] for r in meta(m)['runs'].values()}, reverse=True))])
          for m in han_models],
        "",
        (f"Plafond de mémoire GPU : {cfg_all['graph']['loader']['gpu_memory_cap_gib']} Gio (toute la carte), vérifiés libres "
         "avant chaque étape. Les embeddings de tous les articles restent sur le GPU (1,3 Gio) et sont compris dans les pics."),
        "",
    ]
    path = reports / "08_han.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_json_atomic(directory / "han" / "report_summary.json", {
        "generated": now(), "retained_model": retained, "depth": depth, "chance_auc_pr": prevalence,
        "models": {m: {"seeds": r["seeds"], "test": r["summary"]["test"], "val": r["summary"]["val"],
                       "interval_main": interval(r["samples"][MAIN], level)} for m, r in full.items()},
        "depth_seeds": depth_seeds,
        "ablation": {m: {"test": r["summary"]["test"], "val": r["summary"]["val"],
                         "interval_main": interval(r["samples"][MAIN], level)} for m, r in few.items()},
        "gap_to_gat": han_vs_gat[1], "gap_to_best_graph_free": han_vs_plain[1], "gap_to_reference": han_vs_reference[1],
        "metadata_gain": {key: value[1] for key, value in metadata_gain.items()} if metadata_gain else None,
        "pp_minus_gat": {key: value[1] for key, value in pp_gat_gap.items()} if pp_gat_gap else None,
        "metadata_semantic_weight_last_layer": metadata_weight, "hours_consumed": consumed, "alerts": alerts,
        "baselines": list(BASELINES)})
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
