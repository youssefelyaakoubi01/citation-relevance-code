"""Evaluation of the GAT -> ``reports/07_gat.md``.

Nothing is trained here. The report reads the scores saved in the common format (GAT at every depth,
its variants, and the graph-free models of phase 6), evaluates them on the main set of the test
split with the paired bootstrap on the citing articles, and reads what the GAT steps wrote: search,
depth and variant selection, memory measures, attention weights.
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
import pyarrow.parquet as pq

from citation_relevance.data.extract import now, write_json_atomic
from citation_relevance.data.stats import BLUE, GRID, INK_SOFT, ORANGE, num, pct, save, style
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, article_draws, compare, evaluate, interval
from citation_relevance.eval.report_baselines import evaluate_model
from citation_relevance.eval.scores import available_models, load_eval_sets
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.models.gat import attention_file, load_attention, model_name
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_gat")

EXTRA_FR = {"none": "arêtes tirées seulement", "references": "+ liens entre références d'un même article",
            "induced": "+ toutes les citations entre les nœuds du mini-lot", "pp": "P-P seul"}
BASELINES = {"gradient_boosting_11": "Gradient boosting, 11 car. (référence)", "mlp_embeddings_11": "MLP embeddings + 11 car.",
             "mlp_cited_only": "MLP cité seul (plancher)"}


def label_of(model: str) -> str:
    if model in BASELINES:
        return BASELINES[model]
    kind, hops, *extra = model.split("_")
    kind = {"gat": "GAT", "gatv2": "GATv2", "han": "HAN"}[kind]
    name = f"{kind} sans passage de messages (0 saut)" if hops == "0" else f"{kind}, {hops} saut{'s' if hops != '1' else ''}"
    return name + (f", {EXTRA_FR[extra[0]]}" if extra else "")


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fig_models(results: dict[str, dict], models: list[str], retained: str, chance: float, out: Path,
               title: str = "GAT et modèles sans graphe : métrique principale", name: str = "07_main_metric.png",
               legend: str = "GAT retenu") -> str:
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(models) + 1.6))
    order = sorted(models, key=lambda m: results[m]["summary"]["test"][MAIN]["mean"])
    for i, model in enumerate(order):
        low, high = interval(results[model]["samples"][MAIN])
        color = ORANGE if model == retained else BLUE
        ax.plot([low, high], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([results[model]["summary"]["test"][MAIN]["mean"]], [i], s=55, color=color, zorder=3, edgecolor="white",
                   linewidth=1)
    ax.axvline(chance, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("hasard", (chance, len(order) - 0.45), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK_SOFT)
    ax.set_yticks(range(len(order)), [label_of(m) for m in order])
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel("moyenne des trois AUC-PR sur le test, ensemble principal (point : moyenne des graines ; trait : intervalle à 95 %)")
    ax.set_title(title)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=ORANGE, marker="o", linewidth=2), plt.Line2D([], [], color=BLUE, marker="o", linewidth=2)]
    ax.legend(handles, [legend, "autres modèles"], fontsize=8, loc="lower right")
    return save(fig, out / name)


def fig_attention(relative: np.ndarray, y: np.ndarray, category: np.ndarray, out: Path) -> str:
    """Attention of the citing article on a reference, relative to a uniform attention over its references."""
    fig, axes = plt.subplots(1, len(CATEGORY_KEYS), figsize=(11, 3.8), sharey=True)
    # the bulk of the values: the extreme tails are left out of the drawing (not piled up at the edges)
    low, high = float(np.quantile(relative, 0.001)), float(np.quantile(relative[y == 1], 0.99))
    bins = np.linspace(low, high, 61)
    for c, (ax, name) in enumerate(zip(axes, CATEGORY_KEYS, strict=True)):
        for value, color, label in ((0, BLUE, "vraies références"), (1, ORANGE, "négatifs injectés")):
            ax.hist(relative[(category == c) & (y == value)], bins=bins, density=True, histtype="step", linewidth=2,
                    color=color, label=label)
        ax.axvline(1, color=INK_SOFT, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(name, fontsize=10)
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("densité")
    axes[1].set_xlabel("attention relative du citant sur la référence (1 = attention uniforme sur sa liste de références)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Attention du citant sur chaque référence, test de l'ensemble principal", fontweight="bold", y=1.04)
    return save(fig, out / "07_attention.png")


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, gat_cfg = cfg_all["evaluation"], cfg_all["gat"]
    directory = ROOT / cfg["scores_dir"]
    reports = ROOT / cfg_all["paths"]["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    style()
    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    main = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    masks = {split: main[data.rows] for split, data in sets.items()}
    test, test_main = sets["test"], sets["test"].restrict(masks["test"])
    draws = article_draws(test.n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    workers, level = cfg.get("bootstrap_workers", 1), cfg["confidence_level"]
    reference, floor, best_plain = cfg["reference_model"], cfg["floor_model"], "mlp_embeddings_11"
    selection = read_json(directory / "gat" / "selection.json")
    search = read_json(directory / "gat" / "search.json")
    estimate = read_json(directory / "gat" / "estimate.json")
    retained, depth, depth_seeds = selection["retained_model"], selection["depth"], selection["seeds"]
    variant = selection.get("variant")
    present = available_models(directory)
    alerts: list[str] = []
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    seed_tag = "__main_set_s" + "".join(str(s) for s in depth_seeds)

    def run(model: str, seeds: list[int] | None = None) -> dict[str, Any]:
        result = evaluate_model(directory, model, sets, draws, masks, seed_tag if seeds else "__main_set", workers, seeds)
        if result["meta"].get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        return result

    # ---- every seed of the retained model and of the graph-free models; the first seeds of every depth and variant
    full = {m: run(m) for m in (retained, reference, best_plain, floor)}
    depths = [d for d in gat_cfg["depths"] if model_name(d) in present]
    variants = [m for extra in ("references", "induced") for m in [model_name(depth, extra)] if m in present]
    few = {m: run(m, depth_seeds) for m in [*[model_name(d) for d in depths], *variants]}
    few[best_plain] = run(best_plain, depth_seeds)
    v2 = read_json(directory / "gat" / "gatv2.json")
    retained_extra = (variant or {}).get("retained_extra", "none")
    pairs_v2 = [(model_name(h, e), model_name(h, e, "gatv2")) for h, e in ((v2["hops"], "none"), (depth, retained_extra))
                if model_name(h, e, "gatv2") in present] if v2 else []
    pairs_v2 = list(dict.fromkeys(pairs_v2))
    for old, new in pairs_v2:
        few[new] = run(new, depth_seeds)
        few.setdefault(old, run(old, depth_seeds))

    def cell(result: dict, key: str, split: str = "test", digits: int = 3) -> str:
        value = result["summary"][split][key]
        return num(value["mean"], digits) + (f" ± {num(value['std'], digits)}" if value["std"] is not None else "")

    def ci(result: dict, key: str) -> str:
        low, high = interval(result["samples"][key], level)
        return f"[{num(low, 3)} ; {num(high, 3)}]"

    def gap(a: dict, b: dict, key: str) -> tuple[str, dict]:
        c = compare(a["samples"][key], b["samples"][key], level)
        signed = lambda v: ("+" if v >= 0 else "−") + num(abs(v), 3)
        text = f"{signed(c['difference'])} [{signed(c['low'])} ; {signed(c['high'])}]" + ("" if c["excludes_zero"] else " (n.s.)")
        return text, c

    keys = (MAIN, *[f"auc_pr/{k}" for k in CATEGORY_KEYS])
    prevalence = {name: float(test_main.y[test_main.subset(c)].mean()) for c, name in enumerate(CATEGORY_KEYS)}
    chance = float(np.mean(list(prevalence.values())))
    meta = lambda m: (full.get(m) or few[m])["meta"]
    runs = lambda m, seeds: [meta(m)["runs"][str(s)] for s in seeds]
    mean_of = lambda m, key, seeds: float(np.mean([r[key] for r in runs(m, seeds)]))

    # ---- alerts
    gat_vs_reference = gap(full[retained], full[reference], MAIN)
    gat_vs_plain = gap(full[retained], full[best_plain], MAIN)
    if gat_vs_reference[1]["high"] < 0:
        alerts.append(f"Le GAT retenu est sous la référence `{reference}` : {gat_vs_reference[0]}.")
    if gat_vs_plain[1]["high"] < 0:
        alerts.append(f"Le GAT retenu est sous le meilleur modèle sans graphe `{best_plain}` : {gat_vs_plain[0]}.")
    zero = few.get(model_name(0))
    if zero is not None:
        zero_gap = gap(zero, few[best_plain], MAIN)
        if abs(zero_gap[1]["difference"]) > gat_cfg["depth0_gap_alert"]:
            alerts.append(f"La profondeur 0 s'écarte de `{best_plain}` de plus de {num(gat_cfg['depth0_gap_alert'], 2)} sur la "
                          f"métrique principale : {zero_gap[0]} (mêmes graines {depth_seeds}).")
        if selection["val_mean"]["0"] >= selection["val_mean"][str(depth)]:
            alerts.append(f"Sur la validation, la profondeur 0 ({num(selection['val_mean']['0'], 4)}) fait au moins aussi bien que "
                          f"la profondeur retenue ({num(selection['val_mean'][str(depth)], 4)}) : le passage de messages "
                          "n'apporte rien.")
        graph_gain = {key: gap(few[model_name(depth)], zero, key) for key in keys}
    for d in depths:
        tried = [size for run_info in meta(model_name(d))["runs"].values() for size in run_info.get("batch_sizes_out_of_memory", [])]
        if tried:
            alerts.append(f"Profondeur {d} : mémoire GPU dépassée avec un lot de {max(tried)} ; lot réduit.")
    memory = {extra: read_json(directory / "gat" / f"memory_{extra}.json") for extra in ("references", "induced")}
    if memory["induced"] is not None and not memory["induced"]["fits"]:
        alerts.append("Le sous-graphe induit complet ne tient pas sous le plafond de mémoire au lot du modèle de base : non tenté.")

    figure = fig_models({**few, **full},
                        [*[model_name(d) for d in depths if model_name(d) != retained], *[v for v in variants if v != retained],
                         *[new for _, new in pairs_v2], retained, reference, best_plain, floor], retained, chance,
                        reports / "figures")

    # ---- attention of the retained model
    attention_lines: list[str] = []
    attention_summary: dict[str, Any] = {}
    def detectors_of(model: str, split: str) -> dict[str, list[dict]]:
        """Relative attention of a model as a detector, in both directions, on the main set of a split (one per seed)."""
        data = sets[split].restrict(masks[split])
        weights = load_attention(attention_file(cfg_all, model), sets[split].rows, split)
        scaled = [(values["share"] * values["n_references"])[masks[split]]
                  for seed, values in sorted(weights.items()) if seed in depth_seeds]
        return {"élevée ⇒ non pertinente": [evaluate(values, data) for values in scaled],
                "faible ⇒ non pertinente": [evaluate(-values, data) for values in scaled]}

    if attention_file(cfg_all, retained).exists():
        attention = load_attention(attention_file(cfg_all, retained), test.rows, "test")
        seeds = sorted(attention)
        y, category = test_main.y, test_main.category
        raw = {s: attention[s]["weight"][masks["test"]] for s in seeds}
        scaled = {s: (attention[s]["share"] * attention[s]["n_references"])[masks["test"]] for s in seeds}
        detectors = {"Score du modèle": [full[retained]["summary"]["test"]],
                     "Attention brute faible ⇒ non pertinente": [evaluate(-raw[s], test_main) for s in seeds],
                     "Attention brute élevée ⇒ non pertinente": [evaluate(raw[s], test_main) for s in seeds],
                     "Attention relative faible ⇒ non pertinente": [evaluate(-scaled[s], test_main) for s in seeds],
                     "Attention relative élevée ⇒ non pertinente": [evaluate(scaled[s], test_main) for s in seeds]}
        relative = np.mean([attention[s]["share"] * attention[s]["n_references"] for s in seeds], axis=0)[masks["test"]]
        weight = np.mean([attention[s]["weight"] for s in seeds], axis=0)[masks["test"]]
        quartiles = lambda values: " / ".join(num(q, 3) for q in np.quantile(values, [0.25, 0.5, 0.75]))
        figure_attention = fig_attention(relative, y, category, reports / "figures")

        def detector(name: str, key: str) -> str:
            values = detectors[name]
            if name == "Score du modèle":
                return num(values[0][key]["mean"], 3)
            return f"{num(np.mean([v[key] for v in values]), 3)} ± {num(np.std([v[key] for v in values]), 3)}"

        attention_summary = {name: {key: float(np.mean([v[key] for v in values])) for key in values[0]}
                             for name, values in detectors.items() if name != "Score du modèle"}
        attention_lines = [
            "## Attention",
            "",
            (f"Modèle retenu (`{retained}`), dernière couche, moyenne des têtes, {len(seeds)} graines. Le poids enregistré est "
             "celui que **l'article citant accorde à chaque référence** (message cité → citant). Le citant voit toutes ses "
             "références dans le mini-lot, donc ce poids existe pour chaque arête ; l'autre sens (le cité regardant ses "
             "citants) n'est qu'échantillonné. « Attention relative » : part de cette référence parmi les messages reçus "
             "des références, multipliée par le nombre de références (1 = attention uniforme sur la liste)."),
            "",
            "Distribution sur le test de l'ensemble principal (1er quartile / médiane / 3e quartile, moyenne des graines) :",
            "",
            "| | facile | dur | tres_dur |",
            "|---|---|---|---|",
            row("Attention brute, vraies références", [quartiles(weight[(category == c) & (y == 0)]) for c in range(3)]),
            row("Attention brute, négatifs", [quartiles(weight[(category == c) & (y == 1)]) for c in range(3)]),
            row("Attention relative, vraies références", [quartiles(relative[(category == c) & (y == 0)]) for c in range(3)]),
            row("Attention relative, négatifs", [quartiles(relative[(category == c) & (y == 1)]) for c in range(3)]),
            "",
            f"![Attention du citant sur chaque référence](figures/{figure_attention})",
            "",
            "Les queues extrêmes des distributions (moins de 1 % des arêtes) ne sont pas tracées.",
            "",
            ("Le poids seul comme détecteur, dans les deux sens, à côté du score du modèle ; « ± » : écart-type entre les "
             "graines. La précision parmi les k est la même pour le poids brut et le poids relatif : à l'intérieur d'un "
             "article, ils classent les références dans le même ordre."),
            "",
            ("| Détecteur | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | AUC-ROC facile | AUC-ROC dur "
             "| AUC-ROC tres_dur | Précision parmi les k (moyenne) |"),
            "|---|---|---|---|---|---|---|---|---|",
            *[row(name, [detector(name, MAIN), *[detector(name, f"auc_pr/{k}") for k in CATEGORY_KEYS],
                         *[detector(name, f"auc_roc/{k}") for k in CATEGORY_KEYS], detector(name, "precision_at_k/mean")])
              for name in detectors],
            row("Hasard", [num(chance, 3), *[num(prevalence[k], 3) for k in CATEGORY_KEYS], "0,500", "0,500", "0,500", ""]),
            "",
            ("**Limite de l'attention du GAT d'origine.** Brody, Alon et Yahav (2022, « How Attentive are Graph Attention "
             "Networks? », ICLR) montrent que l'attention de `GATConv` est *statique* : le score d'un voisin est la somme "
             "d'un terme qui ne dépend que du nœud qui regarde et d'un terme qui ne dépend que du voisin, si bien que le "
             "classement des voisins est le même quel que soit le nœud qui regarde. Ici, le poids qu'un article accorde à "
             "une référence dépend donc de cette référence (et du sens de l'arête), pas de la paire citant-cité : il ne "
             "peut pas exprimer « cette référence n'a rien à voir avec moi ». C'est le classifieur d'arête, et non "
             "l'attention, qui porte la décision. GATv2 (`GATv2Conv`) calcule une attention *dynamique*, qui dépend de la "
             "paire ; la section suivante compare les deux."),
            "",
        ]

    # ---- search
    states = [t["state"] for t in search["trials"]]
    hp = search["best_params"]
    hp_text = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in hp.items())

    lines = [
        "# Phase 7 — GAT",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_gat` le {now()}, à partir des scores de `{cfg['scores_dir']}/`. "
         "Aucun modèle n'est réentraîné pour produire ce rapport."),
        "",
        "## Alertes",
        "",
        *([f"- **{a}**" for a in alerts] or ["- Aucune."]),
        "",
        "## Modèle et protocole",
        "",
        ("- **Encodeur** : embeddings SPECTER2 normalisés, projetés à la taille cachée ; une couche `GATConv` par saut sur "
         "le graphe homogène des citations, le sens de la citation en attribut d'arête (`edge_dim=2`), têtes concaténées, "
         "connexion résiduelle."),
        ("- **Classifieur d'arête** : MLP sur [h_citant, h_cité, |différence|, produit, onze caractéristiques]."),
        ("- **Profondeur 0** : même code, même projection, même classifieur, aucune couche de passage de messages."),
        ("- **Visibilité** : passage de messages sur la vue du split (train, val, test). **Mini-lots** : toutes les "
         "références sortantes des deux extrémités, citations entrantes échantillonnées."),
        ("- **Ensemble principal** : supervision sur le train de l'ensemble principal, arrêt anticipé et sélection sur sa "
         "validation, métriques sur son test ; chaque modèle attribue un score à toutes les arêtes de val et de test."),
        (f"- **Évaluation** : classe à détecter = référence non pertinente ; métrique principale = moyenne des trois AUC-PR ; "
         f"bootstrap apparié sur les articles citants, {cfg['bootstrap_draws']} tirages, intervalles à {pct(level, 0)}. "
         f"Niveau du hasard : {num(chance, 3)} (" + ", ".join(f"`{k}` {num(v, 3)}" for k, v in prevalence.items()) + ")."),
        "",
        "## Résultats sur le test, ensemble principal",
        "",
        f"GAT retenu : **`{retained}`** ({label_of(retained)}), {len(full[retained]['seeds'])} graines.",
        "",
        "| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|---|---|",
        *[row(("**" + label_of(m) + "**") if m == retained else label_of(m),
              [str(len(full[m]["seeds"])), f"**{cell(full[m], MAIN)}**", ci(full[m], MAIN),
               *[f"{cell(full[m], f'auc_pr/{k}')} {ci(full[m], f'auc_pr/{k}')}" for k in CATEGORY_KEYS]])
          for m in (retained, best_plain, reference, floor)],
        row("Hasard", ["", num(chance, 3), "", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]]),
        "",
        f"![GAT et modèles sans graphe](figures/{figure})",
        "",
        *[line for metric, title in (("auc_roc", "AUC-ROC"), ("f1", "F1 au seuil choisi sur la validation"),
                                     ("precision_at_k", "Précision parmi les k références les plus suspectes de chaque article"))
          for line in (f"### {title}", "", "| Modèle | facile | dur | tres_dur | Moyenne |", "|---|---|---|---|---|",
                       *[row(label_of(m), [cell(full[m], f"{metric}/{k}") for k in (*CATEGORY_KEYS, "mean")])
                         for m in (retained, best_plain, reference, floor)], "")],
        "## Écarts du GAT, bootstrap apparié",
        "",
        "Écart = GAT retenu − modèle comparé, sur les mêmes tirages ; « n.s. » : l'intervalle contient zéro.",
        "",
        "| GAT retenu moins | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
        "|---|---|---|---|---|",
        *[row(label_of(m), [gap(full[retained], full[m], key)[0] for key in keys]) for m in (reference, best_plain, floor)],
        "",
        "## Ablation des profondeurs",
        "",
        (f"Configuration retenue par la recherche, graines {depth_seeds} pour chaque profondeur. Le choix se fait sur la "
         "validation seule, parmi les profondeurs avec passage de messages : meilleure moyenne ; à écart inférieur à "
         f"l'écart-type entre graines, la plus faible. **Profondeur retenue : {depth}** (meilleure moyenne en validation : "
         f"profondeur {selection['best_mean_depth']} ; tolérance {num(selection['tolerance'], 4)})."),
        "",
        ("| Profondeur | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
         "| AUC-PR dur | AUC-PR tres_dur |"),
        "|---|---|---|---|---|---|---|",
        *[row(f"{d}" + (" (retenue)" if d == depth else ""),
              [cell(few[model_name(d)], MAIN, "val", 4), f"**{cell(few[model_name(d)], MAIN)}**", ci(few[model_name(d)], MAIN),
               *[cell(few[model_name(d)], f"auc_pr/{k}") for k in CATEGORY_KEYS]]) for d in depths],
        row(f"`{best_plain}`, mêmes graines", [cell(few[best_plain], MAIN, "val", 4), cell(few[best_plain], MAIN),
                                               ci(few[best_plain], MAIN),
                                               *[cell(few[best_plain], f"auc_pr/{k}") for k in CATEGORY_KEYS]]),
        "",
        *([
            "**Apport du graphe** : profondeur retenue − profondeur 0, mêmes graines, bootstrap apparié.",
            "",
            "| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
            "|---|---|---|---|---|",
            row(f"Profondeur {depth} − profondeur 0", [graph_gain[key][0] for key in keys]),
            row(f"Profondeur 0 − `{best_plain}`", [gap(zero, few[best_plain], key)[0] for key in keys]),
            "",
            (f"La profondeur 0 doit retrouver à peu près `{best_plain}` (seuil d'alerte : "
             f"{num(gat_cfg['depth0_gap_alert'], 2)} sur la métrique principale). Elle en diffère par construction : les "
             "embeddings passent par une projection à la taille cachée avant le classifieur."),
            "",
        ] if zero is not None else []),
        "Coût par profondeur (moyenne des graines) :",
        "",
        ("| Profondeur | Lot | Nœuds par mini-lot | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue "
         "| Durée d'un entraînement | Pic de mémoire GPU |"),
        "|---|---|---|---|---|---|---|---|",
        *[row(str(d), [str(int(mean_of(model_name(d), "batch_size", depth_seeds))),
                       str(round(mean_of(model_name(d), "nodes_per_batch", depth_seeds))),
                       str(round(mean_of(model_name(d), "message_edges_per_batch", depth_seeds))),
                       f"{num(mean_of(model_name(d), 'epoch_seconds', depth_seeds), 0)} s",
                       num(mean_of(model_name(d), "best_epoch", depth_seeds), 1),
                       f"{num(mean_of(model_name(d), 'seconds', depth_seeds) / 60, 1)} min",
                       f"{num(mean_of(model_name(d), 'peak_gpu_mib', depth_seeds) / 1024, 1)} Gio"]) for d in depths],
        "",
    ]
    if variant is not None:
        tested = [extra for extra in ("references", "induced") if model_name(depth, extra) in few]
        lines += [
            "## Variante des mini-lots",
            "",
            (f"Sur la profondeur retenue ({depth}), mêmes graines {depth_seeds}, même lot. Version ciblée : on ajoute au "
             "mini-lot les citations de la vue entre les références d'un même article citant (dont le cité). Elle est "
             "gardée si elle fait mieux sur la validation."),
            "",
            ("| Mini-lots | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
             "| AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Pic de mémoire GPU |"),
            "|---|---|---|---|---|---|---|---|---|---|",
            *[row(EXTRA_FR[extra], [cell(few[m], MAIN, "val", 4), f"**{cell(few[m], MAIN)}**", ci(few[m], MAIN),
                                    *[cell(few[m], f"auc_pr/{k}") for k in CATEGORY_KEYS],
                                    str(round(mean_of(m, "message_edges_per_batch", depth_seeds))),
                                    f"{num(mean_of(m, 'epoch_seconds', depth_seeds), 0)} s",
                                    f"{num(mean_of(m, 'peak_gpu_mib', depth_seeds) / 1024, 1)} Gio"])
              for extra in ("none", *tested) for m in [model_name(depth, extra)]],
            "",
            *[f"Écart sur le test, {EXTRA_FR[extra]} − modèle de base (bootstrap apparié) : "
              + " ; ".join(f"{'métrique principale' if key == MAIN else key.replace('auc_pr/', 'AUC-PR ')} "
                           f"{gap(few[model_name(depth, extra)], few[model_name(depth)], key)[0]}" for key in keys) + "."
              for extra in tested],
            "",
            (f"**Mini-lots retenus sur la validation : {EXTRA_FR[variant['retained_extra']]}** (moyennes en validation : "
             + ", ".join(f"{EXTRA_FR[k]} {num(v, 4)}" for k, v in variant["val_mean"].items()) + ")."),
            "",
        ]
        if "induced" not in tested:
            reason = ("la version ciblée ne fait pas mieux que le modèle de base sur la validation"
                      if variant["val_mean"].get("references", -1) <= variant["val_mean"]["none"]
                      else ("il ne tient pas sous le plafond de mémoire au lot du modèle de base"
                            if memory["induced"] is not None and not memory["induced"]["fits"] else "non lancé"))
            lines += [f"Sous-graphe induit complet : non tenté ({reason}).", ""]
        if memory["induced"] is not None and memory["induced"]["fits"]:
            lines += [(f"Mesure du sous-graphe induit complet au lot de {memory['induced']['batch_size']} : pic de "
                       f"{num(memory['induced']['peak_gpu_mib'] / 1024, 1)} Gio, époque estimée à "
                       f"{num(memory['induced']['epoch_seconds'] / 60, 1)} min."), ""]
    lines += attention_lines
    if v2 is not None:
        mean_std = lambda values: f"{num(np.mean(values), 3)} ± {num(np.std(values), 3)}"
        attention_rows, without_validation = [], []
        for old, new in pairs_v2:
            for model in (old, new):
                for split, split_fr in (("val", "validation"), ("test", "test")):
                    try:
                        found = detectors_of(model, split)
                    except ValueError:
                        continue
                    if not found["élevée ⇒ non pertinente"]:     # trained before the validation attention was recorded
                        without_validation.append(model)
                        continue
                    for direction, values in found.items():
                        attention_rows.append(row(label_of(model), [split_fr, direction,
                                                  *[mean_std([v[f"auc_roc/{k}"] for v in values]) for k in CATEGORY_KEYS],
                                                  *[mean_std([v[f"auc_pr/{k}"] for v in values]) for k in CATEGORY_KEYS]]))
        separation = v2["attention_on_validation"]
        deep = model_name(depth, retained_extra, "gatv2")
        lines += [
            "## GAT et GATv2 côte à côte",
            "",
            (f"`GATv2Conv` à la place de `GATConv`, même configuration issue de la recherche, même projection, même "
             f"classifieur, mêmes mini-lots, graines {v2['seeds']}."),
            "",
            ("| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
             "| AUC-PR dur | AUC-PR tres_dur | Durée d'une époque | Pic de mémoire GPU | Lot |"),
            "|---|---|---|---|---|---|---|---|---|---|",
            *[row(label_of(m), [cell(few[m], MAIN, "val", 4), f"**{cell(few[m], MAIN)}**", ci(few[m], MAIN),
                                *[cell(few[m], f"auc_pr/{k}") for k in CATEGORY_KEYS],
                                f"{num(mean_of(m, 'epoch_seconds', depth_seeds), 0)} s",
                                f"{num(mean_of(m, 'peak_gpu_mib', depth_seeds) / 1024, 1)} Gio",
                                str(int(mean_of(m, "batch_size", depth_seeds)))])
              for pair in pairs_v2 for m in pair],
            "",
            "Écart GATv2 − GAT sur le test, mêmes graines, bootstrap apparié :",
            "",
            "| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |",
            "|---|---|---|---|---|",
            *[row(f"{label_of(new)} − {label_of(old)}", [gap(few[new], few[old], key)[0] for key in keys])
              for old, new in pairs_v2],
            "",
            ("L'attention relative du citant sur chaque référence comme détecteur, dans les deux sens, par catégorie "
             "(ensemble principal ; moyenne ± écart-type entre graines) :"),
            "",
            ("| Modèle | Split | Attention | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur "
             "| AUC-PR tres_dur |"),
            "|---|---|---|---|---|---|---|---|---|",
            *attention_rows,
            "",
            *([("Pas de ligne « validation » pour " + ", ".join(f"`{m}`" for m in dict.fromkeys(without_validation))
                + " : ce modèle a été entraîné avant que l'attention soit enregistrée sur la validation."), ""]
              if without_validation else []),
            (f"**Règle de décision, sur la validation seule, à {v2['hops']} saut.** GATv2 est entraîné à la profondeur "
             f"retenue si sa métrique principale moyenne dépasse celle du GAT, ou si son attention sépare nettement mieux "
             f"les négatifs (AUC-ROC de l'attention relative dans son meilleur sens, moyenne des trois catégories : au "
             f"moins {num(v2['attention_margin'], 2)} de plus). Métrique principale en validation : GATv2 "
             f"{num(v2['val_mean']['gatv2'], 4)} contre GAT {num(v2['val_mean']['gat'], 4)}. Séparation par l'attention : "
             f"GATv2 {num(separation['gatv2']['separation'], 3)} contre GAT {num(separation['gat']['separation'], 3)}. "
             f"**Décision : {'entraîner' if v2['go_deeper'] else 'ne pas entraîner'} GATv2 à la profondeur retenue** "
             f"({'métrique meilleure' if v2['better_validation_metric'] else 'métrique non meilleure'}, "
             f"{'attention nettement meilleure' if v2['clearly_better_attention'] else 'attention pas nettement meilleure'})."),
            "",
        ]
        if deep in few:
            base_deep = model_name(depth, retained_extra)
            a, b = few[deep]["summary"]["val"][MAIN], few[base_deep]["summary"]["val"][MAIN]
            if abs(a["mean"] - b["mean"]) < max(a["std"], b["std"]):
                verdict = "GATv2 et le GAT sont à égalité (écart inférieur à l'écart-type entre graines)"
            else:
                verdict = "GATv2 fait mieux que le GAT" if a["mean"] > b["mean"] else "le GAT fait mieux que GATv2"
            lines += [(f"À la profondeur retenue, sur la validation et les mêmes graines, **{verdict}** "
                       f"({cell(few[deep], MAIN, 'val', 4)} contre {cell(few[base_deep], MAIN, 'val', 4)}). Le modèle retenu "
                       f"de la phase reste `{retained}` : le choix entre les deux pour les phases suivantes revient à "
                       "l'utilisateur."), ""]
    lines += [
        "## Recherche d'hyperparamètres",
        "",
        (f"- {search['hops']} sauts, validation seule (le test n'est pas chargé), une graine, entraînement raccourci : "
         f"{pct(search['train_fraction'], 0)} du train de l'ensemble principal, {search['max_epochs']} époques au plus, "
         f"patience {search['patience']}, abandon des essais sous la médiane."),
        (f"- **Budget annoncé : {search['trials_budget']} essais"
         + (f", au plus {num(estimate['search_max_seconds'] / 60, 0)} minutes d'après la mesure préalable "
            f"({num(estimate['epoch_seconds'], 0)} s par époque pour la plus grande configuration)" if estimate else "")
         + f". Consommé : {search['trials_run']} essais en {num(search['seconds'] / 60, 1)} minutes** "
         f"({states.count('complete')} menés au bout, {states.count('pruned')} abandonnés, "
         f"{states.count('out_of_memory')} hors mémoire)."),
        f"- Configuration retenue : {hp_text} ; métrique principale en validation {num(search['best_val_main_metric'], 4)}.",
        "",
        "## Durées et mémoire",
        "",
        "| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |",
        "|---|---|---|---|---|---|",
        *[row(label_of(m), [str(len(meta(m)["runs"])), f"{num(sum(r['seconds'] for r in meta(m)['runs'].values()) / 60, 1)} min",
                            f"{num(np.mean([r['epoch_seconds'] for r in meta(m)['runs'].values()]), 0)} s",
                            f"{num(max(r['peak_gpu_mib'] for r in meta(m)['runs'].values()) / 1024, 1)} Gio",
                            str(int(np.mean([r['batch_size'] for r in meta(m)['runs'].values()])))])
          for m in dict.fromkeys([*[model_name(d) for d in depths], *variants, retained, *[new for _, new in pairs_v2]])],
        "",
        (f"Plafond de mémoire GPU : {cfg_all['graph']['loader']['gpu_memory_cap_gib']} Gio, vérifiés libres avant chaque étape. "
         "Les embeddings de tous les articles restent sur le GPU (1,3 Gio) et sont compris dans les pics."),
        "",
    ]
    path = reports / "07_gat.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_json_atomic(directory / "gat" / "report_summary.json", {
        "generated": now(), "retained_model": retained, "depth": depth, "chance_auc_pr": prevalence,
        "models": {m: {"seeds": r["seeds"], "test": r["summary"]["test"], "val": r["summary"]["val"],
                       "interval_main": interval(r["samples"][MAIN], level)} for m, r in full.items()},
        "depth_seeds": depth_seeds,
        "ablation": {m: {"test": r["summary"]["test"], "val": r["summary"]["val"],
                         "interval_main": interval(r["samples"][MAIN], level)} for m, r in few.items()},
        "gap_to_reference": gat_vs_reference[1], "gap_to_best_graph_free": gat_vs_plain[1],
        "graph_gain": {key: value[1] for key, value in graph_gain.items()} if zero is not None else None,
        "attention_detectors": attention_summary, "alerts": alerts})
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
