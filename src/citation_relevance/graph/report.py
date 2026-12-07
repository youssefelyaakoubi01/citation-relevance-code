"""Sizes, memory and mini-batch timings of the PyG graphs -> ``reports/05_graph.md``.

Reads ``graph_summary.json`` (written by ``graph.build``) and ``trial.json`` (written by
``graph.loaders``): no number is typed by hand.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from citation_relevance.data.extract import fmt, now
from citation_relevance.data.stats import num, pct
from citation_relevance.graph.build import METAPATH_FR, RELATIONS, VIEWS, load_store
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("graph_report")

NODE_FR = {"paper": "paper (article)", "author": "author", "source": "source", "topic": "topic",
           "institution": "institution"}
VIEW_FR = {"train": "train", "val": "train + val", "test": "tout"}


def tensor_bytes(obj: object) -> int:
    """Memory of every tensor held in a nested dict."""
    if isinstance(obj, dict):
        return sum(tensor_bytes(v) for v in obj.values())
    return obj.numel() * obj.element_size() if hasattr(obj, "numel") else 0


def build_report(cfg_all: dict) -> Path:
    cfg = cfg_all["graph"]
    directory = ROOT / cfg["out_dir"]
    summary = json.loads((directory / "graph_summary.json").read_text(encoding="utf-8"))
    trial = json.loads((directory / "trial.json").read_text(encoding="utf-8"))
    store = load_store(directory)
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    sizes = {p.name: p.stat().st_size for p in sorted(directory.iterdir()) if p.is_file()}
    embeddings = ROOT / cfg_all["features"]["embeddings_dir"] / "embeddings.npy"
    degrees, loader = summary["degrees"], cfg["loader"]
    # papers present in the train view: published by the end of train, or an end of a citation visible at train
    cites = store["edges"]["cites"]
    in_train_view = store["paper_level"] == 0
    in_train_view[cites["index"][:, cites["level"] == 0].flatten()] = True
    n_train_view = int(in_train_view.sum())
    cap = summary["metapath_cap"]

    depths, kinds = loader["depths"], ("GAT", "HAN")
    hop = lambda values, i: ("toutes" if values[i] == -1 else str(values[i])) if i < len(values) else "–"
    hops_fr = lambda n: f"{n} saut" + ("s" if n > 1 else "")

    def best(kind: str, depth: int) -> tuple[dict, dict]:
        entry = trial["models"][f"{kind.lower()}_{depth}"]
        return entry, entry["sizes"].get(str(entry["largest_batch"]), {})

    def duration(seconds: float) -> str:
        return f"{num(seconds / 60, 1)} min" if seconds >= 90 else f"{num(seconds, 0)} s"

    def best_rows() -> list[str]:
        out = []
        for kind in kinds:
            for depth in depths:
                entry, r = best(kind, depth)
                if entry["largest_batch"] is None:
                    out.append(row(f"{kind}, {hops_fr(depth)}", ["aucune taille ne passe", "–", "–", "–", "–", "–", "–"]))
                    continue
                at_limit = entry["largest_batch"] == max(loader["trial_batch_sizes"])
                out.append(row(f"{kind}, {hops_fr(depth)}", [
                    ("≥ " if at_limit else "") + fmt(entry["largest_batch"]), fmt(r["nodes_per_batch"]),
                    pct(r["nodes_per_batch"] / n_train_view), f"{num(r['peak_gpu_mib'] / 1024, 2)} Gio",
                    f"{num(r['peak_reserved_mib'] / 1024, 2)} Gio", fmt(r["batches_per_epoch"]), duration(r["epoch_seconds"])]))
        return out

    def all_rows() -> list[str]:
        out = []
        for kind in kinds:
            for depth in depths:
                for size, r in trial["models"][f"{kind.lower()}_{depth}"]["sizes"].items():
                    label = f"{kind}, {hops_fr(depth)}, lot de {fmt(int(size))}"
                    if r.get("out_of_memory"):
                        out.append(row(label, ["**dépasse le plafond**", "–", "–", "–", "–"]))
                    else:
                        out.append(row(label, [fmt(r["nodes_per_batch"]), f"{num(r['peak_gpu_mib'] / 1024, 2)} Gio",
                                               f"{num(1000 * r['sampling_seconds'], 0)} ms",
                                               f"{num(1000 * r['step_seconds'], 0)} ms", duration(r["epoch_seconds"])]))
        return out

    lines = [
        "# Phase 5 — graphes PyTorch Geometric",
        "",
        f"Rapport généré par `citation_relevance.graph.report` le {now()}, à partir de `{cfg['out_dir']}/`.",
        "",
        "## Ce qui est construit",
        "",
        ("- **Graphe hétérogène** (`message_passing_graph`) : nœuds `paper` (embeddings SPECTER2, 768 dimensions), "
         "`author`, `source`, `topic`, `institution` ; arêtes `cites`, `written_by`, `published_in`, `has_topic`, et "
         "les arêtes binaires article-institution et auteur-institution dérivées de `affiliated_with` ; chaque "
         "relation a son inverse."),
        ("- **Graphe de méta-chemins** (`metapath_graph`, pour HAN) : articles reliés par P-P (deux relations, une "
         "par sens), P-A-P, P-S-P et P-T-P."),
        ("- **Graphe homogène** (`homogeneous_graph`, pour GAT) : articles et citations, avec les arêtes inverses ; "
         "l'attribut d'arête à deux composantes donne le sens (« cite », « est cité par »), utilisable par "
         "`GATConv(edge_dim=2)`."),
        ("- **Arêtes supervisées** (`supervised_edges`) : label, split, type de négatif, catégorie thématique et les "
         f"{summary['n_features']} caractéristiques normalisées de la phase 4, dans un magasin séparé qui ne sert "
         "jamais au passage de messages. Les mêmes arêtes figurent dans `cites` sans label."),
        "",
        "## Visibilité : trois vues",
        "",
        ("On cache les labels de val et de test, pas les arêtes. Une arête `cites` est visible à partir du split de "
         "son article citant ; une arête de métadonnées, à partir du split de l'année de publication de son article "
         "(un article sans année n'est visible qu'au test) ; une paire auteur-institution, dès le premier article qui "
         "la porte. Les références mises de côté en phase 3 ne sont dans aucune vue."),
        "",
        "| Vue | Articles visibles | Arêtes à classer du split | dont positives |",
        "|---|---|---|---|",
        *[row(f"{view} ({VIEW_FR[view]})", [fmt(summary["papers_visible"][view]), fmt(summary["supervised"][view]["edges"]),
                                             fmt(summary["supervised"][view]["positives"])]) for view in VIEWS],
        "",
        "## Tailles",
        "",
        "| Type de nœud | Nombre |",
        "|---|---|",
        *[row(NODE_FR[kind], [fmt(n)]) for kind, n in summary["nodes"].items()],
        "",
        "| Type d'arête (et son inverse) | Vue train | Vue train + val | Vue complète |",
        "|---|---|---|---|",
        *[row(f"`{src}` –{relation}→ `{dst}` (`{inverse}`)", [fmt(summary["edges"][name][view]) for view in VIEWS])
          for name, (src, relation, dst, inverse) in RELATIONS.items()],
        "",
        ("Chaque nombre compte un sens ; avec les inverses, le graphe de passage de messages en contient le double."),
        "",
        "## Méta-chemins : avant et après plafond",
        "",
        (f"Plafond : **{cap} voisins par article** pour P-A-P, P-S-P et P-T-P, tirés au hasard avec la graine "
         f"{summary['seed']} parmi les articles visibles à la vue, sans lire aucun label. P-P n'est pas plafonné à la "
         "construction (c'est l'échantillonnage des mini-lots qui limite les citations entrantes)."),
        "",
        "| Méta-chemin | Vue | Chemins sans plafond | Paires distinctes sans plafond | Arêtes après plafond | Articles au plafond |",
        "|---|---|---|---|---|---|",
        *[row("P-P", [VIEW_FR[view], fmt(summary["edges"]["cites"][view]), fmt(summary["edges"]["cites"][view]),
                      "non plafonné", "–"]) for view in VIEWS],
        *[row(METAPATH_FR[name], [VIEW_FR[view], fmt(stats["paths_uncapped"]),
                                  fmt(stats["distinct_pairs_uncapped"]) if "distinct_pairs_uncapped" in stats else "non calculé",
                                  fmt(stats["edges_capped"]),
                                  f"{fmt(stats['papers_at_cap'])} ({pct(stats['papers_at_cap'] / stats['papers_with_neighbours'])})"])
          for name in METAPATH_FR for view in VIEWS for stats in [summary["metapaths"][view][name]]],
        "",
        ("- Un chemin est un triplet article-entité-article ; deux articles qui partagent deux topics comptent pour "
         "deux chemins et une seule paire. Pour P-T-P, le nombre de paires distinctes n'est pas calculé (plusieurs "
         "milliards)."),
        ("- Voisins par article sans plafond, vue complète (médiane / maximum) : "
         + " ; ".join(f"{METAPATH_FR[n]} {fmt(summary['metapaths']['test'][n]['path_neighbours_median'])} / "
                      f"{fmt(summary['metapaths']['test'][n]['path_neighbours_max'])}" for n in METAPATH_FR) + "."),
        "",
        "## Échantillonnage des voisins dans les mini-lots",
        "",
        (f"- Références sortantes par article : au plus **{fmt(degrees['max_outgoing_references'])}** dans le graphe "
         f"observé ({fmt(degrees['max_outgoing_references_corpus'])} pour un article du corpus, médiane "
         f"{num(degrees['median_outgoing_references_corpus'], 0)})."),
        (f"- Citations entrantes par travail : jusqu'à **{fmt(degrees['max_incoming_citations'])}** (médiane "
         f"{num(degrees['median_incoming_citations'], 0)} parmi les travaux cités)."),
        "",
        "| Sens / relation | 1er saut | 2e saut | 3e saut |",
        "|---|---|---|---|",
        row("références sortantes (relation `cited_by`)", [hop(loader["references"], i) for i in range(3)]),
        row("citations entrantes (relation `cites`)", [hop(loader["citations"], i) for i in range(3)]),
        row("P-A-P, P-S-P, P-T-P", [hop(loader["metapath"], i) for i in range(3)]),
        row("autres relations du graphe hétérogène", [hop(loader["metadata"], i) for i in range(3)]),
        "",
        ("Pour les deux extrémités d'une arête à classer, **toutes les références sortantes sont gardées** au premier "
         "saut : un article évalué voit sa liste de références entière, injections comprises. Seules les citations "
         "entrantes sont échantillonnées. Un modèle à *n* sauts utilise les *n* premières colonnes et une couche par "
         "saut."),
        "",
        "## Mémoire et temps d'un mini-lot",
        "",
        (f"Essai sur `{trial['device']}` ({trial['gpu'].get('name', '')}), plafond de **{num(trial['cap_gib'], 0)} Gio** "
         f"de mémoire GPU ({num(trial['free_gib_at_start'], 1)} Gio libres au démarrage). Avant de commencer, l'essai "
         "vérifie que le plafond est réellement libre et s'arrête avec un message clair sinon ; ensuite il s'interdit "
         f"de le dépasser. Modèles d'essai de taille cachée {trial['hidden']}, une couche par saut, non entraînés : "
         "quelques passes avant-arrière sur la vue train."),
        "",
        "### Plus grande taille de lot qui passe, par profondeur",
        "",
        ("| Modèle d'essai | Plus grand lot | Nœuds par lot | Part des articles de la vue train | Pic alloué | Pic réservé | "
         "Lots par époque | Époque estimée |"),
        "|---|---|---|---|---|---|---|---|",
        *best_rows(),
        "",
        (f"- Tailles essayées, en doublant : {', '.join(fmt(b) for b in loader['trial_batch_sizes'])} ; la recherche "
         "s'arrête à la première qui dépasse le plafond. « ≥ » : la plus grande taille essayée passe encore."),
        (f"- Époque estimée = lots par époque × (échantillonnage + passe avant-arrière), sur les "
         f"{fmt(trial['n_train_edges'])} arêtes du train ; l'évaluation sur la validation n'est pas comptée."),
        ("- Les attributs restent en mémoire vive ; seul le mini-lot est copié sur le GPU. Les temps sont des moyennes "
         "sur quelques mini-lots, le premier exclu."),
        (f"- La vue train contient {fmt(n_train_view)} articles (publiés jusqu'à la fin du train, ou extrémité d'une "
         "citation visible au train). À deux sauts et plus, un mini-lot en couvre l'essentiel."),
        "",
        f"### Coût par profondeur à la taille de lot par défaut ({fmt(loader['batch_size'])} arêtes)",
        "",
        "| Modèle d'essai | Pic alloué | Nœuds par lot | Part des articles de la vue train | Époque estimée | Coût relatif à 1 saut |",
        "|---|---|---|---|---|---|",
        *[row(f"{kind}, {hops_fr(depth)}", [
            f"{num(r['peak_gpu_mib'] / 1024, 2)} Gio", fmt(r["nodes_per_batch"]),
            pct(r["nodes_per_batch"] / n_train_view), duration(r["epoch_seconds"]),
            "× " + num(r["epoch_seconds"] / trial["models"][f"{kind.lower()}_1"]["sizes"][str(loader["batch_size"])]["epoch_seconds"], 1)])
          for kind in kinds for depth in depths
          for r in [trial["models"][f"{kind.lower()}_{depth}"]["sizes"][str(loader["batch_size"])]]],
        "",
        ("- La taille de lot par défaut passe à toutes les profondeurs. La plus grande taille qui passe n'est pas la "
         "meilleure pour apprendre : elle ne laisse que quelques dizaines de mises à jour par époque."),
        ("- La profondeur se choisit sur la validation uniquement (règle des phases 7 et 8) ; ce tableau ne donne que "
         "le coût de chaque profondeur."),
        "",
        "### Détail par taille de lot",
        "",
        "| Modèle d'essai | Nœuds par lot | Pic alloué | Échantillonnage | Passe avant-arrière | Époque estimée |",
        "|---|---|---|---|---|---|",
        *all_rows(),
        "",
        "| Mémoire | Taille |",
        "|---|---|",
        row("Embeddings des articles en mémoire vive", [f"{num(trial['features_in_memory_gib'], 2)} Gio"]),
        row("Structure du graphe en mémoire vive (`graph.pt`)", [f"{num(tensor_bytes(store) / 2**30, 2)} Gio"]),
        *[row(f"Disque : `{name}`", [f"{num(size / 2**20, 0)} Mio"]) for name, size in sizes.items()],
        row("Disque : embeddings (cache de la phase 4)", [f"{num(embeddings.stat().st_size / 2**20, 0)} Mio"]),
        "",
    ]
    path = ROOT / cfg_all["paths"]["reports"] / "05_graph.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    print(f"rapport -> {build_report(load_config()).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
