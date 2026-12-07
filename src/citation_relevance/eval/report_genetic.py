"""Phase 9 -> ``reports/09_genetic.md`` and ``reports/figures/09_fitness.png``.

Nothing is trained here. The report reads the scores saved in the common format, ``han/reference.json`` (the full HAN
with self-loops and the decision on the reference HAN) and the files of ``ga/`` (evaluations, state of the genetic
algorithm, random search, enumeration, finalists, retraining). The first run of the searches, stopped when the
self-loops became a gene, is kept in ``ga/<first_run_dir>/`` and shown in an appendix. Fitness values are validation values; the test split is
only read for the models trained at the retained depth. Gaps are paired bootstraps on the citing articles of the test.
"""

from __future__ import annotations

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
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN, article_draws, compare, interval
from citation_relevance.eval.report_baselines import evaluate_model
from citation_relevance.eval.report_gat import read_json
from citation_relevance.eval.scores import available_models, load_eval_sets
from citation_relevance.features.edge_features import MAIN_SET, MAIN_SET_RULE
from citation_relevance.ga.evaluate import read_records
from citation_relevance.ga.genome import (
    COUNTED,
    LOOPS,
    MODED,
    N_GENES,
    RELATIONS,
    Space,
    active,
    all_configurations,
    config_key,
    decode,
    default_config,
    relation_subsets,
)
from citation_relevance.ga.search import METHODS, best_so_far, resampled_best
from citation_relevance.models.gat import model_name
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("report_genetic")

RELATION_FR = {"references": "références", "cited_by": "cité par", "pap": "P-A-P", "psp": "P-S-P", "ptp": "P-T-P"}
MODE_FR = {"random": "hasard", "nearest": "plus proches"}
METHOD_FR = {"evolve": "Algorithme génétique", "random": "Recherche aléatoire", "enumeration": "Énumération des 31 combinaisons"}


def describe(config: dict[str, Any]) -> str:
    """A configuration in words: its relations, with the neighbours of each, and whether it has self-loops."""
    parts = []
    for name in active(config):
        value = config[name]
        detail = "toutes" if name == "references" else f"{MODE_FR[value[0]]}, {value[1]}" if name in MODED else str(value)
        parts.append(f"{RELATION_FR[name]} ({detail})")
    return " ; ".join(parts) + (" ; avec auto-boucles" if config[LOOPS] else " ; sans auto-boucles")


def gene_frequencies(genomes: list[list[int]], space: Space) -> dict[str, Any]:
    """Share of the individuals of a population with each relation on, and, among those where the relation is on,
    the share of each number of neighbours and of each mode (a gene of a relation that is off has no effect);
    share of the individuals with self-loops."""
    configs = [decode(genome, space) for genome in genomes]
    out: dict[str, Any] = {"n": len(configs), "relations": {}, "counts": {}, "modes": {},
                           LOOPS: sum(config[LOOPS] for config in configs) / len(configs)}
    for name in RELATIONS:
        on = [config for config in configs if config[name]]
        out["relations"][name] = len(on) / len(configs)
        if name in COUNTED:
            numbers = [config[name][1] if name in MODED else config[name] for config in on]
            out["counts"][name] = {str(count): (numbers.count(count) / len(on) if on else None) for count in space.counts}
        if name in MODED:
            modes = [config[name][0] for config in on]
            out["modes"][name] = {mode: (modes.count(mode) / len(on) if on else None) for mode in space.modes}
    return out


BEST_PLAIN = "mlp_embeddings_11"       # best model without a graph (phase 6)


def fig_fitness(history: list[dict], ga_curve: np.ndarray, random_curve: np.ndarray, band: dict, enumeration_best: float,
                out: Path, name: str = "09_fitness.png", enumerated: int = 62) -> str:
    """Left: fitness of the population per generation. Right: best fitness reached against the number of distinct
    configurations evaluated, for the genetic algorithm and the random search (its run, and the band of its resamplings)."""
    style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
    generations = [entry["generation"] for entry in history]
    left.fill_between(generations, [e["min"] for e in history], [e["best"] for e in history], color=ORANGE, alpha=0.14, linewidth=0)
    left.plot(generations, [e["mean"] for e in history], color=ORANGE, linewidth=1.5, linestyle=(0, (4, 3)))
    left.plot(generations, [e["best"] for e in history], color=ORANGE, linewidth=2, marker="o", markersize=5,
              markeredgecolor="white", markeredgewidth=1)
    last = history[-1]
    for value, label in ((last["best"], "meilleure"), (last["mean"], "moyenne"), (last["min"], "minimum")):
        left.annotate(label, (generations[-1], value), xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK_SOFT, va="center")
    left.set_xticks(generations[::max(1, -(-len(generations) // 10))])
    left.set_xlim(-0.3, generations[-1] + max(1.2, 0.2 * len(generations)))
    left.set_xlabel("génération")
    left.set_ylabel("fitness : métrique principale en validation")
    left.set_title("Population de l'algorithme génétique")

    n = np.arange(1, len(random_curve) + 1)
    right.fill_between(n, band["low"], band["high"], color=BLUE, alpha=0.14, linewidth=0, step="post")
    right.step(n, band["median"], color=BLUE, linewidth=1.2, linestyle=(0, (4, 3)), where="post")
    right.step(n, random_curve, color=BLUE, linewidth=2, where="post")
    m = np.arange(1, len(ga_curve) + 1)
    right.step(m, ga_curve, color=ORANGE, linewidth=2, where="post")
    right.axhline(enumeration_best, color=INK_SOFT, linewidth=1, linestyle=(0, (1, 2)))
    floor = min(float(np.min(band["low"])), float(ga_curve[0]), float(random_curve[0]))
    top = max(float(ga_curve[-1]), float(random_curve[-1]), enumeration_best, float(np.max(band["high"])))
    right.set_ylim(floor - 0.1 * (top - floor), top + 0.15 * (top - floor))
    right.set_xlim(1, max(len(ga_curve), len(random_curve)))
    right.set_xlabel("configurations distinctes évaluées")
    right.set_title("Meilleure fitness atteinte")
    handles = [plt.Line2D([], [], color=ORANGE, linewidth=2), plt.Line2D([], [], color=BLUE, linewidth=2),
               plt.Line2D([], [], color=BLUE, linewidth=1.2, linestyle=(0, (4, 3))),
               plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.14, linewidth=0),
               plt.Line2D([], [], color=INK_SOFT, linewidth=1, linestyle=(0, (1, 2)))]
    right.legend(handles, ["algorithme génétique (une exécution)", "recherche aléatoire (une exécution)",
                           "recherche aléatoire rééchantillonnée : médiane", f"… intervalle à {pct(band['level'], 0)}",
                           f"meilleure des {enumerated} combinaisons (énumération)"],
                 fontsize=8, loc="lower right", frameon=False)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID)
    return save(fig, out / name)


def build_report(cfg_all: dict) -> tuple[Path, list[str]]:
    cfg, han_cfg, ga_cfg = cfg_all["evaluation"], cfg_all["han"], cfg_all["ga"]
    directory = ROOT / cfg["scores_dir"]
    reports = ROOT / cfg_all["paths"]["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    ga_dir = directory / "ga"
    reference = read_json(directory / "han" / "reference.json")
    files = {method: read_json(ga_dir / name) for method, name in METHODS.items()}
    selection, retrain = read_json(ga_dir / "selection.json"), read_json(ga_dir / "retrain.json")
    estimate = read_json(ga_dir / "estimate.json")
    state = files["evolve"]
    if not all(result["complete"] for result in files.values()):
        raise SystemExit("recherches incomplètes : lancer `make ga-bg` d'abord")
    space = Space.from_config(ga_cfg["space"], cfg_all["graph"]["loader"])
    protocol = state["protocol"]
    depth, seeds = reference["depth"], reference["seeds"]
    if retrain["seeds"] != seeds or not retrain.get("complete"):
        raise SystemExit("réentraînement incomplet ou sur d'autres graines : relancer l'étape retrain")
    if any(saved.get("genes") != N_GENES for saved in (*files.values(), selection, retrain, estimate)):
        raise SystemExit("des fichiers de ga/ viennent d'un autre chromosome : les ranger et relancer `make ga-bg`")

    sets = load_eval_sets(ROOT / cfg_all["features"]["labels_dir"])
    main = pq.read_table(ROOT / cfg_all["features"]["out_dir"] / "edge_features.parquet",
                         columns=[MAIN_SET]).column(MAIN_SET).to_numpy().astype(bool)
    masks = {split: main[data.rows] for split, data in sets.items()}
    test_main = sets["test"].restrict(masks["test"])
    prevalence = {name: float(test_main.y[test_main.subset(c)].mean()) for c, name in enumerate(CATEGORY_KEYS)}
    chance = float(np.mean(list(prevalence.values())))
    draws = article_draws(sets["test"].n_articles, cfg["bootstrap_draws"], cfg["bootstrap_seed"])
    workers, level = cfg.get("bootstrap_workers", 1), cfg["confidence_level"]
    seed_tag = "__main_set_s" + "".join(str(s) for s in seeds)
    present = available_models(directory)
    row = lambda label, values: f"| {label} | " + " | ".join(values) + " |"
    signed = lambda v, digits=3: ("+" if v >= 0 else "−") + num(abs(v), digits)
    han = lambda extra="none", hops=depth: model_name(hops, extra, "han")

    base, candidate, ref_model = reference["base"], reference["candidate"], reference["reference_model"]
    pp, pp_loops, gat = han("pp"), han("pp_loops"), read_json(directory / "gat" / "selection.json")["retained_model"]
    ga_model, rs_model = retrain["methods"]["evolve"]["model"], retrain["methods"]["random"]["model"]
    floor, baseline = cfg["floor_model"], cfg["reference_model"]
    best_path = directory / "han" / "best.json"
    if not best_path.exists():
        raise SystemExit("meilleur HAN non complété : lancer `make han-best-bg` d'abord")
    closure = read_json(best_path)
    best, standard = closure["best_model"], closure["standard_model"]
    if standard != ref_model or best != han(han_cfg["best"]):
        raise SystemExit(f"`han/best.json` ({best}, {standard}) ne correspond plus à la configuration : relancer `make han-best-bg`")
    wanted = list(dict.fromkeys([ga_model, rs_model, ref_model, candidate, base, pp, pp_loops, gat, baseline, floor, best, BEST_PLAIN]))
    missing = [m for m in wanted if m not in present]
    if missing:
        raise SystemExit(f"modèles absents : {missing}")

    def run(model: str, every_seed: bool = False) -> dict[str, Any]:
        result = evaluate_model(directory, model, sets, draws, masks, "__main_set" if every_seed else seed_tag, workers,
                                None if every_seed else seeds)
        if result["meta"].get("main_set_rule") != MAIN_SET_RULE:
            raise SystemExit(f"{model} n'a pas été entraîné sur l'ensemble principal actuel")
        if not every_seed and result["seeds"] != seeds:
            raise SystemExit(f"{model} : graines {result['seeds']} au lieu de {seeds}")
        return result

    res = {m: run(m) for m in wanted}
    keys = (MAIN, *[f"auc_pr/{k}" for k in CATEGORY_KEYS])
    labels = {base: f"HAN standard, cinq relations, {depth} sauts (`{base}`)", candidate: f"HAN complet avec auto-boucles (`{candidate}`)",
              pp: f"HAN « P-P seul » (`{pp}`)", pp_loops: f"HAN « P-P seul » avec auto-boucles (`{pp_loops}`)", gat: f"GAT retenu (`{gat}`)",
              baseline: f"Gradient boosting, 11 car. (`{baseline}`, référence)", floor: f"MLP cité seul (`{floor}`, plancher)"}
    if ga_model == rs_model:
        labels[ga_model] = f"Configuration de l'algorithme génétique et de la recherche aléatoire (`{ga_model}`)"
    else:
        for model, method in ((ga_model, "l'algorithme génétique"), (rs_model, "la recherche aléatoire")):
            labels[model] = f"{labels[model]} = configuration de {method}" if model in labels else f"configuration de {method} (`{model}`)"
    labels = {m: text[0].upper() + text[1:] for m, text in labels.items()}

    def cell(model: str, key: str, split: str = "test", digits: int = 3, source: dict | None = None) -> str:
        value = (source or res)[model]["summary"][split][key]
        return f"{num(value['mean'], digits)} ± {num(value['std'], digits)}"

    def ci(model: str, key: str = MAIN, source: dict | None = None) -> str:
        low, high = interval((source or res)[model]["samples"][key], level)
        return f"[{num(low, 3)} ; {num(high, 3)}]"

    def gap(a: str, b: str, key: str = MAIN, source: dict | None = None) -> tuple[str, dict]:
        c = compare((source or res)[a]["samples"][key], (source or res)[b]["samples"][key], level)
        return f"{signed(c['difference'])} [{signed(c['low'])} ; {signed(c['high'])}]" + ("" if c["excludes_zero"] else " (n.s.)"), c

    gap_row = lambda label, a, b, source=None: row(label, [gap(a, b, key, source)[0] for key in keys])
    gap_head = ["| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |", "|---|---|---|---|---|"]
    val = lambda model: res[model]["summary"]["val"][MAIN]["mean"]
    runs = lambda model: [res[model]["meta"]["runs"][str(s)] for s in seeds if str(s) in res[model]["meta"].get("runs", {})]
    mean_of = lambda model, key: float(np.mean([r[key] for r in runs(model)]))

    # ---- step 1: the full HAN with self-loops
    assert abs(reference["val_mean"][candidate] - val(candidate)) < 1e-9 and abs(reference["val_mean"][base] - val(base)) < 1e-9
    adopted = reference["adopted"]
    full: dict[str, dict] = {}
    if adopted and len(reference.get("completed_seeds", [])) > len(seeds):
        full = {m: run(m, every_seed=True) for m in (candidate, base, gat)}
    loops_gap, loops_gat, metadata = gap(candidate, base), gap(candidate, gat), gap(candidate, pp_loops)

    # ---- searches
    history = state["history"]
    evaluations = {method: result["evaluations"] for method, result in files.items()}
    fitness_of = lambda method: [evaluations[method][key]["fitness"] for key in files[method]["order"]]
    ga_curve, random_curve = best_so_far(fitness_of("evolve")), best_so_far(fitness_of("random"))
    band = resampled_best(fitness_of("random"), ga_cfg["resampling_draws"], cfg_all["seeds"][0], ga_cfg["resampling_level"])
    enumeration = evaluations["enumeration"]
    enumeration_best = max(e["fitness"] for e in enumeration.values())
    figure = fig_fitness(history, ga_curve, random_curve, band, enumeration_best, reports / "figures", enumerated=len(enumeration))
    budget = len(files["evolve"]["order"])
    marks_of = lambda n_max: sorted({n for n in (ga_cfg["population"], n_max // 4, n_max // 2, 3 * n_max // 4, n_max) if 0 < n <= n_max})
    marks = marks_of(budget)
    last_full = [entry for entry in history if not entry["truncated"]][-1]         # generation 0 is never cut
    cut = history[-1] if history[-1]["truncated"] else None
    final, first = gene_frequencies(last_full["genomes"], space), gene_frequencies(history[0]["genomes"], space)
    # the 31 subsets of relations, without and with self-loops
    pairs = [(enumeration[config_key(config)], enumeration[config_key({**config, LOOPS: True})]) for config in relation_subsets(space)]
    loop_gaps = [with_["fitness"] - without["fitness"] for without, with_ in pairs]
    best_enumerated = max(enumeration.values(), key=lambda e: e["fitness"])
    share = lambda value: "—" if value is None else pct(value, 0)
    chosen = {method: selection["methods"][method] for method in METHODS}
    config_of = lambda method, key: next(f for f in chosen[method]["finalists"] if f["key"] == key)
    retained = {method: config_of(method, chosen[method]["chosen"]) for method in METHODS}
    raw = {method: config_of(method, chosen[method]["best_raw"]) for method in METHODS}
    records = read_records(ga_dir / "evaluations.jsonl", protocol)
    old_records = [r for r in records if r.get("first_run")]
    search_hours, first_run_hours = (sum(r["wall_seconds"] for r in rs) / 3600 for rs in (records, old_records))
    retrain_hours = sum(run_["seconds"] for m in {ga_model, rs_model} if retrain_trained(retrain, m) for run_ in runs(m)) / 3600
    loops_hours = sum(r["seconds"] for r in res[candidate]["meta"]["runs"].values()) / 3600
    announced = ga_cfg["announced_hours"]
    same_config = retained["evolve"]["key"] == retained["random"]["key"]
    compared = (ref_model, pp, pp_loops, gat)
    ga_gaps = {other: gap(ga_model, other) if ga_model != other else None for other in compared}
    text_gap = lambda other: f"identique à `{other}`" if ga_gaps[other] is None else ga_gaps[other][0]
    is_random = lambda other: other == rs_model and rs_model != ga_model
    named = lambda other: f"`{other}`" + (" (aussi la configuration de la recherche aléatoire)" if is_random(other) else "")
    # one line of gaps per compared model; the configuration of the random search has its own line unless it is one of them
    gap_lines = [(("HAN standard " if other == ref_model else "") + (f"(`{other}`)" if other == ref_model else f"`{other}`")
                  + (" = configuration de la recherche aléatoire" if is_random(other) else ""), other) for other in compared]
    if rs_model not in compared:
        gap_lines.append((f"recherche aléatoire (`{rs_model}`)", rs_model))

    # ---- closure of the phase: every seed of each model; the best HAN against the standard HAN and the main model
    every = cfg_all["seeds"]
    closing = {m: run(m, every_seed=True) for m in dict.fromkeys([gat, best, ga_model, standard, BEST_PLAIN, baseline, floor])}
    uneven = [m for m in (best, standard, gat) if closing[m]["seeds"] != every]
    if uneven:
        raise SystemExit(f"{uneven} : il faut les graines {every} pour les écarts de la clôture")
    final_labels = {ga_model: f"Configuration de l'algorithme génétique (`{ga_model}`)", gat: f"GAT retenu, modèle principal (`{gat}`)",
                    standard: f"HAN standard, cinq relations (`{standard}`)", BEST_PLAIN: f"MLP embeddings + 11 car. (`{BEST_PLAIN}`)",
                    baseline: labels[baseline], floor: labels[floor]}
    final_labels[best] = f"**Meilleur HAN** : « P-P seul » avec auto-boucles (`{best}`)" if best == pp_loops else f"**Meilleur HAN** (`{best}`)"
    fewer = [m for m in closing if len(closing[m]["seeds"]) < len(every)]
    decided, completed = closure["decision"], closure["every_seed"]
    added = [s for s in every if s not in decided["seeds"]]
    added_minutes = sum(closing[best]["meta"]["runs"][str(s)]["seconds"] for s in added) / 60
    beyond = lambda part: "au-delà de la tolérance" if part["beyond_tolerance"] else "**sous la tolérance**"
    closure_row = lambda part: row(str(part["seeds"]), [
        " / ".join(num(v, 4) for v in part["val"][best]), " / ".join(num(v, 4) for v in part["val"][standard]),
        num(part["val_mean"][best], 4), num(part["val_mean"][standard], 4), signed(part["difference"], 4), num(part["tolerance"], 4),
        "oui" if part["beyond_tolerance"] else "**non**"])

    conclusions = [
        (f"**HAN complet avec auto-boucles (`{candidate}`)** : validation {num(val(candidate), 4)} contre {num(val(base), 4)} pour "
         f"`{base}` (écart {signed(reference['difference'], 4)}, tolérance entre graines {num(reference['tolerance'], 4)}) : "
         + (f"**il remplace `{base}`**, complété à {len(reference.get('completed_seeds', seeds))} graines."
            if adopted else f"**il ne remplace pas `{base}`**, qui reste le HAN standard à cinq relations.")
         + f" Sur le test : {loops_gap[0]} sur `{base}`, {loops_gat[0]} sur `{gat}`."),
        (f"**Apport des métadonnées avec auto-boucles** (`{candidate}` − `{pp_loops}`, {depth} sauts, graines {seeds}) : {metadata[0]}."),
        (f"**Auto-boucles selon les relations** (énumération, 1 saut, fitness sur {len(state['seeds'])} graines) : sur les "
         f"{len(pairs)} combinaisons de relations, les auto-boucles font mieux dans {sum(g > 0 for g in loop_gaps)} ; écart moyen "
         f"{signed(float(np.mean(loop_gaps)), 4)}, de {signed(min(loop_gaps), 4)} à {signed(max(loop_gaps), 4)}. Meilleure des "
         f"{len(enumeration)} : {describe(best_enumerated['config'])} ({num(enumeration_best, 4)})."),
        (f"**Algorithme génétique** (12 gènes, auto-boucles comprises) : {budget} configurations distinctes en {len(history)} "
         f"générations de {ga_cfg['population']} individus"
         + (f" (la dernière coupée à {cut['size']} individus, budget atteint)" if cut else "")
         + f" ; meilleure fitness {num(float(ga_curve[-1]), 4)} ; recherche aléatoire avec le même nombre de configurations "
         f"({len(files['random']['order'])}) : {num(float(random_curve[-1]), 4)} ; meilleure des {len(enumeration)} combinaisons : "
         f"{num(enumeration_best, 4)}. Chaque méthode n'a tourné qu'une fois : ces écarts n'ont pas d'intervalle."),
        (f"**Configurations retenues** (finalistes sur {len(selection['seeds'])} graines, la plus légère à moins de la tolérance de la "
         f"meilleure) : algorithme génétique : {describe(retained['evolve']['config'])} ; recherche aléatoire : "
         f"{describe(retained['random']['config'])}" + (" (la même)." if same_config else ".")),
        (f"**Sur le test, à {depth} sauts** : configuration de l'algorithme génétique (`{ga_model}`) {cell(ga_model, MAIN)} "
         f"{ci(ga_model)} ; écart avec le HAN standard ({named(ref_model)}) : {text_gap(ref_model)} ; avec {named(pp)} : {text_gap(pp)} ; "
         f"avec {named(pp_loops)} : {text_gap(pp_loops)} ; avec `{gat}` : {text_gap(gat)}"
         + (f" ; avec la configuration de la recherche aléatoire (`{rs_model}`, {cell(rs_model, MAIN)}) : {gap(ga_model, rs_model)[0]}"
            if rs_model not in (ga_model, *compared) else "") + "."),
        (f"**Clôture (décisions de l'utilisateur)** : `{best}` est le **meilleur HAN** : validation {num(decided['val_mean'][best], 4)} "
         f"contre {num(decided['val_mean'][standard], 4)} pour `{standard}` sur les graines {decided['seeds']} (écart "
         f"{signed(decided['difference'], 4)}, {beyond(decided)} de {num(decided['tolerance'], 4)}) ; complété à {len(every)} graines : "
         f"{num(completed['val_mean'][best], 4)} contre {num(completed['val_mean'][standard], 4)} (écart "
         f"{signed(completed['difference'], 4)}, {beyond(completed)} de {num(completed['tolerance'], 4)}). Sur le test, "
         f"{len(every)} graines : {cell(best, MAIN, source=closing)} {ci(best, source=closing)}, soit {gap(best, standard, source=closing)[0]} "
         f"sur `{standard}`, qui reste dans les tableaux comme HAN standard à cinq relations, et {gap(best, gat, source=closing)[0]} "
         f"par rapport à `{gat}`, qui reste le modèle principal. Pas de nouvelle recherche génétique."),
    ]

    def test_rows(models: list[str], source: dict | None = None, names: dict | None = None) -> list[str]:
        return [row((names or labels)[m], [str(len((source or res)[m]["seeds"])), cell(m, MAIN, "val", 4, source), f"**{cell(m, MAIN, source=source)}**",
                                ci(m, source=source), *[f"{cell(m, f'auc_pr/{k}', source=source)} {ci(m, f'auc_pr/{k}', source)}"
                                                        for k in CATEGORY_KEYS]]) for m in models]

    test_head = [("| Modèle | Graines | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile "
                  "| AUC-PR dur | AUC-PR tres_dur |"), "|" + "---|" * 8]
    chance_row = row("Hasard", ["", "", num(chance, 3), "", *[num(prevalence[k], 3) for k in CATEGORY_KEYS]])

    def finalist_rows(method: str) -> list[str]:
        entry = chosen[method]
        return [row(f"`{f['key']}`", [describe(f["config"]), num(f["search_fitness"], 4), f"{num(f['fitness'], 4)} ± {num(f['std'], 4)}",
                                      str(round(f["message_edges_per_batch"])), "oui" if f["key"] in entry["within_tolerance"] else "non",
                                      ("**retenue**" if f["key"] == entry["chosen"] else "")
                                      + (" meilleure moyenne" if f["key"] == entry["best_raw"] else "")])
                for f in sorted(entry["finalists"], key=lambda f: -f["fitness"])]

    def cost_row(label: str, model: str, config: dict | None) -> str:
        one_hop = next((e for by in evaluations.values() for e in by.values() if config is not None and e["config"] == config), None)
        return row(label, [describe(config) if config else "", f"{num(one_hop['epoch_seconds'], 1)} s" if one_hop else "",
                           str(round(one_hop["message_edges_per_batch"])) if one_hop else "",
                           f"{num(one_hop['peak_gpu_mib'] / 1024, 1)} Gio" if one_hop else "",
                           f"{num(mean_of(model, 'epoch_seconds'), 1)} s", str(round(mean_of(model, "message_edges_per_batch"))),
                           f"{num(max(r['peak_gpu_mib'] for r in runs(model)) / 1024, 1)} Gio",
                           f"{num(sum(r['seconds'] for r in runs(model)) / 60, 1)} min"])

    cost_models: dict[str, dict] = {}                      # models at the retained depth -> their configuration
    for model, config in ((ga_model, retained["evolve"]["config"]), (rs_model, retained["random"]["config"]),
                          (base, default_config(space)), (candidate, default_config(space, self_loops=True)),
                          (pp, default_config(space, ("references", "cited_by"))),
                          (pp_loops, default_config(space, ("references", "cited_by"), True))):
        if model in res:
            cost_models.setdefault(model, config)
    lines = [
        "# Phase 9 — algorithme génétique",
        "",
        (f"Rapport généré par `citation_relevance.eval.report_genetic` le {now()}, à partir des scores de `{cfg['scores_dir']}/`, de "
         "`han/reference.json` et des fichiers de `ga/`. Aucun modèle n'est réentraîné pour produire ce rapport."),
        "",
        (f"Ensemble principal ; graines {seeds} pour les modèles comparés à {depth} sauts ; écarts par bootstrap apparié sur les articles "
         f"citants du test ({cfg['bootstrap_draws']} tirages, intervalles à {pct(level, 0)}, « n.s. » : l'intervalle contient zéro). "
         "**Toutes les décisions et toute la recherche se font sur la validation** ; le test n'est lu que pour les modèles "
         f"entraînés à {depth} sauts."),
        "",
        "## Conclusions",
        "",
        *[f"- {c}" for c in conclusions],
        "",
        "## Mises en garde",
        "",
        ("- **Chaque méthode n'a tourné qu'une fois** (une seule graine de recherche) : l'écart entre l'algorithme génétique et la "
         "recherche aléatoire n'a pas d'intervalle et ne permet pas de dire que l'une est meilleure que l'autre."),
        (f"- **La fitness est mesurée à {protocol['hops']} saut, entraînement raccourci** ({pct(protocol['train_fraction'], 0)} du train, "
         f"{protocol['max_epochs']} époques au plus), alors que le résultat final est à {depth} sauts, où l'apport des métadonnées était "
         "nul en phase 8 (+0,000 [−0,002 ; +0,002]) : une configuration qui gagne à 1 saut peut ne rien gagner à "
         f"{depth} sauts."),
        ("- Les écarts de fitness entre bonnes configurations sont de l'ordre de l'écart-type entre graines : c'est pourquoi les "
         f"finalistes sont réévalués sur {len(selection['seeds'])} graines et que la configuration retenue est la plus légère à moins "
         "de la tolérance de la meilleure."),
        "",
        "## 1. HAN complet avec auto-boucles",
        "",
        (f"`{candidate}` : les cinq relations, une auto-boucle dans chacune (Wang et al., 2019, définition 3.3), {depth} sauts, "
         f"hyperparamètres de la recherche du HAN, mêmes mini-lots que `{base}`. Règle fixée avant le lancement : il remplace "
         f"`{base}` s'il le dépasse en validation de plus que la tolérance entre graines (le plus grand des deux écarts-types)."),
        "",
        "| Modèle | Validation par graine | Moyenne | Écart-type |",
        "|---|---|---|---|",
        *[row(f"`{m}`", [" / ".join(num(v, 4) for v in reference["val"][m]), num(np.mean(reference["val"][m]), 4),
                         num(np.std(reference["val"][m]), 4)]) for m in (candidate, base)],
        "",
        (f"Écart {signed(reference['difference'], 4)}, tolérance {num(reference['tolerance'], 4)} : **"
         + (f"`{candidate}` remplace `{base}`" if adopted else f"`{candidate}` ne remplace pas `{base}`") + "**."),
        "",
        *test_head,
        *test_rows([candidate, base, pp_loops, gat]),
        "",
        f"Écarts sur le test, graines {seeds}, bootstrap apparié :",
        "",
        *gap_head,
        gap_row(f"`{candidate}` − `{base}`", candidate, base),
        gap_row(f"`{candidate}` − `{gat}`", candidate, gat),
        gap_row(f"**Apport des métadonnées** : `{candidate}` − `{pp_loops}`", candidate, pp_loops),
        gap_row(f"Pour mémoire, sans auto-boucles : `{base}` − `{gat}`", base, gat),
        *(["", f"Sur les {len(full[candidate]['seeds'])} graines :", "", *test_head, *test_rows([candidate, base, gat], full), "", *gap_head,
           gap_row(f"`{candidate}` − `{base}`", candidate, base, full), gap_row(f"`{candidate}` − `{gat}`", candidate, gat, full)] if full else []),
        "",
        "## 2. Algorithme génétique : protocole",
        "",
        (f"- **Chromosome** ({N_GENES} gènes, {len(all_configurations(space))} configurations distinctes) : cinq relations actives ou non (au moins "
         f"une) ; nombre de voisins ({', '.join(str(c) for c in space.counts)}) pour « cité par » (citants tirés au premier saut), "
         f"P-A-P, P-S-P et P-T-P (voisins gardés par article) ; choix des voisins de P-S-P et P-T-P "
         f"({' ou '.join(MODE_FR[m] for m in space.modes)} par cosinus SPECTER2) ; **auto-boucles** ou non, dans toutes les relations "
         "actives (Wang et al., 2019, définition 3.3) : l'étape 1 et la phase 8b montrent que leur effet dépend des relations lues, "
         "elles sont donc un gène et non un réglage. Les références sortantes sont toutes gardées. Les k "
         "voisins sont les k premiers des fichiers de la phase 5 et de la phase 8b : aucun graphe n'est reconstruit, la visibilité "
         "est celle des vues."),
        (f"- **Fitness** : métrique principale sur la validation de l'ensemble principal, {protocol['hops']} saut, "
         f"{pct(protocol['train_fraction'], 0)} du train, "
         f"{protocol['max_epochs']} époques au plus, patience {protocol['patience']} ; moyenne de {len(state['seeds'])} graines "
         f"({state['seeds']}), les mêmes pour tous. Le test n'est jamais chargé. Chaque entraînement est mis en cache : "
         f"{len(records)} entraînements pour {len({r['key'] for r in records})} configurations en tout, dont {len(old_records)} "
         "entraînements sans auto-boucles faits par le premier lancement (annexe) et réutilisés tels quels."),
        (f"- **Algorithme** (DEAP) : population {ga_cfg['population']}, élitisme {ga_cfg['elite']}, tournoi de taille "
         f"{ga_cfg['tournament']}, croisement uniforme (p = {num(ga_cfg['crossover_probability'], 1)}), mutation de chaque gène avec "
         f"p = {ga_cfg['mutations_per_genome']}/{N_GENES}. Il continue jusqu'à {ga_cfg['budget']} configurations distinctes évaluées "
         f"(la génération qui atteint ce budget est coupée : les individus qui demanderaient une configuration de plus sont écartés), "
         f"avec un plafond de {ga_cfg['max_generations']} générations. **Réalisé : {budget} configurations distinctes en "
         f"{len(history)} générations**" + (f", la dernière coupée à {cut['size']} individus." if cut else ".")),
        (f"- **Recherche aléatoire** : même loi de tirage que la génération 0, {len(files['random']['order'])} configurations distinctes "
         "(le nombre évalué par l'algorithme), même fitness."),
        (f"- **Énumération** : les 31 combinaisons de relations avec les voisins par défaut (hasard, 20 voisins, 10 citants), sans puis "
         f"avec auto-boucles ({len(enumeration)} configurations)."),
        "",
        "## 3. Fitness par génération",
        "",
        *generation_table(history, row),
        *([(f"La génération {cut['generation']} est coupée à {cut['size']} individus : le budget de {ga_cfg['budget']} configurations "
            "distinctes y est atteint."), ""] if cut else []),
        f"![Fitness de l'algorithme génétique et de la recherche aléatoire](figures/{figure})",
        "",
        ("Meilleure fitness atteinte après n configurations distinctes. Pour la recherche aléatoire, la médiane et l'intervalle à "
         f"{pct(band['level'], 0)} viennent de {band['draws']} rééchantillonnages (avec remise) de ses {len(random_curve)} évaluations : "
         "ils disent ce qu'une autre recherche aléatoire, tirée parmi les mêmes configurations, aurait atteint. L'algorithme génétique "
         "n'a qu'une exécution."),
        "",
        f"| n | Algorithme génétique | Recherche aléatoire, son exécution | Recherche aléatoire, médiane | Intervalle à {pct(band['level'], 0)} |",
        "|---|---|---|---|---|",
        *[row(str(n), [num(float(ga_curve[n - 1]), 4), num(float(random_curve[n - 1]), 4), num(band["median"][n - 1], 4),
                       f"[{num(band['low'][n - 1], 4)} ; {num(band['high'][n - 1], 4)}]"]) for n in marks],
        "",
        "## 4. Fréquence de chaque gène dans la population finale",
        "",
        (f"Population de la génération {last_full['generation']} ({final['n']} individus), "
         + ("dernière génération complète, " if cut else "") + "à côté de la génération 0 (tirage "
         "uniforme). Le nombre de voisins et le mode ne sont comptés que chez les individus où la relation est active : ailleurs "
         "le gène est muet."),
        "",
        "| Relation | Active, génération 0 | Active, population finale | " + " | ".join(f"{c} voisins" for c in space.counts) + " | "
        + " | ".join(MODE_FR[m] for m in space.modes) + " |",
        "|---|---|---|" + "---|" * (len(space.counts) + len(space.modes)),
        *[row(RELATION_FR[name], [share(first["relations"][name]), share(final["relations"][name]),
                                  *[share(final["counts"][name][str(c)]) if name in final["counts"] else "" for c in space.counts],
                                  *[share(final["modes"][name][m]) if name in final["modes"] else "" for m in space.modes]])
          for name in RELATIONS],
        row("**Auto-boucles**", [share(first[LOOPS]), share(final[LOOPS]), *[""] * (len(space.counts) + len(space.modes))]),
        "",
        f"## 5. Énumération des 31 combinaisons, sans et avec auto-boucles ({len(enumeration)} configurations)",
        "",
        (f"Voisins par défaut ; fitness sur {len(state['seeds'])} graines, 1 saut ; lignes rangées par la meilleure des deux fitness. "
         "Écart = avec − sans auto-boucles ; il n'a pas d'intervalle (deux graines), et l'écart-type entre graines donne son ordre de "
         "grandeur. Les arêtes de messages sont comptées hors auto-boucles : elles sont les mêmes des deux côtés."),
        "",
        ("| Rang | Relations | Fitness sans auto-boucles | Fitness avec auto-boucles | Écart | Écart-type entre graines (sans / avec) "
         "| Arêtes de messages par mini-lot | Durée d'une époque (sans / avec) |"),
        "|---|---|---|---|---|---|---|---|",
        *[row(str(i + 1), [" + ".join(RELATION_FR[name] for name in active(without["config"])), num(without["fitness"], 4),
                           num(with_["fitness"], 4), signed(with_["fitness"] - without["fitness"], 4),
                           f"{num(without['std'], 4)} / {num(with_['std'], 4)}", str(round(without["message_edges_per_batch"])),
                           f"{num(without['epoch_seconds'], 1)} s / {num(with_['epoch_seconds'], 1)} s"])
          for i, (without, with_) in enumerate(sorted(pairs, key=lambda pair: -max(pair[0]["fitness"], pair[1]["fitness"])))],
        "",
        (f"Les auto-boucles font mieux dans {sum(g > 0 for g in loop_gaps)} combinaisons sur {len(pairs)} ; écart moyen "
         f"{signed(float(np.mean(loop_gaps)), 4)}. Selon que la relation « cité par » est lue ou non : "
         + " ; ".join(f"{label} : {signed(float(np.mean(values)), 4)} ({len(values)} combinaisons)" for label, values in (
             ("avec « cité par »", [g for g, (w, _) in zip(loop_gaps, pairs, strict=True) if w["config"]["cited_by"] is not None]),
             ("sans « cité par »", [g for g, (w, _) in zip(loop_gaps, pairs, strict=True) if w["config"]["cited_by"] is None])))
         + "."),
        "",
        "## 6. Finalistes et configurations retenues",
        "",
        (f"Les {selection['finalists_per_method']} meilleures configurations de chaque méthode sont réévaluées sur les graines "
         f"{selection['seeds']} (même protocole, validation). Règle, la même pour toutes les méthodes : parmi les finalistes dont la "
         "moyenne est à moins de la tolérance entre graines de la meilleure (son écart-type), on retient celle qui a le moins "
         "d'arêtes de messages par mini-lot. Les arêtes de messages sont celles du mini-lot échantillonné, **hors auto-boucles** "
         "(ajoutées ensuite dans le modèle) : deux configurations qui ne diffèrent que par les auto-boucles sont à égalité et "
         "départagées par leur moyenne."),
        "",
        "| Méthode | Meilleure moyenne brute | Tolérance | Configuration retenue | Sa moyenne | Ses arêtes de messages |",
        "|---|---|---|---|---|---|",
        *[row(METHOD_FR[method], [f"{num(chosen[method]['best_raw_fitness'], 4)} (`{chosen[method]['best_raw']}`)",
                                  num(chosen[method]["tolerance"], 4), f"`{chosen[method]['chosen']}`",
                                  num(chosen[method]["chosen_fitness"], 4), str(round(chosen[method]["chosen_message_edges_per_batch"]))])
          for method in ("evolve", "random", "enumeration")],
        "",
        *[line for method in ("evolve", "random", "enumeration") for line in (
            f"**{METHOD_FR[method]}** :", "",
            f"| Configuration | Relations et voisins | Fitness à la recherche ({len(state['seeds'])} graines) | Fitness sur {len(selection['seeds'])} graines | Arêtes de messages par mini-lot | À moins de la tolérance | |",
            "|---|---|---|---|---|---|---|", *finalist_rows(method), "")],
        f"## 7. Résultats sur le test, {depth} sauts",
        "",
        (f"Configurations retenues réentraînées à {depth} sauts, entraînement complet, graines {seeds}"
         + (" ; l'algorithme génétique et la recherche aléatoire ont retenu la même configuration, entraînée une seule fois" if same_config else "")
         + "".join(f" ; la configuration de {'l’algorithme génétique' if method == 'evolve' else 'la recherche aléatoire'} est le modèle "
                   f"`{entry['model']}` déjà entraîné" for method, entry in retrain["methods"].items()
                   if not entry["train"] and entry["same_as"] not in retrain["methods"]) + "."),
        "",
        *test_head,
        *test_rows(list(dict.fromkeys([ga_model, rs_model, ref_model, base, candidate, pp, pp_loops, gat, baseline, floor]))),
        chance_row,
        "",
        "## 8. Écarts de la configuration retenue, bootstrap apparié",
        "",
        f"Graines {seeds} des deux côtés ; écart = premier modèle − second.",
        "",
        *gap_head,
        *[gap_row(f"Algorithme génétique − {label}", ga_model, other) if ga_model != other
          else row(f"Algorithme génétique − {label}", ["même modèle", "", "", ""]) for label, other in gap_lines],
        *([gap_row(f"Recherche aléatoire − HAN standard (`{ref_model}`)", rs_model, ref_model)] if rs_model not in (ref_model, ga_model) else []),
        "",
        "## 9. Coût de chaque configuration",
        "",
        f"À 1 saut : mesure de la fitness ({pct(protocol['train_fraction'], 0)} du train). À {depth} sauts : entraînement complet, lot de {han_cfg['batch_size']}.",
        "",
        (f"| Modèle | Relations et voisins | Époque, 1 saut | Arêtes de messages, 1 saut | Pic de mémoire, 1 saut | Époque, {depth} sauts "
         f"| Arêtes de messages, {depth} sauts | Pic de mémoire, {depth} sauts | Durée des entraînements, {depth} sauts |"),
        "|" + "---|" * 9,
        *[cost_row(f"`{model}`", model, config) for model, config in cost_models.items()],
        "",
        "## 10. Clôture : meilleur HAN et tableau final",
        "",
        (f"Décisions de l'utilisateur à la clôture de la phase : **`{best}` est le meilleur HAN** ; `{standard}` reste dans les tableaux "
         f"comme HAN standard à cinq relations ; `{gat}` reste le modèle principal ; pas de nouvelle recherche génétique. `{best}` "
         f"a été complété à {len(every)} graines (graines {added} ajoutées, mêmes hyperparamètres ; les graines déjà entraînées sont gardées)."),
        "",
        f"Validation, métrique principale, `{best}` contre `{standard}` ; tolérance = le plus grand des deux écarts-types entre graines :",
        "",
        (f"| Graines | `{best}` par graine | `{standard}` par graine | Moyenne `{best}` | Moyenne `{standard}` | Écart | Tolérance "
         "| Au-delà de la tolérance |"),
        "|" + "---|" * 8,
        closure_row(decided),
        closure_row(completed),
        "",
        *([(f"**À signaler** : sur les {len(every)} graines, l'écart de validation n'est plus au-delà de la tolérance ; la décision, "
            "prise sur les graines de la première ligne, n'est pas modifiée."), ""] if not completed["beyond_tolerance"] else []),
        ("Test de l'ensemble principal, **toutes les graines de chaque modèle**"
         + (" (" + ", ".join(f"`{m}` n'en a que {len(closing[m]['seeds'])}" for m in fewer) + ")" if fewer else "") + " :"),
        "",
        *test_head,
        *test_rows(list(closing), closing, final_labels),
        chance_row,
        "",
        f"Écarts sur le test, graines {every} des deux côtés, bootstrap apparié :",
        "",
        *gap_head,
        gap_row(f"Meilleur HAN (`{best}`) − HAN standard (`{standard}`)", best, standard, closing),
        gap_row(f"Meilleur HAN (`{best}`) − modèle principal (`{gat}`)", best, gat, closing),
        "",
        "## Durées",
        "",
        (f"**Second lancement** (12 gènes, celui de ce rapport) : durée mesurée par l'étape `estimate` avant de lancer : "
         f"{num(estimate['hours']['expected']['total_hours'], 1)} heures attendues, {num(estimate['hours']['max']['total_hours'], 1)} au pire, "
         f"sous la limite de {ga_cfg['max_hours']} heures, qui porte sur ce lancement seul (décision du 2026-12-01). "
         f"**Consommé : {num(search_hours - first_run_hours + retrain_hours, 1)} heures** de calcul sur le GPU "
         f"({num(search_hours - first_run_hours, 1)} pour ses {len(records) - len(old_records)} entraînements à 1 saut, "
         f"{num(retrain_hours, 1)} pour le réentraînement à {depth} sauts)."),
        "",
        (f"**Premier lancement** (11 gènes, sans auto-boucles ; durée annoncée le 2026-11-30 : {num(announced['expected'], 1)} heures "
         f"attendues, {num(announced['max'], 1)} au pire) : {num(first_run_hours, 1)} heures pour {len(old_records)} entraînements, puis "
         "arrêté à l'étape des finalistes quand les auto-boucles sont devenues un gène. Ses entraînements sont ceux de configurations "
         "sans auto-boucles et servent de cache au second lancement. Les deux lancements ensemble : "
         f"{num(search_hours + retrain_hours, 1)} heures ({len(records)} entraînements à 1 saut et le réentraînement) ; avec le premier, "
         f"la mesure donnait {num(estimate['hours']['expected']['with_first_run'], 1)} heures attendues et "
         f"{num(estimate['hours']['max']['with_first_run'], 1)} au pire."),
        "",
        (f"L'étape 1 (`{candidate}`, {len(res[candidate]['meta']['runs'])} graines) a pris {num(loops_hours, 1)} heures. Le complément "
         f"de `{best}` à la clôture (graines {added}) a pris {num(added_minutes, 1)} minutes."),
        "",
        (f"Plafond de mémoire GPU : {cfg_all['graph']['loader']['gpu_memory_cap_gib']} Gio, vérifiés libres avant chaque étape. "
         "Tous les traitements ont tourné détachés du terminal."),
        "",
        *first_run_annex(ga_dir / ga_cfg["first_run_dir"], cfg_all, reports / "figures", row, marks_of),
        "## Référence",
        "",
        ("Wang, X. et al. (2019). *Heterogeneous Graph Attention Network*. The World Wide Web Conference (WWW '19). "
         "arXiv:1903.07293."),
        "",
    ]
    path = reports / "09_genetic.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    write_json_atomic(ga_dir / "report_summary.json", {
        "generated": now(), "seeds": seeds, "depth": depth, "reference": reference, "chance_auc_pr": prevalence,
        "models": {m: {"val": r["summary"]["val"], "test": r["summary"]["test"], "interval_main": interval(r["samples"][MAIN], level)}
                   for m, r in res.items()},
        "loops": {"minus_base": {key: gap(candidate, base, key)[1] for key in keys},
                  "minus_gat": {key: gap(candidate, gat, key)[1] for key in keys},
                  "metadata_gain": {key: gap(candidate, pp_loops, key)[1] for key in keys}},
        "search": {"budget": budget, "generations": len(history), "last_generation_size": history[-1]["size"], "best": {"evolve": float(ga_curve[-1]), "random": float(random_curve[-1]), "enumeration": enumeration_best},
                   "random_resampled": band, "gene_frequencies": {"first": first, "final": final}},
        "retained": {method: {"key": retained[method]["key"], "config": retained[method]["config"], "fitness": retained[method]["fitness"],
                              "best_raw": raw[method]["key"], "best_raw_fitness": raw[method]["fitness"]} for method in METHODS},
        "retrained": retrain["methods"],
        "gaps": {f"{ga_model}_minus_{other}": {key: gap(ga_model, other, key)[1] for key in keys}
                 for other in (*compared, rs_model) if other != ga_model},
        "closure": {"best_model": best, "standard_model": standard, "main_model": gat, "validation": closure,
                    "models": {m: {"seeds": r["seeds"], "val": r["summary"]["val"], "test": r["summary"]["test"],
                                   "interval_main": interval(r["samples"][MAIN], level)} for m, r in closing.items()},
                    "gaps": {f"{best}_minus_{other}": {key: gap(best, other, key, closing)[1] for key in keys} for other in (standard, gat)},
                    "added_seeds": added, "added_minutes": added_minutes},
        "self_loops_in_enumeration": {"gaps": loop_gaps, "mean": float(np.mean(loop_gaps)), "better": sum(g > 0 for g in loop_gaps)},
        "hours": {"search": search_hours, "first_run": first_run_hours, "retrain": retrain_hours, "loops": loops_hours,
                  "announced": announced}})
    return path, conclusions


def generation_table(history: list[dict], row: Any) -> list[str]:
    """One line per generation of a run of the genetic algorithm."""
    head = ("| Génération | Individus | Meilleure | Moyenne | Minimum | Configurations distinctes dans la population | Nouvelles évaluations "
            "| Évaluations cumulées | Meilleur individu |")
    return [head, "|" + "---|" * 9,
            *[row(str(e["generation"]), [str(e.get("size", len(e["genomes"]))), num(e["best"], 4), num(e["mean"], 4), num(e["min"], 4),
                                         str(e["distinct_in_population"]), str(e["new_evaluations"]), str(e["distinct_evaluations"]),
                                         f"`{e['best_key']}`"]) for e in history], ""]


def first_run_annex(directory: Path, cfg_all: dict, figures: Path, row: Any, marks_of: Any) -> list[str]:
    """Appendix: the first run of the genetic algorithm and of the random search, made when the self-loops were a
    setting (off) and not a gene, and stopped before its finalists. Empty when its files are not there."""
    paths = {method: directory / name for method, name in METHODS.items()}
    if not all(path.exists() for path in paths.values()):
        return []
    ga_cfg = cfg_all["ga"]
    files = {method: read_json(path) for method, path in paths.items()}
    history = files["evolve"]["history"]
    fitness_of = lambda method: [files[method]["evaluations"][key]["fitness"] for key in files[method]["order"]]
    ga_curve, random_curve = best_so_far(fitness_of("evolve")), best_so_far(fitness_of("random"))
    band = resampled_best(fitness_of("random"), ga_cfg["resampling_draws"], cfg_all["seeds"][0], ga_cfg["resampling_level"])
    enumeration = files["enumeration"]["evaluations"]
    enumeration_best = max(e["fitness"] for e in enumeration.values())
    figure = fig_fitness(history, ga_curve, random_curve, band, enumeration_best, figures, "09_fitness_first_run.png", len(enumeration))
    genes = len(history[0]["genomes"][0])
    return [
        "## Annexe : premier lancement, sans le gène des auto-boucles",
        "",
        (f"Avant que les auto-boucles deviennent un gène, l'algorithme génétique et la recherche aléatoire ont tourné une première fois "
         f"sur le chromosome à {genes} gènes, toutes les configurations étant sans auto-boucles (décision de l'étape 1 appliquée comme "
         f"un réglage) : {len(history)} générations, {len(ga_curve)} configurations distinctes pour l'algorithme, {len(random_curve)} pour "
         f"la recherche aléatoire, fitness sur {len(files['evolve']['seeds'])} graines, même protocole. Ce lancement a été arrêté à "
         "l'étape des finalistes : aucune configuration n'y est retenue ni réentraînée."),
        "",
        ("**C'est une seconde exécution de chaque méthode, sur le sous-espace sans auto-boucles**, avec d'autres tirages : elle ne se "
         "compare pas point par point au lancement principal (espace deux fois plus petit, budget plus court), et ses configurations "
         "font partie de l'espace du lancement principal."),
        "",
        *generation_table(history, row),
        f"![Premier lancement : fitness de l'algorithme génétique et de la recherche aléatoire](figures/{figure})",
        "",
        f"| n | Algorithme génétique | Recherche aléatoire, son exécution | Recherche aléatoire, médiane | Intervalle à {pct(band['level'], 0)} |",
        "|---|---|---|---|---|",
        *[row(str(n), [num(float(ga_curve[n - 1]), 4), num(float(random_curve[n - 1]), 4), num(band["median"][n - 1], 4),
                       f"[{num(band['low'][n - 1], 4)} ; {num(band['high'][n - 1], 4)}]"])
          for n in marks_of(min(len(ga_curve), len(random_curve)))],
        "",
        (f"Meilleure fitness : {num(float(ga_curve[-1]), 4)} pour l'algorithme (`{files['evolve']['order'][int(np.argmax(fitness_of('evolve')))]}`), "
         f"{num(float(random_curve[-1]), 4)} pour la recherche aléatoire "
         f"(`{files['random']['order'][int(np.argmax(fitness_of('random')))]}`), {num(enumeration_best, 4)} pour la meilleure des "
         f"{len(enumeration)} combinaisons sans auto-boucles."),
        "",
    ]


def retrain_trained(retrain: dict, model: str) -> bool:
    """Whether a model was trained by the retraining step (and not a model of an earlier phase)."""
    return any(entry["train"] and entry["model"] == model for entry in retrain["methods"].values())


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    path, conclusions = build_report(load_config())
    print(f"rapport -> {path.relative_to(ROOT)}")
    for conclusion in conclusions:
        print(" -", conclusion)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
