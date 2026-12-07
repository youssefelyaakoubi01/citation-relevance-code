"""Numbers of the text of the article: one LaTeX macro per value, each followed by the file it is read in.

The text never holds a typed number (rule 9; `lint.typed_numbers` checks it): it uses the macros of
paper/generated/numbers.tex. The first set was written with the skeleton; each writing phase adds the values its
section quotes (phase R1: depth, HAN, attention seed by seed, search, subgroups, cost; phase R2: extraction, matching,
main set and its controls, citing papers, embeddings, sampling, hyperparameters, rules of selection; phase R3:
precision among the most suspect references, residual signal of the number of citing works, effect of each relation
in the enumeration, Standard HAN with self-loops, range of the shared author; phase R7: controls of phase 11, that is
what the structure counts and message passing add in both orders, the models that read one end of an edge, the
variation between seeds, and the values the cold review asked for).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import pairwise
from statistics import fmean
from typing import Any

from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN
from citation_relevance.paper.attention import pairs_spread, spread
from citation_relevance.paper.latex import (
    CATEGORY_NAMES,
    MODEL_NAMES,
    bracket,
    count,
    delta,
    number,
    share,
    stem,
)
from citation_relevance.paper.sources import DEPTH_SEEDS, Sources

CATS = list(CATEGORY_KEYS)
SPLITS = {"train": "Train", "val": "Val", "test": "Test"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December")
HEADER = ("% Written by citation_relevance.paper.build from the result files and the configuration.\n"
          "% Do not edit by hand: every macro is followed by the file its value is read in.\n")
Values = dict[str, str]


def ensure(text: str) -> str:
    """A signed value or an interval of signed values: typeset as math wherever the macro is used."""
    return rf"\ensuremath{{{text}}}"


def category(name: str) -> str:
    return stem(CATEGORY_NAMES[name])


def gap_values(name: str, gap: dict[str, Any], digits: int = 3) -> Values:
    """Macros of a paired difference: one comparison (main metric) or one comparison per key."""
    by_key = {MAIN: gap} if "difference" in gap else gap
    out = {}
    for key, entry in by_key.items():
        if not key.startswith("auc_pr/"):
            continue
        suffix = "" if key == MAIN else category(key.split("/")[1])
        out[f"Gap{suffix}{name}"] = ensure(delta(entry["difference"], digits))
        out[f"GapCi{suffix}{name}"] = ensure(bracket(entry["low"], entry["high"], digits, sign=True))
    return out


def same(name: str, *values: Any) -> Any:
    """One value that the text gives once for several settings: an error if they differ."""
    if any(value != values[0] for value in values):
        raise ValueError(f"{name}: the settings differ ({values}); the text gives one value")
    return values[0]


def sampling(loader: dict[str, Any]) -> Values:
    """Neighbours kept at each hop of a mini-batch: every outgoing reference at the first hop, a sample of the
    incoming citations, then the same number for every relation."""
    references, citations, metapath = loader["references"], loader["citations"], loader["metapath"]
    if references[0] != -1:
        raise ValueError("the text says that every outgoing reference is kept at the first hop")
    return {"SampleCitationsHopOne": count(citations[0]),
            "SampleHopTwo": count(same("neighbours at the second hop", references[1], citations[1], metapath[1])),
            "SampleHopThree": count(same("neighbours at the third hop", references[2], citations[2], metapath[2]))}


def protocol(src: Sources) -> Values:
    cfg = src.config("protocol")
    labels, ga, paper = cfg["labels"], cfg["ga"], cfg["paper"]
    span = lambda years: str(years[0]) if years[0] == years[1] else f"{years[0]}--{years[1]}"
    gnn = {name: same(f"gat and han, {name}", cfg["gat"][name], cfg["han"][name]) for name in ("max_epochs", "patience")}
    search = {name: same(f"search of the gat, of the han and of the configurations, {name}", cfg["gat"]["search"][name],
                         cfg["han"]["search"][name], *([ga[name]] if name in ga else []))
              for name in ("max_epochs", "patience", "train_fraction", "n_trials", "pruner_startup_trials")}
    return {
        **sampling(cfg["graph"]["loader"]),
        "SubfieldName": cfg["openalex"]["subfield"]["name"],
        "YearWindowRelaxed": count(labels["year_window_relaxed"]),
        "RankFineFrom": number(1 - 1 / labels["rank_uniform_classes"], 2),
        "ControlMatchingTolerance": number(labels["matching_auc_tolerance"], 2),
        "ControlJointAlertGlobal": number(labels["joint_auc_alert_global"], 2),
        "ControlJointAlertCategory": number(labels["joint_auc_alert_type"], 2),
        "EmbeddingMaxLength": count(cfg["features"]["max_length"]),
        "SearchPatience": count(search["patience"]), "PrunerStartupTrials": count(search["pruner_startup_trials"]),
        "MlpSearchTrials": count(cfg["mlp"]["search"]["n_trials"]),
        "GapShare": share(cfg["han"]["diagnostics"]["gap_share"], 0),
        "GaNeighbourCounts": ", ".join(str(value) for value in ga["space"]["counts"][:-1]) + f", or {ga['space']['counts'][-1]}",
        "NSeeds": count(len(cfg["seeds"])), "BootstrapDraws": count(cfg["evaluation"]["bootstrap_draws"]),
        "ConfidenceLevel": share(cfg["evaluation"]["confidence_level"], 0),
        "NegativeShare": share(labels["negative_share"], 0),
        "TrainYears": span(labels["splits"]["train"]), "ValYears": span(labels["splits"]["val"]),
        "TestYears": span(labels["splits"]["test"]),
        "FirstYear": str(labels["splits"]["train"][0]), "LastYear": str(labels["splits"]["test"][1]),
        "TrainLastYear": str(labels["splits"]["train"][1]),
        "YearWindow": count(labels["year_window"]), "RankClasses": count(labels["rank_uniform_classes"] + len(labels["rank_top_edges"])),
        "PapersPerYear": count(cfg["extraction"]["per_year"]), "MinReferences": count(cfg["extraction"]["min_references"]),
        "MinAbstractWords": count(cfg["cleaning"]["min_abstract_words"]),
        "MetapathCap": count(cfg["graph"]["metapath_cap"]), "BatchSize": count(cfg["graph"]["loader"]["batch_size"]),
        "GpuMemoryCapGib": count(cfg["graph"]["loader"]["gpu_memory_cap_gib"]),
        "DepthSeeds": count(cfg["gat"]["depth_seeds"]),
        "GnnMaxEpochs": count(gnn["max_epochs"]), "GnnPatience": count(gnn["patience"]),
        "MlpMaxEpochs": count(cfg["mlp"]["max_epochs"]), "MlpPatience": count(cfg["mlp"]["patience"]),
        "GatSearchTrials": count(cfg["gat"]["search"]["n_trials"]), "HanSearchTrials": count(cfg["han"]["search"]["n_trials"]),
        "SearchTrainShare": share(search["train_fraction"], 0),
        "SearchMaxEpochs": count(search["max_epochs"]),
        "GaPopulation": count(ga["population"]), "GaMaxGenerations": count(ga["max_generations"]),
        "GaElite": count(ga["elite"]), "GaTournament": count(ga["tournament"]), "GaBudget": count(ga["budget"]),
        "GaSeedsPerIndividual": count(ga["seeds_per_individual"]), "GaFinalists": count(ga["finalists"]),
        "GaCrossoverProbability": number(ga["crossover_probability"], 1),
        "SubgroupMinCount": count(cfg["subgroups"]["min_count"]),
        "MaxPages": count(paper["max_pages"]),
    }


def extraction(src: Sources) -> Values:
    """The query of the corpus: works eligible in OpenAlex over the years of the corpus, and day of the download."""
    eligible = src.data("extraction", "checkpoint.json")["eligible_by_year"]
    year, month, day = (int(part) for part in src.data("extraction", "run_stats.json")["runs"][-1]["ended"][:10].split("-"))
    return {"NEligible": count(sum(eligible.values())), "ExtractionDate": f"{MONTHS[month - 1]}~{day}, {year}"}


def corpus(src: Sources) -> Values:
    summary = src.data("cleaning", "cleaning_summary.json")
    rows, edges = summary["rows"], summary["edges"]
    return {"NCorpusDownloaded": count(summary["read"]["corpus"]), "NCorpus": count(summary["kept"]["corpus"]),
            "NCitedWorksDownloaded": count(summary["read"]["cited"]),
            "NCitedWorks": count(summary["kept"]["cited"]), "NPapers": count(rows["papers"]),
            "NAuthors": count(rows["authors"]), "NSources": count(rows["sources"]), "NTopics": count(rows["topics"]),
            "NInstitutions": count(rows["institutions"]), "NTargetEdges": count(edges["target"]["kept"]),
            "NContextEdges": count(edges["context"]["kept"])}


def labels(src: Sources) -> Values:
    summary = src.data("labels", "labels_summary.json")
    counts = summary["counts"]
    out = {"NPositives": count(sum(counts[f"{split}/positif"] for split in SPLITS)),
           "NNegatives": count(sum(counts[f"{split}/{name}"] for split in SPLITS for name in CATS)),
           "NHeldOut": count(summary["held_out"]), "NLabelledEdges": count(summary["eligible_edges"]),
           "NMovedToContext": count(sum(summary["moved_to_context"].values())),
           "NWithoutCategory": count(summary["eligible_without_topic"]),
           "NGraphContextEdges": count(summary["graph_edges"]["contexte"])}
    exact = sum(summary["relaxation"][name]["exact"] for name in CATS)
    out["MatchExact"] = share(exact / sum(sum(summary["relaxation"][name].values()) for name in CATS))
    for name in CATS:
        out[f"NNegatives{category(name)}"] = count(sum(counts[f"{split}/{name}"] for split in SPLITS))
        levels, matched = summary["relaxation"][name], summary["attributes"][name]
        if sum(levels.values()) != matched["negatives"]:
            raise ValueError(f"{name}: the levels of the matching do not cover the negatives")
        # the free levels: no bound on the year, or on the class of citation rank either
        free = levels.get("annee_libre", 0) + levels.get("classe_libre", 0)
        out |= {f"MatchExact{category(name)}": share(levels["exact"] / matched["negatives"]),
                f"MatchFreeYear{category(name)}": share(free / matched["negatives"]),
                f"ReplacedSharesAuthor{category(name)}": share(matched["reference_shares_author"] / matched["negatives"]),
                f"NegativeSharesAuthor{category(name)}": share(matched["negative_shares_author"] / matched["negatives"])}
    # shared author with the citing paper: range over the three categories (limits of the article)
    for title, key in (("Replaced", "reference_shares_author"), ("Negative", "negative_shares_author")):
        shares = [summary["attributes"][name][key] / summary["attributes"][name]["negatives"] for name in CATS]
        out |= {f"{title}SharesAuthorMin": share(min(shares)), f"{title}SharesAuthorMax": share(max(shares))}
    for split, title in SPLITS.items():
        out[f"NCitingPapers{title}"] = count(summary["articles"][split])
    return out


def main_set(src: Sources) -> Values:
    summary = src.score("evaluation_summary.json")
    out = {}
    for split, title in SPLITS.items():
        edges = summary["edges"][split]
        out |= {f"NEdges{title}": count(edges["all"]), f"NMainSet{title}": count(edges["main_set"]),
                f"MainSetShare{title}": share(edges["main_set"] / edges["all"])}
    chance = summary["chance_auc_pr"]
    out["ChanceMain"] = number(fmean(chance[name] for name in CATS))
    for name in CATS:
        out[f"Chance{category(name)}"] = number(chance[name])
        out[f"Prevalence{category(name)}"] = share(summary["negative_share"]["test"]["main_set"][name])
        # before the main set, on the test split: cited works that no other visible work cites
        alone = summary["no_other_citer"][name]
        out |= {f"NoOtherCiterReferences{category(name)}": share(alone["positives"]),
                f"NoOtherCiterNegatives{category(name)}": share(alone["negatives"])}
    # controls of the matching recomputed on the main set (AUC-ROC on the test split)
    controls = summary["phase3_controls"]["main_set"]
    for control, title in (("matching", "Matching"), ("joint", "Joint")):
        for model, name in (("logistic", "Logistic"), ("boosting", "Boosting")):
            out[f"Control{title}{name}"] = number(controls[control][model]["global"])
        out[f"Control{title}MaxCategory"] = number(max(controls[control][model][name] for model in controls[control]
                                                       for name in CATS))
    # residual signal accepted as a limit: gradient boosting on the number of citing works of the cited work alone
    residual = summary["cited_in_degree_boosting"]["ensemble principal"]
    for name in CATS:
        out[f"ResidualInDegreeRoc{category(name)}"] = number(residual[name]["auc_roc"])
    return out


def citing_papers(src: Sources) -> Values:
    """Citing papers with at least one edge in the main set, by split (written by `paper.counts`)."""
    found = src.score(src.cfg["paper"]["counts"]["file"])["citing_papers"]
    labelled = src.data("labels", "labels_summary.json")["articles"]
    out = {}
    for split, title in SPLITS.items():
        if found[split]["labelled"] != labelled[split]:
            raise ValueError(f"{split}: {found[split]['labelled']} citing papers counted, {labelled[split]} in the summary")
        out |= {f"NMainSetCitingPapers{title}": count(found[split]["main_set"]),
                f"NCitingPapersWithoutMainSet{title}": count(found[split]["without_main_set_edge"])}
    return out


def representation(src: Sources) -> Values:
    """Embeddings, and hyperparameters retained that the text of the methods quotes."""
    meta = src.json(src.root / src.cfg["features"]["embeddings_dir"] / "meta.json")
    out = {"EmbeddingDim": count(meta["dim"])}
    if meta["max_length"] != src.cfg["features"]["max_length"]:
        raise ValueError("the embeddings were not computed with the maximum length of the configuration")
    for family, title in (("gat", "Gat"), ("han", "Han")):
        found = src.score(f"{family}/search.json")
        best = found["best_params"]
        out |= {f"{title}Hidden": count(best["hidden"]), f"{title}Heads": count(best["heads"]),
                f"{title}ClassifierWidth": count(best["classifier_width"]), f"{title}SearchHops": count(found["hops"])}
    plain = src.score("mlp_embeddings_11.json")["hyperparameters"]
    out |= {"MlpEmbeddingLayers": count(plain["layers"]), "MlpEmbeddingWidth": count(plain["width"])}
    return out


def results(src: Sources) -> Values:
    closure = src.score("ga/report_summary.json")["closure"]
    out = {}
    for model, entry in closure["models"].items():
        name = stem(model)
        out |= {f"Main{name}": number(entry["test"][MAIN]["mean"]), f"MainCi{name}": bracket(*entry["interval_main"]),
                f"Val{name}": number(entry["val"][MAIN]["mean"], 4), f"Seeds{name}": count(len(entry["seeds"])),
                f"PrecisionAtK{name}": number(entry["test"]["precision_at_k/mean"]["mean"])}
        for cat in CATS:
            out[f"{category(cat)}{name}"] = number(entry["test"][f"auc_pr/{cat}"]["mean"])
            out[f"Roc{category(cat)}{name}"] = number(entry["test"][f"auc_roc/{cat}"]["mean"])
    for name, gap in closure["gaps"].items():
        first, second = name.split("_minus_")
        out |= gap_values(f"{stem(first)}Minus{stem(second)}", gap)
    return out


def central_gaps(src: Sources) -> Values:
    """The two differences of the abstract: the main model against the two models without message passing."""
    gaps = src.score("subgroups/summary.json")["main_set"]["gaps"]
    return {**gap_values("GatThreeMinusMlpEmbeddingsEleven", gaps["gat_3_minus_mlp_embeddings_11"]),
            **gap_values("GatThreeMinusGradientBoostingEleven", src.gap("gat_3", "gradient_boosting_11"))}


def graph_against_plain(src: Sources) -> Values:
    """The two HANs against the best model without message passing, every seed on both sides."""
    out = {}
    for model in ("han_2", "han_2_pp_loops"):
        out |= gap_values(f"{stem(model)}MinusMlpEmbeddingsEleven", src.gap(model, "mlp_embeddings_11"))
    return out


def depth(src: Sources) -> Values:
    report, selection = src.score("gat/report_summary.json"), src.score("gat/selection.json")
    out = {"DepthRetained": count(report["depth"]), "DepthTolerance": number(selection["tolerance"], 4)}
    seconds = {}
    for hops in selection["val_mean"]:
        model = f"gat_{hops}"
        entry, meta = report["ablation"][model], src.score(f"{model}.json")
        runs = [run for seed, run in meta["runs"].items() if int(seed) in report["depth_seeds"]]
        seconds[int(hops)] = fmean(run["epoch_seconds"] for run in runs)
        out |= {f"DepthVal{stem(model)}": number(entry["val"][MAIN]["mean"], 4),
                f"DepthMain{stem(model)}": number(entry["test"][MAIN]["mean"]),
                f"DepthMainCi{stem(model)}": bracket(*entry["interval_main"]),
                f"EpochSeconds{stem(model)}": number(fmean(run["epoch_seconds"] for run in runs), 1),
                f"MemoryGib{stem(model)}": number(fmean(run["peak_gpu_mib"] for run in runs) / 1024, 1)}
    out |= gap_values("GraphGain", report["graph_gain"])
    out |= gap_values("GatZeroMinusMlpEmbeddingsEleven", src.gap("gat_0", "mlp_embeddings_11", DEPTH_SEEDS))
    depths = sorted(int(hops) for hops in selection["val_mean"])
    for shallow, deep in pairwise(depths):   # what each further hop adds, same seeds
        out |= gap_values(f"{stem(f'gat_{deep}')}Minus{stem(f'gat_{shallow}')}",
                          src.gap(f"gat_{deep}", f"gat_{shallow}", DEPTH_SEEDS))
    best, second = depths[-1], depths[-2]
    # duration of an epoch at the deepest setting over that with one hop, from the unrounded means
    out["EpochRatioGatThreeOverGatOne"] = number(seconds[best] / seconds[1], 0)
    out["DepthValGapGatThreeMinusGatTwo"] = ensure(delta(selection["val_mean"][str(best)] - selection["val_mean"][str(second)], 4))
    if (best, second) != (3, 2):
        raise ValueError("the macro DepthValGapGatThreeMinusGatTwo names the depths 3 and 2")
    return out


def han_depth(src: Sources) -> Values:
    """The standard HAN by depth, on the seeds of the depth ablations, and against the GAT at the same depth."""
    report, diagnostics = src.score("han/report_summary.json"), src.score("han/diagnostics_report_summary.json")
    entries = {"han_0": diagnostics["models"]["han_0"],
               **{model: entry for model, entry in report["ablation"].items() if model.startswith("han_") and model[4:].isdigit()}}
    out = {"HanDepthRetained": count(report["depth"])}
    for model, entry in entries.items():
        out |= {f"DepthVal{stem(model)}": number(entry["val"][MAIN]["mean"], 4),
                f"DepthMain{stem(model)}": number(entry["test"][MAIN]["mean"]),
                f"DepthMainCi{stem(model)}": bracket(*entry["interval_main"])}
        hops = model.split("_")[1]
        if hops != "0":
            out |= gap_values(f"{stem(model)}Minus{stem(f'gat_{hops}')}", src.gap(model, f"gat_{hops}", DEPTH_SEEDS))
    out |= gap_values("HanGraphGain", diagnostics["graph_gain_on_han_0"][report["retained_model"]])
    out |= gap_values("HanZeroMinusGatZero", diagnostics["depth_zero_gap"])
    return out


def han(src: Sources) -> Values:
    report = src.score("han/report_summary.json")
    diagnostics, best = src.score("han/diagnostics_report_summary.json"), src.score("han/best.json")
    out = {"HanMetadataWeight": number(report["metadata_semantic_weight_last_layer"]),
           "HanGapThreshold": number(diagnostics["threshold"], 4),
           "BestHanValDifference": ensure(delta(best["every_seed"]["difference"], 4)),
           "BestHanValTolerance": number(best["every_seed"]["tolerance"], 4),
           "BestHanValDifferenceDepthSeeds": ensure(delta(best["decision"]["difference"], 4)),
           "BestHanValToleranceDepthSeeds": number(best["decision"]["tolerance"], 4)}
    out |= gap_values("HanMetadataGain", report["metadata_gain"])
    out |= gap_values("HanTwoPpMinusGatTwo", report["pp_minus_gat"])
    for model, entry in diagnostics["variants"].items():
        closed = entry["share"]
        out |= {f"GapClosedVal{stem(model)}": share(closed["val"], 0), f"GapClosed{stem(model)}": share(closed["test"], 0),
                f"GapClosedCi{stem(model)}": rf"[{100 * closed['test_low']:.0f},\,{100 * closed['test_high']:.0f}]\,\%",
                f"DiagnosticVal{stem(model)}": number(diagnostics["models"][model]["val"][MAIN]["mean"], 4)}
        out |= gap_values(f"{stem(model)}MinusHanTwoPp", entry["minus_pp"])
        out |= gap_values(f"{stem(model)}MinusGatTwo", entry["minus_gat"])
    search_report = src.score("ga/report_summary.json")
    out |= gap_values("HanLoopsMetadataGain", search_report["loops"]["metadata_gain"])
    # the Standard HAN with self-loops: test difference with the Standard HAN, and the validation rule it did not pass
    decision = search_report["reference"]
    if decision["adopted"] or (decision["candidate"], decision["base"]) != ("han_2_loops", "han_2"):
        raise ValueError("the text says that the Standard HAN with self-loops did not replace the Standard HAN")
    out |= gap_values("HanTwoLoopsMinusHanTwo", search_report["loops"]["minus_base"])
    out |= {"HanLoopsValDifference": ensure(delta(decision["difference"], 4)),
            "HanLoopsValTolerance": number(decision["tolerance"], 4)}
    out |= gap_values("HanOneMetadataGain", src.gap("han_1", "han_1_pp", DEPTH_SEEDS))
    out |= gap_values("HanOneNearestMinusHanOne", diagnostics["nearest"]["test_minus_full"])
    empty = src.score("han/diagnostics.json")["empty_relations"]
    out |= {"EmptyCitedByTrain": share(empty["train"]["citing_without_citer"]),
            "EmptyCitedByVal": share(empty["val"]["citing_without_citer"])}
    return out


def attention(src: Sources) -> Values:
    """The attention weight as a detector: mean, smallest and largest AUC-ROC among the seeds, next to the score
    of the model; rank correlation of the weights between two seeds. Written by `paper.attention`."""
    stored = src.score("paper/attention_detectors.json")
    shared = stored["comparison_seeds"]
    out = {"AttSharedSeeds": count(len(shared))}

    def detector(prefix: str, model: str, seeds: list[int] | None) -> Values:
        entry, found = stored["models"][model], {}
        for cat in CATS:
            for kind, source in (("Att", "attention"), ("Score", "score")):
                values = spread(entry[source], f"auc_roc/{cat}", seeds)
                found |= {f"{kind}{prefix}{category(cat)}{stem(model)}": number(values["mean"]),
                          f"{kind}{prefix}Min{category(cat)}{stem(model)}": number(values["min"]),
                          f"{kind}{prefix}Max{category(cat)}{stem(model)}": number(values["max"])}
        between = pairs_spread(entry["rank_correlation"], seeds)
        found |= {f"AttRankCorr{prefix}Min{stem(model)}": ensure(delta(between["min"], 2)),
                  f"AttRankCorr{prefix}Max{stem(model)}": ensure(delta(between["max"], 2))}
        return found

    lowest = []
    for model in ("gat_3", "han_2", "han_2_pp_loops"):     # the models retained, every seed
        out |= {f"AttSeeds{stem(model)}": count(len(stored["models"][model]["seeds"]))}
        out |= detector("", model, None)
        lowest += [spread(stored["models"][model]["attention"], f"auc_roc/{cat}", None)["min"] for cat in CATS]
    if min(lowest) <= 0.5:
        raise ValueError("the text says that the attention detector is above one half for every seed and category")
    out["AttMinRetained"] = number(min(lowest))
    for model in ("gat_3", "gatv2_3"):                     # GAT against GATv2, the seeds they share
        out |= detector("Shared", model, shared)
    return out


ENUMERATED_GENES = ("references", "cited_by", "pap", "psp", "ptp", "self_loops")   # on or off in the enumeration


def paired_gains(evaluations: list[dict[str, Any]], gene: str) -> list[float]:
    """Fitness with a gene on minus fitness with it off, for every pair of enumerated configurations that differ by
    this gene only. The configuration without any relation does not exist: a pair that would need it is left out."""
    fitness = {tuple(bool(entry["config"][name]) for name in ENUMERATED_GENES): entry["fitness"] for entry in evaluations}
    at = ENUMERATED_GENES.index(gene)
    return [value - fitness[key[:at] + (False,) + key[at + 1:]] for key, value in fitness.items()
            if key[at] and key[:at] + (False,) + key[at + 1:] in fitness]


def enumeration(evaluations: list[dict[str, Any]], loops: dict[str, Any]) -> Values:
    """Effect of each on/off choice in the enumeration of the relation combinations. ``loops`` is what the report of
    the search stored for the self-loops: the same computation must give it back."""
    gains = {gene: paired_gains(evaluations, gene) for gene in ENUMERATED_GENES}
    again = gains["self_loops"]
    if (len(again), sum(gain > 0 for gain in again)) != (len(loops["gaps"]), loops["better"]) \
            or abs(fmean(again) - loops["mean"]) > 1e-9:
        raise ValueError("enumeration: the paired gains of the self-loops are not those of the report of the search")
    references, others = gains["references"], {gene: fmean(gains[gene]) for gene in ("cited_by", "pap", "psp", "ptp")}
    out = {"EnumReferencesBetter": count(sum(gain > 0 for gain in references)), "EnumReferencesPairs": count(len(references)),
           "EnumReferencesMeanGain": ensure(delta(fmean(references), 4)),
           "EnumOtherGainMin": ensure(delta(min(others.values()), 4)), "EnumOtherGainMax": ensure(delta(max(others.values()), 4)),
           "EnumSeedStd": number(fmean(entry["std"] for entry in evaluations), 4)}
    for gene, value in others.items():
        out |= {f"EnumGain{stem(gene)}": ensure(delta(value, 4)), f"EnumPairs{stem(gene)}": count(len(gains[gene])),
                f"EnumBetter{stem(gene)}": count(sum(gain > 0 for gain in gains[gene])),
                f"EnumWorse{stem(gene)}": count(sum(gain < 0 for gain in gains[gene]))}
    return out


def search(src: Sources) -> Values:
    report, estimate = src.score("ga/report_summary.json"), src.score("ga/estimate.json")
    found, loops = report["search"], report["self_loops_in_enumeration"]
    out = {"GaConfigurations": count(estimate["configurations"]), "GaEnumerated": count(estimate["enumerated"]),
           "GaGenes": count(estimate["genes"]),
           "GaEvaluated": count(found["budget"]), "GaGenerations": count(found["generations"]),
           "LoopsBetter": count(loops["better"]), "LoopsCombinations": count(len(loops["gaps"])),
           "LoopsMeanGain": ensure(delta(loops["mean"], 4))}
    for method, value in found["best"].items():
        out[f"BestFitness{stem(method)}"] = number(value, 4)
        out[f"RetainedFitness{stem(method)}"] = number(report["retained"][method]["fitness"], 4)
    for name, gap in report["gaps"].items():
        first, second = name.split("_minus_")
        out |= gap_values(f"Search{stem(first)}Minus{stem(second)}", gap)
    return out | enumeration(list(src.score("ga/enumeration.json")["evaluations"].values()), loops)


def subgroups(src: Sources) -> Values:
    summary = src.score("subgroups/summary.json")
    whole, retracted = summary["main_set"]["counts"], summary["analyses"]["retracted"]
    scores, inside = retracted["reference_scores"]["global"], retracted["cuts"][0]["inside"]["counts"]["total"]
    out = {"NTestCitingPapersMeasured": count(whole["articles"]), "NUncategorized": count(whole["uncategorized"]),
           "NTestReferencesMeasured": count(whole["total"]["references"]),
           "NTestNegativesMeasured": count(whole["total"]["negatives"]),
           "RetractedReferences": count(inside["references"]), "RetractedNegatives": count(inside["negatives"]),
           "RetractedMeanScore": number(scores["mean_group"]), "OtherMeanScore": number(scores["mean_other"]),
           **gap_values("Retracted", scores["raw"]), **gap_values("RetractedStandardised", scores["standardized"])}
    roles = summary["models"]
    comparison = f"{roles['main']}_minus_{roles['plain']}"
    cuts = {cut["column"]: cut for name in ("non_english", "shared_author") for cut in summary["analyses"][name]["cuts"]}
    for column, cut in cuts.items():
        for side, block in (("In", cut["inside"]), ("Out", cut["outside"])):
            name = stem(column) + side
            total = block["counts"]["total"]
            out |= {f"SubPapers{name}": count(block["counts"]["articles"]), f"SubPrevalence{name}": share(total["prevalence"]),
                    f"SubReferences{name}": count(total["references"]), f"SubNegatives{name}": count(total["negatives"])}
            for cat in block["eligible"]:
                key = f"auc_pr/{cat}"
                gap = block["gaps"][comparison][key]
                out |= {f"SubChance{category(cat)}{name}": number(block["chance"][key]),
                        f"SubGat{category(cat)}{name}": number(block["models"][roles["main"]][key]["mean"]),
                        f"GapSub{category(cat)}{name}": ensure(delta(gap["difference"])),
                        f"GapCiSub{category(cat)}{name}": ensure(bracket(gap["low"], gap["high"], sign=True))}
        for cat in cut["inside"]["eligible"]:               # the difference inside against the one outside
            key = f"auc_pr/{cat}"
            ratio = cut["inside"]["gaps"][comparison][key]["difference"] / cut["outside"]["gaps"][comparison][key]["difference"]
            out[f"SubGapRatio{category(cat)}{stem(column)}"] = number(ratio, 1)
    # cited work not in English: how often the citing paper is not in English either, by label
    cross = {(cell["citing_non_english"], cell["cited_non_english"]): cell["counts"]["total"]
             for cell in summary["analyses"]["non_english"]["cross"]}
    for label, title in (("references", "References"), ("negatives", "Negatives")):
        both, cited_only = cross[True, True][label], cross[False, True][label]
        out[f"CitedNonEnglish{title}CitingNonEnglishShare"] = share(both / (both + cited_only))
    return out


def cost(src: Sources) -> Values:
    """Cost of the models retained: means over the training runs of every seed."""
    out = {}
    for model in ("gat_3", "han_2", "han_2_pp_loops"):
        runs = list(src.score(f"{model}.json")["runs"].values())
        out |= {f"CostEpoch{stem(model)}": number(fmean(run["epoch_seconds"] for run in runs), 0),
                f"CostMemory{stem(model)}": number(fmean(run["peak_gpu_mib"] for run in runs) / 1024, 1),
                f"CostTraining{stem(model)}": number(fmean(run["seconds"] for run in runs) / 60, 0)}
    plain = list(src.score("mlp_embeddings_11.json")["runs"].values())
    out["CostTrainingSecondsMlpEmbeddingsEleven"] = number(fmean(run["seconds"] for run in plain), 0)
    return out


# What the text of the article says of the controls of phase 11: `controls` refuses a summary that says otherwise,
# so that a sentence never outlives the result it reports.
NEIGHBOURHOOD_VERDICT = "residual"       # branch of the rule of control 5 the text is written for: "none" or "residual"
WITHIN_SEED_VARIATION = {("gatv2_3", "gat_3"), ("han_0", "gat_0"), ("han_2", "han_2_pp"), ("han_1", "han_1_pp"),
                         ("han_1_nearest", "han_1"), ("han_2_pp_gathp", "han_2_pp")}
KEEP_SIGN = {("gat_2", "gat_1"), ("gat_3", "gat_2")}       # differences said to keep their sign at every seed
FEATURE_GAPS = {"pair_counts": "PairCounts", "in_degree": "InDegree", "counts_vs_text": "CountsVsText"}
DECOMPOSITION = {"total": "GraphTotal", "counts_without_messages": "CountsWithoutMessages",
                 "messages_without_counts": "MessagesWithoutCounts", "counts_with_messages": "CountsWithMessages"}
# Control 6 (phase R9): the same differences at equal architecture, the network with zero hops in the place of the
# perceptron. ``counts_with_messages`` is the same difference in both decompositions and keeps its macro.
ARCHITECTURE_HOLDS = True                # branch of the rule of control 6 the text is written for
ARCHITECTURE = {"total": "ArchTotal", "counts_without_messages": "ArchCountsWithoutMessages",
                "messages_without_counts": "ArchMessagesWithoutCounts", "messages_with_counts": "ArchMessagesWithCounts"}


def control_entries(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every model of the summary of the controls, the control models with the seeds they were run on."""
    found = dict(summary["models"])
    for entry in (*summary["decomposition"]["models"].values(), *summary["one_end"]["models"].values(),
                  summary["neighbourhood"]["model"], *summary["architecture"]["models"].values()):
        found.setdefault(entry["model"], entry)
    return found


def model_values(entry: dict[str, Any]) -> Values:
    """A model of the summary of the controls: main metric, its interval, AUC-PR by category."""
    name = stem(entry["model"])
    out = {f"Main{name}": number(entry["test"][MAIN]["mean"]), f"MainCi{name}": bracket(*entry["interval"][MAIN])}
    for cat in CATS:
        out[f"{category(cat)}{name}"] = number(entry["test"][f"auc_pr/{cat}"]["mean"])
    return out


def controls(src: Sources) -> Values:
    """Controls of phase 11 (after the cold review): every value comes from the summary its report is written from."""
    summary = src.score("controls/summary.json")
    seeds, cfg = src.cfg["seeds"], src.cfg["controls"]
    split, names = summary["decomposition"], summary["names"]
    if split["seeds"] != seeds:
        raise ValueError("the text gives the decomposition on every seed")
    out = {"ControlSmallGap": number(summary["small_gap"], 2)}

    # 1 and 2. Structure counts and message passing, in both orders
    for role in ("mlp_plain", "gat_plain"):
        out |= model_values(split["models"][role])
    for key, name in DECOMPOSITION.items():
        out |= gap_values(name, split["gaps"][key]["keys"])
    known = src.score("subgroups/summary.json")["main_set"]["gaps"][f"{names['gat']}_minus_{names['mlp']}"][MAIN]
    if abs(split["gaps"]["messages_with_counts"]["keys"][MAIN]["difference"] - known["difference"]) > 1e-9:
        raise ValueError("message passing on top of the counts is not the difference between the GAT and the Embedding MLP")
    out |= gap_values(f"{stem(names['gat_plain'])}Minus{stem(names['mlp'])}", src.gap(names["gat_plain"], names["mlp"]))
    # Phase R8: the text compares the two contributions at the same position (each one alone, each one on top of the
    # other). Both comparisons are one paired difference, the perceptron with the counts against the GAT without them.
    part = {key: split["gaps"][key]["keys"][MAIN]["difference"] for key in (*DECOMPOSITION, "messages_with_counts")}
    equal = src.gap(names["mlp"], names["gat_plain"])
    if not (part["counts_without_messages"] > part["messages_without_counts"]
            and part["counts_with_messages"] > part["messages_with_counts"] and equal[MAIN]["low"] > 0):
        raise ValueError("the text says that the counts add more than message passing at either position")
    out |= gap_values("CountsOverMessages", equal)

    # Phase R9, control 6: the same decomposition at equal architecture (rule fixed before the run, configuration,
    # controls.architecture_rule). The numbers of the article stay those measured against the perceptron; the text gives
    # these ones beside them and says that the counts add more at either position here too.
    six = summary.get("architecture")
    if six is None or six["seeds"] != seeds:
        raise ValueError("control 6 is not in the summary, or not on every seed")
    if six["holds"] is not ARCHITECTURE_HOLDS:
        raise ValueError(f"control 6: the rule gives holds={six['holds']!r}, the text is written for {ARCHITECTURE_HOLDS!r}")
    zero = six["roles"]
    if (zero["gat"], zero["gat_plain"]) != (names["gat"], names["gat_plain"]) or zero["mlp"] != "gat_0":
        raise ValueError("control 6 does not compare the GAT of the first decomposition with the network with zero hops")
    for key, gap in six["gaps"]["counts_with_messages"]["keys"].items():       # the difference that both decompositions share
        if abs(gap["difference"] - split["gaps"]["counts_with_messages"]["keys"][key]["difference"]) > 1e-9:
            raise ValueError("control 6: the counts on top of message passing differ from the first decomposition")
    out |= model_values(six["models"]["mlp_plain"])
    base = six["models"]["mlp"]                        # the network with zero hops on every seed (three in Section 3.2)
    out |= {"ArchMainGatZero": number(base["test"][MAIN]["mean"]), "ArchMainCiGatZero": bracket(*base["interval"][MAIN]),
            "ArchSeeds": count(len(six["seeds"]))}
    for key, name in ARCHITECTURE.items():
        out |= gap_values(name, six["gaps"][key]["keys"])
    out |= gap_values("ArchCountsOverMessages", six["equal"]["keys"])
    arch = {key: six["gaps"][key]["keys"][MAIN]["difference"] for key in six["gaps"]}
    if not (arch["counts_without_messages"] > arch["messages_without_counts"]
            and arch["counts_with_messages"] > arch["messages_with_counts"] and six["equal"]["keys"][MAIN]["low"] > 0) and ARCHITECTURE_HOLDS:
        raise ValueError("control 6: the text says that the counts add more at either position at equal architecture")
    # Section S12 says that the difference at equal position is smallest in Easy, and that message passing adds more
    # against the network with zero hops because that network is below the perceptron that reads the same edge features.
    by_level = {key: gap["difference"] for key, gap in six["equal"]["keys"].items() if key != MAIN}
    if min(by_level, key=by_level.get) != "auc_pr/facile":
        raise ValueError("control 6: the text says that the difference at equal position is smallest in Easy")
    mean = lambda entry: entry["test"][MAIN]["mean"]
    if not (mean(six["models"]["mlp"]) < mean(split["models"]["mlp"])
            and mean(six["models"]["mlp_plain"]) < mean(split["models"]["mlp_plain"])):
        raise ValueError("control 6: the text says that the network with zero hops is below the perceptron")

    # Edge features, no training: pair counts, in-degree, counts against text
    gaps = {gap["what"]: gap for gap in summary["feature_gaps"]}
    if set(gaps) != set(FEATURE_GAPS) or any(gap["seeds"] != seeds for gap in gaps.values()):
        raise ValueError("the text gives three differences between edge features, each on every seed")
    for what, name in FEATURE_GAPS.items():
        out |= gap_values(name, gaps[what]["keys"])
    eleventh = [gap["keys"][MAIN]["difference"] for gap in summary["eleventh"]]
    out |= {"EleventhGainMin": ensure(delta(min(eleventh))), "EleventhGainMax": ensure(delta(max(eleventh)))}
    for gap in summary["eleventh"]:            # phase R8: each of the four, for the supplement (the text gives the range)
        out[f"EleventhGain{stem(gap['first'])}"] = ensure(delta(gap["keys"][MAIN]["difference"]))

    # 3 and 5. One end of the edge
    end, five = summary["one_end"], summary["neighbourhood"]
    if five is None or five["seeds"] != end["seeds"]:
        raise ValueError("control 5 is not in the summary, or not on the seeds of control 3")
    if five["verdict"] != NEIGHBOURHOOD_VERDICT:
        raise ValueError(f"control 5: the rule gives {five['verdict']!r}, the text is written for {NEIGHBOURHOOD_VERDICT!r}")
    if five["threshold"] != cfg["neighbourhood_rule"]["threshold"] or five["floor"] != src.cfg["evaluation"]["floor_model"]:
        raise ValueError("control 5 was not judged with the rule of the configuration")
    out |= {"OneEndSeeds": count(len(end["seeds"])), "NeighborhoodThreshold": number(five["threshold"], 2)}
    for role in ("gat_cited", "gat_cited_noedge", "gat_citing"):
        out |= model_values(end["models"][role])
    for role in ("mlp_cited", "mlp_citing"):           # the two MLPs on the seeds of these controls
        out[f"MainOneEnd{stem(end['models'][role]['model'])}"] = number(end["models"][role]["test"][MAIN]["mean"])
    out |= model_values(five["model"])
    out |= gap_values("Neighborhood", {key: gap for key, gap in five["gap"]["keys"].items() if key.startswith("auc_pr/")})
    by_category = {key: gap["difference"] for key, gap in five["gap"]["keys"].items() if key.startswith("auc_pr/") and key != MAIN}
    if NEIGHBOURHOOD_VERDICT == "residual" and max(by_category, key=by_category.get) != "auc_pr/facile":
        raise ValueError("control 5: the text says that the residual cue is mostly in Easy")
    # Phase R8: the text says that the cue is weakest in Very hard, where the gain of the GAT over the Embedding MLP
    # is the largest (two observations side by side, never a subtraction).
    over_mlp = {key: gap["difference"] for key, gap in src.gap(names["gat"], names["mlp"]).items() if key in by_category}
    if NEIGHBOURHOOD_VERDICT == "residual" and not (min(by_category, key=by_category.get) == "auc_pr/tres_dur"
                                                    == max(over_mlp, key=over_mlp.get) and len(over_mlp) == 3):
        raise ValueError("control 5: the text says that the cue is weakest in Very hard, where the GAT gains most")
    out |= gap_values("NeighborhoodIndirect", five["indirect"]["keys"])
    out |= gap_values("CitedNoedgeMinusFloor", end["gaps"]["gat_cited_noedge_minus_mlp_cited"]["keys"])
    out |= gap_values("CitedMinusCitedNoedge", end["gaps"]["gat_cited_minus_gat_cited_noedge"]["keys"])
    for kind, found in (("Direct", end["reach"]), ("Sampled", five["sampled"])):
        if found is None:
            raise ValueError("the passes that measure what reaches the cited work were not run")
        out |= {f"{kind}CitingReferences": share(found["total"]["references"]["share"]),
                f"{kind}CitingNegatives": share(found["total"]["negatives"]["share"])}
    out["DisjointSplit"] = count(five["disjoint_split"])
    spreads = end["score_spread"]
    for role, name in (("gat_citing", "GatCiting"), ("mlp_citing", "MlpCiting"), ("gat", "Gat")):
        out |= {f"ScoreStd{name}": number(spreads[role]["std"]),
                f"ScoreBetweenPapers{name}": share(spreads[role]["between_articles"])}

    # 4. Variation between the seeds, on the test split
    # Phase R8 (coherence review): the range is the one of the rows of the table of the supplement (tables.seed_variation),
    # control models included; the two largest values are those of two controls of the supplement, named as such.
    several = {model: entry["test"][MAIN]["std"] for model, entry in control_entries(summary).items()
               if model in MODEL_NAMES and len(entry["seeds"]) > 1}
    apart = [end["models"][role]["model"] for role in ("gat_cited", "gat_cited_noedge")]
    others = {model: value for model, value in several.items() if model not in apart}
    if sorted(several, key=several.get)[-2:] != sorted(apart, key=several.get):
        raise ValueError("the text says that the two largest standard deviations are those of two one-end controls")
    out |= {"SeedStdMin": number(min(several.values()), 4), "SeedStdMax": number(max(several.values()), 4),
            "SeedStdMaxOthers": number(max(others.values()), 4)}
    for model in ("gat_3", "mlp_embeddings_11", "han_2", "han_2_pp_loops", *apart):
        out[f"SeedStd{stem(model)}"] = number(several[model], 4)
    reported = summary["paper_gaps"]
    if [[gap["first"], gap["second"], len(gap["seeds"])] for gap in reported] != cfg["gaps"]:
        raise ValueError("the differences of the summary are not those of the configuration")
    small = [gap for gap in reported if gap["small"]]
    within = {(gap["first"], gap["second"]) for gap in reported if gap["within_tolerance"]}
    if within != WITHIN_SEED_VARIATION:
        raise ValueError(f"differences within the variation between seeds: {sorted(within)}; the text names others")
    flips = [gap for gap in reported if gap["keys"][MAIN]["by_seed"]["same_sign"] < gap["keys"][MAIN]["by_seed"]["n"]]
    if KEEP_SIGN & {(gap["first"], gap["second"]) for gap in flips} or any(not gap["small"] for gap in flips):
        raise ValueError("a difference that the text says keeps its sign changes sign, or a large one does")
    out |= {"NPaperGaps": count(len(reported)), "NSmallGaps": count(len(small)), "NGapsWithinSeeds": count(len(within)),
            "NGapsSignChange": count(len(flips))}
    for gap in reported:                       # smallest and largest difference among the seeds
        by_seed = gap["keys"][MAIN]["by_seed"]
        name = f"{stem(gap['first'])}Minus{stem(gap['second'])}"
        out |= {f"GapSeedMin{name}": ensure(delta(by_seed["min"])), f"GapSeedMax{name}": ensure(delta(by_seed["max"]))}
    return out


def review(src: Sources) -> Values:
    """Values that the cold review of phase R6 asked for, read in the summaries of the earlier phases."""
    models = src.score("evaluation_summary.json")["models"]
    feature, boosting = models["mlp_features_11"], models["gradient_boosting_11"]
    out = {"MainMlpFeaturesEleven": number(feature["test"][MAIN]["mean"]),
           "ValMlpFeaturesEleven": number(feature["val"][MAIN]["mean"], 4),
           "ValGradientBoostingElevenBaseline": number(boosting["val"][MAIN]["mean"], 4)}
    out |= gap_values("MlpFeaturesElevenMinusGradientBoostingEleven", src.gap("mlp_features_11", "gradient_boosting_11"))
    # precision among the k most suspect references: the main model against the Embedding MLP, same draws
    key = "precision_at_k/mean"
    gap = src.gap("gat_3", "mlp_embeddings_11", keys=(key,))[key]
    out |= {"GapPrecisionAtK": ensure(delta(gap["difference"])),
            "GapCiPrecisionAtK": ensure(bracket(gap["low"], gap["high"], sign=True))}
    for model in ("han_2", "han_2_pp_loops"):
        gap = src.gap(model, "mlp_embeddings_11", keys=(key,))[key]
        out[f"GapPrecisionAtK{stem(model)}"] = ensure(delta(gap["difference"]))
    empty = src.score("han/diagnostics.json")["empty_relations"]
    if "test" in empty:
        out["EmptyCitedByTest"] = share(empty["test"]["citing_without_citer"])
    return out


VERSIONS = {"torch": "Torch", "torch-geometric": "Pyg", "scikit-learn": "Sklearn", "optuna": "Optuna", "deap": "Deap"}


def implementation(src: Sources) -> Values:
    """What a reader needs to run the models again: seeds, hardware, versions, sizes and rules (review, point D16)."""
    cfg = src.config("seeds, gat.gatv2, gat.depth_seeds, labels.rank_uniform_classes, labels.rank_top_edges")
    seeds, labels, gatv2 = cfg["seeds"], cfg["labels"], cfg["gat"]["gatv2"]
    if seeds != list(range(len(seeds))) or cfg["gat"]["depth_seeds"] > len(seeds):
        raise ValueError("the text gives the seeds as a range from zero, the ablations on the first of them")
    out = {"SeedFirst": count(seeds[0]), "SeedLast": count(seeds[-1]), "DepthSeedLast": count(cfg["gat"]["depth_seeds"] - 1),
           "RankUniformStep": number(1 / labels["rank_uniform_classes"], 2),
           "RankUniformLast": number(1 - 1 / labels["rank_uniform_classes"], 2),
           "RankTopEdges": ", ".join(f"{edge:g}" for edge in labels["rank_top_edges"][:-1]) + f", and {labels['rank_top_edges'][-1]:g}",
           "GatvTwoFirstHops": count(gatv2["first_hops"]), "GatvTwoAttentionMargin": number(gatv2["attention_margin"], 2)}
    best = src.score("gat/search.json")["best_params"]
    if best["hidden"] % best["heads"]:
        raise ValueError("the hidden size of the GAT is not a multiple of its number of heads")
    out["GatHeadChannels"] = count(best["hidden"] // best["heads"])     # hidden size and heads: group `representation`
    # hardware and versions, as the environment report of phase 0 printed them
    report = src.reports / "phase_00_setup.md"
    src.note(report)
    text = report.read_text(encoding="utf-8")
    card = re.search(r"GPU : (.+?) \(CUDA", text)
    python = re.search(r"Python (\d+\.\d+)", text)
    if not card or not python:
        raise ValueError("phase_00_setup.md: the lines of the graphics card and of Python are not found")
    out |= {"GpuName": card.group(1), "VersionPython": python.group(1)}
    packages = {row[0]: row[1] for table in src.report_tables("phase_00_setup.md") for row in table["rows"] if len(row) == 2}
    for package, name in VERSIONS.items():
        out[f"Version{name}"] = packages[package].split("+")[0]
    return out


GROUPS: list[Callable[[Sources], Values]] = [protocol, extraction, corpus, labels, main_set, citing_papers, representation,
                                              results, central_gaps, graph_against_plain, depth, han_depth, han, attention,
                                              search, subgroups, cost, controls, review, implementation]


def build(src: Sources) -> dict[str, tuple[str, str]]:
    """Every macro: name -> (value, files it is read in). Names are unique and made of letters only."""
    macros: dict[str, tuple[str, str]] = {}
    for group in GROUPS:
        src.used.clear()
        values = group(src)
        source = "; ".join(sorted(src.used))
        for name, value in values.items():
            if not re.fullmatch(r"[A-Za-z]+", name):
                raise ValueError(f"macro name {name!r}: letters only")
            if name in macros:
                raise ValueError(f"macro {name} is defined twice")
            macros[name] = (value, source)
    src.used.clear()
    return macros


def render(macros: dict[str, tuple[str, str]]) -> str:
    return HEADER + "\n" + "".join(rf"\newcommand{{\{name}}}{{{value}}}% {source}" + "\n" for name, (value, source) in macros.items())
