"""Tables of the article and of its supplementary material, each built from the result files.

One function per table; `TABLES` lists them in the order of the documents. The article holds six tables (page
budget of paper/PLAN.md): data, main result, depth, diagnostics of the HAN, attention, subgroups. Every other
table belongs to the supplement. The captions are final: those of the tables of results since phase R1, those of
the data and of the methods (data, S1, S11) since phase R2. A caption holds no typed result: its numbers are read
like those of the cells.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from statistics import fmean
from typing import Any

from citation_relevance.data.labels import CATEGORIES as THEMES
from citation_relevance.data.labels import NEG_TYPES
from citation_relevance.eval.metrics import CATEGORY_KEYS, MAIN
from citation_relevance.features import edge_features
from citation_relevance.ga.genome import LOOPS, active
from citation_relevance.paper import numbers
from citation_relevance.paper.attention import spread
from citation_relevance.paper.latex import (
    BLANK,
    CATEGORY_NAMES,
    MODEL_NAMES,
    NOT_SIGNIFICANT,
    RELATION_NAMES,
    Table,
    bracket,
    code,
    count,
    delta,
    escape,
    gap_cells,
    math,
    model_name,
    number,
    rule,
    share,
    spanning,
)
from citation_relevance.paper.sources import DEPTH_SEEDS, Sources

CATS = list(CATEGORY_KEYS)
assert list(NEG_TYPES) == CATS
SPLITS = {"train": "Training", "val": "Validation", "test": "Test"}
CATEGORY_HEAD = [CATEGORY_NAMES[name] for name in CATS]
RESULT_HEAD = ["Mean AUC-PR", r"95\,\% CI", *CATEGORY_HEAD]
METHODS = {"evolve": "Genetic algorithm", "random": "Random search", "enumeration": "Enumeration"}
SUBGROUPS = {
    ("citing_non_english", True): "Citing paper: not in English",
    ("citing_non_english", False): "Citing paper: English or unknown language",
    ("cited_non_english", True): "Cited work: not in English",
    ("cited_non_english", False): "Cited work: English or unknown language",
    ("cited_retracted", True): "Cited work: retracted",
    ("cited_retracted", False): "Cited work: not retracted",
    ("shares_author", True): "Shared author",
    ("shares_author", False): "No shared author",
}
FEATURE_GROUPS = {**dict.fromkeys(edge_features.TEXT, "Text"), **dict.fromkeys(edge_features.METADATA, "Metadata"),
                  **dict.fromkeys(edge_features.STRUCTURE, "Structure"),
                  **dict.fromkeys(edge_features.EXTRA_FEATURES, "Structure")}
NS_NOTE = r"$^{\mathrm{ns}}$: the interval of the difference includes zero."
# What each edge feature measures (features/edge_features.py); "work" stands for a paper of the corpus or a cited work.
FEATURE_DEFINITIONS = {
    "cosine_similarity": "Cosine of the embeddings of the citing paper and of the cited work",
    "year_gap": "Publication year of the citing paper minus that of the cited work",
    "cited_citation_percentile": "Percentile rank of the citations received by the cited work, among the works of its "
                                 "publication year",
    "topic_jaccard": "Jaccard index of the topics of the citing paper and of the cited work",
    "shares_author": "The citing paper and the cited work share an author",
    "same_source": "The citing paper and the cited work are published in the same source",
    "bibliographic_coupling": "References that the citing paper and the cited work have in common",
    "co_citation": "Works that cite both the citing paper and the cited work",
    "n_references_citing": "References of the citing paper that also cite the cited work",
    "cocitation_with_references": "Other works that cite the cited work and at least one other reference of the citing paper",
    "cited_in_degree": "Other works that cite the cited work",
}
ATTENTION_FILE = "paper/attention_detectors.json"   # written by citation_relevance.paper.attention
MIDRULE = r"\midrule"


def n3(value: float) -> str:
    return math(number(value, 3))


def n4(value: float) -> str:
    return math(number(value, 4))


def whole(value: float) -> str:
    return math(count(value))


def plain(value: Any) -> str:
    """A hyperparameter value: an integer in full (a batch of 2048 edges is not 2.05 x 10^3), another number with
    three significant digits, powers of ten written as such."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return escape(str(value))
    if isinstance(value, int):
        return math(count(value))
    text = f"{value:.3g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = (rf"{mantissa} \times " if mantissa != "1" else "") + rf"10^{{{int(exponent)}}}"
    return math(text)


def values(items: list[Any]) -> str:
    return ", ".join(plain(item) for item in items)


def settings(parameters: dict[str, Any]) -> str:
    return ", ".join(f"{escape(name)} = {plain(value)}" for name, value in parameters.items())


def val(entry: dict[str, Any]) -> str:
    return n4(entry["val"][MAIN]["mean"])


def result(entry: dict[str, Any]) -> list[str]:
    """Main metric on the test split, its interval, and the AUC-PR of each category."""
    test = entry["test"]
    return [n3(test[MAIN]["mean"]), math(bracket(*entry["interval_main"])),
            *[n3(test[f"auc_pr/{name}"]["mean"]) for name in CATS]]


def difference(gap: dict[str, Any]) -> list[str]:
    """Cells of a paired difference under the columns of `result`. ``gap`` is one comparison (main metric only)
    or one comparison per key."""
    by_key = {MAIN: gap} if "difference" in gap else gap
    centre, around = gap_cells(by_key[MAIN])
    return [centre, around, *[gap_cells(by_key.get(f"auc_pr/{name}"))[0] for name in CATS]]


def tag(index: int) -> str:
    return f"({'abcdefghijklmnopqrstuvwxyz'[index]})"


def minus(first: str, second: str) -> str:
    return f"{first} $-$ {second}"


def level(src: Sources) -> str:
    """The confidence level of the intervals, as a percentage."""
    return share(src.level, 0)


def hop_count(hops: int) -> str:
    return f"{hops} hop" + ("" if hops == 1 else "s")


def seeds_text(seeds: list[int]) -> str:
    return f"{len(seeds)} seeds"


def ns_note(rows: list[list[str] | str]) -> str:
    """The note on non-significant differences, when a cell of the table carries the mark."""
    marked = any(NOT_SIGNIFICANT in cell for row in rows if not isinstance(row, str) for cell in row)
    return " " + NS_NOTE if marked else ""


def years(span: list[int]) -> str:
    return str(span[0]) if span[0] == span[1] else f"{span[0]}--{span[1]}"


def run_mean(meta: dict[str, Any], key: str, seeds: list[int] | None = None) -> float | None:
    """Mean of a quantity over the training runs of a model (over ``seeds`` when given)."""
    runs = [run for seed, run in meta.get("runs", {}).items() if seeds is None or int(seed) in seeds]
    return fmean(run[key] for run in runs) if runs and all(key in run for run in runs) else None


def optional(value: float | None, digits: int = 1, scale: float = 1.0) -> str:
    return BLANK if value is None else math(number(value * scale, digits))


# ================================================================ article


def data(src: Sources) -> Table:
    cfg = src.config("labels.splits")
    labels = src.data("labels", "labels_summary.json")
    kept = src.data("features", "main_set_summary.json")
    edges = src.score("evaluation_summary.json")["edges"]
    papers = src.score(src.cfg["paper"]["counts"]["file"])["citing_papers"]
    rows = []
    for split, name in SPLITS.items():
        if papers[split]["labelled"] != labels["articles"][split]:
            raise ValueError(f"{split}: the two counts of citing papers with a labelled edge differ")
        rows.append([name, years(cfg["labels"]["splits"][split]), whole(labels["articles"][split]),
                     whole(papers[split]["main_set"]), whole(edges[split]["all"]), whole(edges[split]["main_set"]),
                     whole(sum(kept[split][theme]["positives_kept"] for theme in THEMES)),
                     *[whole(kept[split][theme]["negatives_kept"]) for theme in THEMES]])
    return Table("data", "main",
                 "Splits by publication year of the citing paper. Citing papers: with at least one labeled edge, and "
                 "with at least one edge in the main set. Edges: labeled edges, then those of the main set, on which "
                 "the models are trained and evaluated, with its true references and its constructed negatives by "
                 "category. The edges without a thematic category are counted in the two totals only.", "llrrrrrrrr",
                 ["& & " + spanning(3, 4, "Citing papers") + " & " + spanning(5, 6, "Edges") + " & "
                  + spanning(7, 7, "Main set") + " & " + spanning(8, 10, "Negatives of the main set") + r" \\",
                  rule(3, 4) + " " + rule(5, 6) + " " + rule(7, 7) + " " + rule(8, 10),
                  ["Split", "Years", "Labeled", "Main set", "Labeled", "Main set", "True references", *CATEGORY_HEAD]],
                 rows, size="footnotesize")


def main_results(src: Sources) -> Table:
    report = src.score("ga/report_summary.json")
    closure, chance = report["closure"], report["chance_auc_pr"]
    tags = {model: tag(index) for index, model in enumerate(closure["models"])}
    rows: list[list[str] | str] = [
        [f"{tags[model]} {model_name(model)}", math(str(len(entry["seeds"]))), *result(entry)]
        for model, entry in closure["models"].items()]
    rows.append(["Chance (prevalence)", BLANK, n3(fmean(chance[name] for name in CATS)), BLANK,
                 *[n3(chance[name]) for name in CATS]])
    gaps = [("gat_3", "mlp_embeddings_11",
             src.score("subgroups/summary.json")["main_set"]["gaps"]["gat_3_minus_mlp_embeddings_11"]),
            ("gat_3", "gradient_boosting_11", src.gap("gat_3", "gradient_boosting_11")),
            ("han_2_pp_loops", "han_2", closure["gaps"]["han_2_pp_loops_minus_han_2"]),
            ("han_2_pp_loops", "gat_3", closure["gaps"]["han_2_pp_loops_minus_gat_3"])]
    rows.append(MIDRULE)
    rows += [[minus(tags[first], tags[second]), BLANK, *difference(gap)] for first, second, gap in gaps]
    return Table("main_results", "main",
                 "Detection of substituted references on the test split of the main set: mean of the three AUC-PR values "
                 f"(main metric) with its {level(src)} interval (paired bootstrap over the citing papers), and AUC-PR by category "
                 "of constructed negatives; means over the seeds (column Seeds; the differences involve models with "
                 f"{len(src.cfg['seeds'])} seeds only). Lower part: paired differences, on the same seeds and the same "
                 "bootstrap draws; a difference is the mean of the differences over the draws and need not equal that of "
                 "the two values printed." + ns_note(rows), "lrrrrrr", [["Model", "Seeds", *RESULT_HEAD]], rows,
                 size="footnotesize", wrap=0.4)


def depth(src: Sources) -> Table:
    report = src.score("gat/report_summary.json")
    seeds, ablation = report["depth_seeds"], report["ablation"]
    rows: list[list[str] | str] = []
    for hops in src.config("gat.depths")["gat"]["depths"]:
        model = f"gat_{hops}"
        meta = src.score(f"{model}.json")
        rows.append([math(str(hops)), val(ablation[model]), *result(ablation[model]),
                     optional(run_mean(meta, "epoch_seconds", seeds)),
                     optional(run_mean(meta, "peak_gpu_mib", seeds), scale=1 / 1024)])
    deepest = report["depth"]
    hops = lambda count: f"{count} hop" + ("" if count == 1 else "s")
    rows.append(MIDRULE)
    depths = src.cfg["gat"]["depths"]
    for shallow, deep in pairwise(depths):   # what each further hop adds
        rows.append([minus(hops(deep), hops(shallow)), BLANK,
                     *difference(src.gap(f"gat_{deep}", f"gat_{shallow}", DEPTH_SEEDS)), BLANK, BLANK])
    rows.append([minus(hops(deepest), hops(0)), BLANK, *difference(report["graph_gain"]), BLANK, BLANK])
    rows.append([minus(hops(0), "MLP"), BLANK,
                 *difference(src.gap("gat_0", "mlp_embeddings_11", DEPTH_SEEDS)), BLANK, BLANK])
    return Table("depth", "main",
                 f"The GAT by number of hops, {seeds_text(seeds)}: main metric on the validation split, on which the depth "
                 f"is chosen, and on the test split of the main set with its {level(src)} interval; AUC-PR by category on "
                 "the test split; duration of a training epoch and peak GPU memory. The row of 0 hops is the same model "
                 "without message passing. Lower part: paired differences on the test split, same seeds, computed "
                 "before rounding, so that the differences of the three hops as printed need not add up to the one "
                 f"between {hops(deepest)} and {hops(0)}; MLP: the {model_name('mlp_embeddings_11')}. " + NS_NOTE,
                 "lrrrrrrrr", [["Hops", "Validation", *RESULT_HEAD, "Epoch (s)", "Memory (GiB)"]], rows,
                 size="footnotesize")


def han_diagnostics(src: Sources) -> Table:
    diagnostics = src.score("han/diagnostics_report_summary.json")
    han = src.score("han/report_summary.json")
    models, variants = diagnostics["models"], diagnostics["variants"]
    order = ["han_2", "han_2_pp", *variants, "gat_2"]
    tags = {model: tag(index) for index, model in enumerate(order)}
    rows: list[list[str] | str] = []
    for model in order:
        closed = variants.get(model, {}).get("share")
        rows.append([f"{tags[model]} {model_name(model)}", val(models[model]), n3(models[model]["test"][MAIN]["mean"]),
                     math(bracket(*models[model]["interval_main"])),
                     *([math(share(closed["val"], 0)), math(share(closed["test"], 0)),
                        math(rf"[{100 * closed['test_low']:.0f},\,{100 * closed['test_high']:.0f}]\,\%")]
                       if closed else [BLANK, BLANK, BLANK])])
    rows.append(MIDRULE)
    for first, second, gap in [("han_2", "han_2_pp", han["metadata_gain"]), ("han_2_pp", "gat_2", han["pp_minus_gat"])]:
        rows.append([minus(tags[first], tags[second]), BLANK, *gap_cells(gap[MAIN]), BLANK, BLANK, BLANK])
    joint, loops = tags["han_2_pp_joint"], tags["han_2_pp_loops"]
    base, target = tags["han_2_pp"], tags["gat_2"]
    return Table("han_diagnostics", "main",
                 f"The HAN against the GAT at {diagnostics['depth']} hops, {seeds_text(diagnostics['seeds'])}: main metric on "
                 f"the validation and test splits of the main set, and share of the difference between {base} and {target} "
                 f"that a variant closes, (variant $-$ {base}) / ({target} $-$ {base}). Variant {joint} holds the change of "
                 f"{loops}: the shares do not add up. Lower part: paired differences on the test split, means over the "
                 "bootstrap draws. "
                 + NS_NOTE, "lrrrrrr",
                 ["& & & & " + spanning(5, 7, "Share of the difference closed") + r" \\", rule(5, 7),
                  ["Model", "Validation", "Test", r"95\,\% CI", "Validation", "Test", r"95\,\% CI"]],
                 rows, size="footnotesize", wrap=0.4)


def spread_cell(found: dict[str, Any]) -> str:
    """Mean over the seeds, then the smallest and the largest value among them (not an interval)."""
    return math(number(found["mean"])) + r" {\scriptsize" + math(rf"[{number(found['min'])},\,{number(found['max'])}]") + "}"


def attention(src: Sources) -> Table:
    stored = src.score(ATTENTION_FILE)
    shared = stored["comparison_seeds"]
    keys = [f"auc_roc/{name}" for name in CATS]

    def row(model: str, seeds: list[int] | None) -> list[str]:
        entry = stored["models"][model]
        return [model_name(model), math(str(len(seeds or entry["seeds"]))),
                *[spread_cell(spread(entry["attention"], key, seeds)) for key in keys],
                *[n3(spread(entry["score"], key, seeds)["mean"]) for key in keys]]

    rows: list[list[str] | str] = [row(model, None) for model in ("gat_3", "han_2", "han_2_pp_loops")]
    rows.append(MIDRULE)
    rows += [row(model, shared) for model in ("gat_3", "gatv2_3")]
    return Table("attention", "main",
                 "Attention weight as a detector, AUC-ROC by category on the test split of the main set: the relative "
                 "attention of the citing paper on each of its references, used alone as a score (a high weight is read as "
                 "a substituted reference), next to the score of the same model. Means over the seeds; the brackets give "
                 "the smallest and the largest value among the seeds, not a confidence interval. Lower block: the GAT and "
                 f"GATv2 on the same {len(shared)} seeds.", "lrrrrrrr",
                 ["& & " + spanning(3, 5, "Attention weight: mean [min, max]") + " & " + spanning(6, 8, "Model score")
                  + r" \\", rule(3, 5) + " " + rule(6, 8), ["Model", "Seeds", *CATEGORY_HEAD, *CATEGORY_HEAD]], rows,
                 size="footnotesize", colsep=3)


def subgroup_blocks(summary: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Subgroups of phase 10 with their English names; the whole main set comes last."""
    blocks = []
    for analysis in summary["analyses"].values():
        for cut in analysis["cuts"]:
            blocks += [(SUBGROUPS[cut["column"], inside], cut["inside" if inside else "outside"]) for inside in (True, False)]
    return [*blocks, ("Whole main set", summary["main_set"])]


def subgroups(src: Sources) -> Table:
    summary = src.score("subgroups/summary.json")
    roles = summary["models"]
    comparison = f"{roles['main']}_minus_{roles['plain']}"
    blocks = [(name, block) for name, block in subgroup_blocks(summary) if block.get("measured") and block["eligible"]]
    shown = [name for name in CATS if all(name in block["eligible"] for _, block in blocks)]
    rows = []
    for name, block in blocks:
        row = [name]
        for category in shown:
            key = f"auc_pr/{category}"
            row += [n3(block["chance"][key]), n3(block["models"][roles["main"]][key]["mean"]),
                    *gap_cells(block["gaps"][comparison][key])]
        rows.append(row)
    header = "".join(" & " + spanning(2 + 4 * i, 5 + 4 * i, CATEGORY_NAMES[name]) for i, name in enumerate(shown))
    left_out = ", ".join(CATEGORY_NAMES[name] for name in CATS if name not in shown)
    return Table("subgroups", "main",
                 "Subgroups of the test split of the main set (exploratory): prevalence of constructed negatives, which is "
                 f"the chance level of the AUC-PR; AUC-PR of the main model ({model_name(roles['main'])}); and its paired "
                 f"difference $\\Delta$ with the {model_name(roles['plain'])}, with the {level(src)} interval of the "
                 f"difference. A category is measured in a subgroup only if it holds at least {summary['min_count']} true "
                 f"references and {summary['min_count']} negatives there"
                 + (f"; {left_out} is not measured in every subgroup shown and is left out" if left_out else "")
                 + ". Intervals are not corrected for multiple comparisons." + ns_note(rows),
                 "l" + "rrrr" * len(shown),
                 [header + r" \\", " ".join(rule(2 + 4 * i, 5 + 4 * i) for i in range(len(shown))),
                  ["Subgroup", *["Prevalence", "AUC-PR", r"$\Delta$", r"95\,\% CI"] * len(shown)]],
                 rows, size="footnotesize", wrap=0.2, colsep=3)


# ================================================================ supplement


def models(src: Sources) -> Table:
    rows = [[code(model), MODEL_NAMES[model], math(str(len(src.score(f"{model}.json")["seeds"])))]
            for model in MODEL_NAMES if model in src.models()]
    return Table("models", "supplement", "Identifiers of the models in the tables of this document, with the name each model has "
                 "in the article and its number of seeds.", "llr",
                 [["Identifier", "Model", "Seeds"]], rows, size="footnotesize")


def corpus(src: Sources) -> Table:
    summary = src.data("cleaning", "cleaning_summary.json")
    kept, table_rows, edges = summary["kept"], summary["rows"], summary["edges"]
    rows = [["Papers of the corpus", whole(kept["corpus"])], ["Cited works outside the corpus", whole(kept["cited"])],
            ["Papers and cited works", whole(table_rows["papers"])], ["Authors", whole(table_rows["authors"])],
            ["Sources", whole(table_rows["sources"])], ["Topics", whole(table_rows["topics"])],
            ["Institutions", whole(table_rows["institutions"])], MIDRULE,
            ["Citations to classify (citing paper in the corpus)", whole(edges["target"]["kept"])],
            ["Context citations (citing work outside the corpus)", whole(edges["context"]["kept"])],
            ["Authorships", whole(table_rows["written_by"])], ["Publications in a source", whole(table_rows["published_in"])],
            ["Topic assignments", whole(table_rows["has_topic"])],
            ["Affiliations (paper, author, institution)", whole(table_rows["affiliated_with"])]]
    return Table("corpus", "supplement", "Nodes and edges of the pilot corpus after cleaning.", "lr",
                 [["", "Count"]], rows)


def splits(src: Sources) -> Table:
    cfg = src.config("labels.splits")
    summary = src.data("labels", "labels_summary.json")
    rows = []
    for split, name in SPLITS.items():
        negatives = [summary["counts"][f"{split}/{category}"] for category in CATS]
        positives = summary["counts"][f"{split}/positif"]
        rows.append([name, years(cfg["labels"]["splits"][split]), whole(summary["articles"][split]), whole(positives),
                     *[whole(value) for value in negatives], math(share(sum(negatives) / (positives + sum(negatives))))])
    return Table("splits", "supplement", "Labeled edges by split, before the restriction to the main set.",
                 "llrrrrrr", ["& & & & " + spanning(5, 7, "Constructed negatives") + r" & \\", rule(5, 7),
                              ["Split", "Years", "Citing papers", "True references", *CATEGORY_HEAD, "Negatives"]], rows)


def main_set(src: Sources) -> Table:
    kept = src.data("features", "main_set_summary.json")
    rows: list[list[str] | str] = []
    for split, name in SPLITS.items():
        for theme, category in zip(THEMES, CATS, strict=True):
            entry = kept[split][theme]
            rows.append([name, CATEGORY_NAMES[category], whole(entry["positives"]), whole(entry["positives_kept"]),
                         whole(entry["negatives"]), whole(entry["negatives_kept"]),
                         math(share(entry["negatives_kept"] / (entry["negatives_kept"] + entry["positives_kept"])))])
        rows.append(MIDRULE)
    return Table("main_set", "supplement",
                 "Main set by split and thematic category: labeled edges, edges kept, and share of constructed "
                 "negatives among the edges kept.", "llrrrrr",
                 ["& & " + spanning(3, 4, "True references") + " & " + spanning(5, 6, "Negatives") + r" & \\",
                  rule(3, 4) + " " + rule(5, 6), ["Split", "Category", "All", "Kept", "All", "Kept", "Prevalence"]],
                 rows[:-1])


def features(src: Sources) -> Table:
    scaler = src.data("features", "scaler.json")
    src.note("src/citation_relevance/features/edge_features.py", "TEXT, METADATA, STRUCTURE, EXTRA_FEATURES")
    src.note("src/citation_relevance/paper/tables.py", "FEATURE_DEFINITIONS")
    fixed = set(edge_features.BOOLEAN_FEATURES)         # left as 0 or 1: the scaler stores no fitted value for them
    if any((scaler["features"][name]["mean"], scaler["features"][name]["std"]) != (0.0, 1.0) for name in fixed):
        raise ValueError("an indicator has a fitted mean or standard deviation: the table says that it has none")
    rows = [[code(name), FEATURE_GROUPS[name], FEATURE_DEFINITIONS[name], escape(entry["transform"]),
             *([BLANK, BLANK] if name in fixed else [n3(entry["mean"]), n3(entry["std"])])]
            for name, entry in scaler["features"].items()]
    return Table("features", "supplement",
                 f"The {len(rows)} edge features: group, definition, transform applied before standardization, and the "
                 "mean and standard deviation fitted on the labeled edges of the training split (SD: standard "
                 "deviation; the two indicators are left as 0 or 1 and are not standardized). The features of the group Structure are counts "
                 "computed on the citations visible at the split of the citing paper.", "lllrrr",
                 [["Feature", "Group", "Definition", "Transform", "Mean", "SD"]], rows, size="footnotesize",
                 spec=r"@{}ll>{\raggedright\arraybackslash}p{0.40\linewidth}lrr@{}")


def graph(src: Sources) -> Table:
    summary = src.data("graph", "graph_summary.json")
    views = list(SPLITS)
    rows: list[list[str] | str] = [["Papers visible", *[whole(summary["papers_visible"][view]) for view in views]]]
    rows += [[f"Nodes: {kind}", BLANK, BLANK, whole(total)] for kind, total in summary["nodes"].items() if kind != "paper"]
    rows.append(MIDRULE)
    rows += [[f"Edges: {escape(kind)}", *[whole(per_view[view]) for view in views]] for kind, per_view in summary["edges"].items()]
    rows.append(MIDRULE)
    rows += [[f"Meta-path {RELATION_NAMES[path]}, capped", *[whole(summary["metapaths"][view][path]["edges_capped"]) for view in views]]
             for path in summary["metapaths"]["train"]]
    return Table("graph", "supplement",
                 f"Graph by view: nodes, edges (one direction), and meta-path edges after the cap of "
                 f"{summary['metapath_cap']} neighbors per paper. The nodes other than papers are counted once, for the "
                 "full view. No model reads the institutions.", "lrrr",
                 [["", "Training view", "Training and validation view", "Full view"]], rows)


def baselines(src: Sources) -> Table:
    summary = src.score("evaluation_summary.json")
    rows = [[code(model), math(str(len(entry["seeds"]))), val(entry), *result(entry)]
            for model, entry in summary["models"].items()]
    return Table("baselines", "supplement",
                 "Models without message passing: main metric on the validation split and on the test split of the main set, with "
                 f"its {level(src)} interval on the test split, and AUC-PR by category on the test split.", "lrrrrrrr",
                 [["Model", "Seeds", "Validation", *RESULT_HEAD]], rows, size="footnotesize")


def main_full(src: Sources) -> Table:
    closure = src.score("ga/report_summary.json")["closure"]
    rows = []
    for model, entry in closure["models"].items():
        row = [code(model), n3(entry["test"][MAIN]["mean"]), math(bracket(*entry["interval_main"]))]
        for name in CATS:
            row += [n3(entry["test"][f"auc_pr/{name}"]["mean"]), math(bracket(*src.interval(model, f"auc_pr/{name}")))]
        rows.append(row)
    return Table("main_full", "supplement",
                 f"Test split of the main set: main metric and AUC-PR of each category with their {level(src)} intervals "
                 "(paired bootstrap over the citing papers); means over the seeds of each model "
                 "(Table~\\ref{tab:models}).", "lrrrrrrrr",
                 ["& " + spanning(2, 3, "Mean AUC-PR") + "".join(
                     " & " + spanning(4 + 2 * i, 5 + 2 * i, title) for i, title in enumerate(CATEGORY_HEAD)) + r" \\",
                  " ".join(rule(2 + 2 * i, 3 + 2 * i) for i in range(4)),
                  ["Model", *["Value", r"95\,\% CI"] * 4]], rows, size="footnotesize")


def other_metrics(src: Sources) -> Table:
    closure = src.score("ga/report_summary.json")["closure"]
    rows = [[code(model), *[n3(entry["test"][f"auc_roc/{name}"]["mean"]) for name in CATS],
             n3(entry["test"]["f1/mean"]["mean"]), n3(entry["test"]["precision_at_k/mean"]["mean"])]
            for model, entry in closure["models"].items()]
    return Table("other_metrics", "supplement",
                 "Test split of the main set: AUC-ROC by category, F1 at the threshold chosen on the validation split, "
                 "and precision among the most suspect references of each paper (both as means over the three "
                 "categories); means over the seeds of each model.",
                 "lrrrrr", ["& " + spanning(2, 4, "AUC-ROC") + r" & & \\", rule(2, 4),
                            ["Model", *CATEGORY_HEAD, "F1", "Precision at $k$"]], rows)


def variant(src: Sources) -> Table:
    report, selection = src.score("gat/report_summary.json"), src.score("gat/selection.json")["variant"]
    rows = []
    for extra, model in (("none", f"gat_{selection['depth']}"), ("references", f"gat_{selection['depth']}_references")):
        meta = src.score(f"{model}.json")
        rows.append([code(model), n4(selection["val_mean"][extra]), *result(report["ablation"][model]),
                     optional(run_mean(meta, "epoch_seconds", selection["seeds"])),
                     optional(run_mean(meta, "peak_gpu_mib", selection["seeds"]), scale=1 / 1024)])
    return Table("variant", "supplement",
                 "Targeted mini-batches: the citations between the references of a citing paper are added to the "
                 f"mini-batch. Main metric on the validation and test splits of the main set, {seeds_text(selection['seeds'])}; "
                 "the variant is kept only if it does better on the validation split.",
                 "lrrrrrrrr", [["Model", "Validation", *RESULT_HEAD, "Epoch (s)", "Memory (GiB)"]], rows,
                 size="footnotesize")


def gatv2(src: Sources) -> Table:
    report = src.score("gat/report_summary.json")
    seeds, pairs = report["depth_seeds"], [("gat_1", "gatv2_1"), ("gat_3", "gatv2_3")]
    rows: list[list[str] | str] = []
    for model in [name for pair in pairs for name in pair]:
        meta = src.score(f"{model}.json")
        rows.append([code(model), val(report["ablation"][model]), *result(report["ablation"][model]),
                     optional(run_mean(meta, "epoch_seconds", seeds)),
                     optional(run_mean(meta, "peak_gpu_mib", seeds), scale=1 / 1024)])
    rows.append(MIDRULE)
    rows += [[minus(code(second), code(first)), BLANK, *difference(src.gap(second, first, DEPTH_SEEDS)), BLANK, BLANK]
             for first, second in pairs]
    return Table("gatv2", "supplement",
                 f"GAT and GATv2 with the same configuration, the same mini-batches, and the same {seeds_text(seeds)}: main "
                 "metric on the validation and test splits of the main set, AUC-PR by category, cost. Lower part: paired "
                 "differences on the test split. " + NS_NOTE,
                 "lrrrrrrrr", [["Model", "Validation", *RESULT_HEAD, "Epoch (s)", "Memory (GiB)"]], rows,
                 size="footnotesize", colsep=3)


def han(src: Sources) -> Table:
    report = src.score("han/report_summary.json")
    diagnostics, genetic = src.score("han/diagnostics_report_summary.json"), src.score("ga/report_summary.json")
    entries = {"han_0": diagnostics, "han_1": report, "han_1_pp": diagnostics, "han_1_nearest": diagnostics,
               "han_2": report, "han_2_pp": report, "han_2_loops": genetic, "han_2_pp_loops": diagnostics,
               "han_2_pp_gathp": diagnostics, "han_2_pp_joint": diagnostics, "han_2_ga": genetic, "han_3": report}
    rows = []
    for model, summary in entries.items():
        entry = (summary.get("ablation") or summary["models"])[model]
        rows.append([code(model), val(entry), *result(entry)])
    return Table("han", "supplement",
                 f"The HAN by depth and by variant, {seeds_text(report['depth_seeds'])}: main metric on the validation and "
                 f"test splits of the main set, with its {level(src)} interval on the test split, and AUC-PR by category.",
                 "lrrrrrr",
                 [["Model", "Validation", *RESULT_HEAD]], rows, size="footnotesize")


def han_gaps(src: Sources) -> Table:
    report = src.score("han/report_summary.json")
    diagnostics, genetic = src.score("han/diagnostics_report_summary.json"), src.score("ga/report_summary.json")
    variants = diagnostics["variants"]
    gaps = [("han_2", "han_2_pp", report["metadata_gain"]),
            ("han_2_loops", "han_2_pp_loops", genetic["loops"]["metadata_gain"]),
            ("han_1", "han_1_pp", src.gap("han_1", "han_1_pp", DEPTH_SEEDS)),
            ("han_1_nearest", "han_1", diagnostics["nearest"]["test_minus_full"]),
            ("han_2_pp", "gat_2", report["pp_minus_gat"]),
            *[(model, "han_2_pp", entry["minus_pp"]) for model, entry in variants.items()],
            *[(model, "gat_2", entry["minus_gat"]) for model, entry in variants.items()],
            ("han_2_loops", "han_2", genetic["loops"]["minus_base"]),
            ("han_0", "gat_0", diagnostics["depth_zero_gap"]),
            *[(model, f"gat_{model[4:]}", src.gap(model, f"gat_{model[4:]}", DEPTH_SEEDS))
              for model in report["ablation"] if model.startswith("han_") and model[4:].isdigit()],
            ("han_2", "han_0", diagnostics["graph_gain_on_han_0"]["han_2"])]
    rows: list[list[str] | str] = [[code(first), code(second), *difference(gap)] for first, second, gap in gaps]
    rows.append(MIDRULE)
    closure = genetic["closure"]
    rows += [[code(first), code(second), *difference(closure["gaps"][f"{first}_minus_{second}"])]
             for first, second in (("han_2_pp_loops", "han_2"), ("han_2_pp_loops", "gat_3"))]
    rows += [[code(model), code("mlp_embeddings_11"), *difference(src.gap(model, "mlp_embeddings_11"))]
             for model in ("han_2", "han_2_pp_loops")]
    return Table("han_gaps", "supplement",
                 "Paired differences between variants of the HAN, and with the GAT, on the test split of the main set: "
                 f"the model of the first column minus that of the second, {seeds_text(report['depth_seeds'])} on both sides; "
                 f"last rows: the {len(closure['models'][closure['best_model']]['seeds'])} seeds of both models. " + NS_NOTE,
                 "llrrrrr",
                 [["Model", "Minus", *RESULT_HEAD]], rows, size="footnotesize")


def quoted(src: Sources) -> Table:
    """Values that the article quotes and that no other table holds: read from the macros, so that the two agree."""
    macros = numbers.main_set(src) | numbers.han(src) | numbers.attention(src)

    def by_category(name: str) -> str:
        return " / ".join(macros[name.format(numbers.category(cat))] for cat in CATS)

    def span(low: str, high: str) -> str:
        return f"{macros[low]} to {macros[high]}"

    rows: list[list[str] | str] = [
        ["Number of other citing works of the cited work, alone (gradient boosting): AUC-ROC, Easy / Hard / Very hard",
         r"\ref{sec:limitations}", by_category("ResidualInDegreeRoc{}")],
        ["Edges of the main set whose citing paper has no visible citing work: training / validation split",
         r"\ref{sec:discussion}", f"{macros['EmptyCitedByTrain']} / {macros['EmptyCitedByVal']}"],
        [f"Best HAN minus Standard HAN, main metric on the validation split, {len(src.cfg['seeds'])} seeds (tolerance)",
         r"\ref{sec:han}", f"{macros['BestHanValDifference']} ({macros['BestHanValTolerance']})"],
        ["The same on the seeds of the ablations (tolerance)", r"\ref{sec:methods-selection}",
         f"{macros['BestHanValDifferenceDepthSeeds']} ({macros['BestHanValToleranceDepthSeeds']})"],
        MIDRULE]
    for model in ("gat_3", "han_2", "han_2_pp_loops"):
        name = numbers.stem(model)
        scores = f"{model_name(model)}: AUC-ROC of the score of the model, smallest to largest among the seeds, by category"
        rows.append([scores, r"\ref{sec:attention}",
                     " / ".join(span(f"ScoreMin{numbers.category(cat)}{name}", f"ScoreMax{numbers.category(cat)}{name}")
                                for cat in CATS)])
        rows.append([f"{model_name(model)}: rank correlation of the attention weights between two seeds, smallest to largest",
                     r"\ref{sec:attention}", span(f"AttRankCorrMin{name}", f"AttRankCorrMax{name}")])
    return Table("quoted", "supplement",
                 "Values that the article quotes and that no other table holds, on the test split of the main set unless "
                 "stated. The share of the second row was not computed for the test split.", "llr",
                 [["Quantity", "Section", "Value"]], rows, size="footnotesize", wrap=0.5)


def metapath_weights(src: Sources) -> Table:
    report = src.score("han/report_summary.json")
    model = report["retained_model"]
    runs = src.score(f"{model}.json")["runs"]
    relations = list(next(iter(runs.values()))["logs"]["test"]["layer_1"])
    layers = sorted(next(iter(runs.values()))["logs"]["test"])
    rows = [[f"Layer {layer.split('_')[1]}",
             *[n3(fmean(run["logs"]["test"][layer][name] for run in runs.values())) for name in relations]]
            for layer in layers]
    return Table("metapath_weights", "supplement",
                 f"Semantic attention of {code(model)}: weight applied to each relation on the test split, mean of the "
                 f"mini-batches and of the {len(runs)} seeds. The cells are rounded: a sum quoted in the text is that of "
                 "the values before rounding.", "l" + "r" * len(relations),
                 [["", *[RELATION_NAMES[name] for name in relations]]], rows)


def search(src: Sources) -> Table:
    report, selection = src.score("ga/report_summary.json"), src.score("ga/selection.json")
    rows = []
    for method, name in METHODS.items():
        chosen, picked = report["retained"][method], selection["methods"][method]
        rows.append([name, whole(picked["distinct_evaluations"]), n4(report["search"]["best"][method]),
                     code(chosen["key"]), n4(chosen["fitness"]), n4(picked["tolerance"])])
    return Table("search", "supplement",
                 f"Search for a configuration of the HAN. Fitness: main metric on the validation split at "
                 f"{src.config('ga.hops')['ga']['hops']} hop, {len(selection['search_seeds'])} seeds during the search and "
                 f"{len(selection['seeds'])} seeds for the configuration retained.", "lrrlrr",
                 [["Method", "Configurations", "Best fitness", "Configuration retained", "Its fitness", "Tolerance"]],
                 rows, size="footnotesize")


def search_test(src: Sources) -> Table:
    report = src.score("ga/report_summary.json")
    order = ["han_2_ga", "han_2_pp_loops", "han_2_loops", "han_2", "han_2_pp", "gat_3"]
    rows: list[list[str] | str] = [[code(model), val(report["models"][model]), *result(report["models"][model])]
                                   for model in order]
    rows.append(MIDRULE)
    rows += [[minus(*[code(model) for model in name.split("_minus_")]), BLANK, *difference(gap)]
             for name, gap in report["gaps"].items()]
    return Table("search_test", "supplement",
                 f"Configuration retained by the genetic algorithm, retrained at {report['depth']} hops, "
                 f"{len(report['seeds'])} seeds: test split of the main set. " + NS_NOTE, "lrrrrrr",
                 [["Model", "Validation", *RESULT_HEAD]], rows, size="footnotesize")


def finalists(src: Sources) -> Table:
    selection = src.score("ga/selection.json")
    rows: list[list[str] | str] = []
    for method, name in METHODS.items():
        picked = selection["methods"][method]
        for index, entry in enumerate(picked["finalists"]):
            rows.append([name if index == 0 else "", code(entry["key"]), n4(entry["search_fitness"]), n4(entry["fitness"]), n4(entry["std"]),
                         whole(entry["message_edges_per_batch"]),
                         "retained" if entry["key"] == picked["chosen"] else
                         "in tolerance" if entry["key"] in picked["within_tolerance"] else ""])
        rows.append(MIDRULE)
    return Table("finalists", "supplement",
                 f"The {selection['finalists_per_method']} best configurations of each method, evaluated again on "
                 f"{len(selection['seeds'])} seeds (SD: standard deviation between these seeds; message edges: per "
                 f"mini-batch of the first epoch, self-loops excluded, mean of these {len(selection['seeds'])} seeds, so "
                 f"that a count differs slightly from that of Table~\\ref{{tab:enumeration}}). A configuration in "
                 "tolerance is within the tolerance of the best one; the lightest of them is retained.", "llrrrrl",
                 ["& & " + spanning(3, 5, "Fitness") + r" & & \\", rule(3, 5),
                  ["Method", "Configuration", "Search", "All seeds", "SD", "Message edges", ""]],
                 rows[:-1], size="footnotesize", colsep=3)


def enumeration(src: Sources) -> Table:
    stored = src.score("ga/enumeration.json")["evaluations"]
    seeds_per = src.config("ga.seeds_per_individual")["ga"]["seeds_per_individual"]
    pairs = [(entry, stored[f"{key}.loops"]) for key, entry in stored.items() if not entry["config"][LOOPS]]
    pairs.sort(key=lambda pair: -pair[1]["fitness"])
    rows = [[", ".join(RELATION_NAMES[name] for name in active(without["config"])), n4(without["fitness"]),
             n4(with_loops["fitness"]), math(delta(with_loops["fitness"] - without["fitness"], 4)),
             whole(without["message_edges_per_batch"])] for without, with_loops in pairs]
    return Table("enumeration", "supplement",
                 f"The {len(pairs)} combinations of relations with their default neighbors, without and with "
                 f"self-loops ({len(stored)} configurations). Fitness: main metric on the validation split. Message edges: "
                 f"per mini-batch of the first epoch, self-loops excluded, mean of the {seeds_per} seeds of an evaluation.",
                 "lrrrr",
                 [["Relations", "Without self-loops", "With self-loops", "Difference", "Message edges per batch"]],
                 rows, size="footnotesize")


def first_run(src: Sources) -> Table:
    folder = src.config("ga.first_run_dir")["ga"]["first_run_dir"]
    files = {"evolve": "state.json", "random": "random.json", "enumeration": "enumeration.json"}
    rows = []
    for method, name in METHODS.items():
        evaluations = src.score(f"ga/{folder}/{files[method]}")["evaluations"]
        best = max(evaluations.values(), key=lambda entry: entry["fitness"])
        rows.append([name, whole(len(evaluations)), n4(best["fitness"]), code(best["key"])])
    return Table("first_run", "supplement",
                 "First run of the search, stopped before the finalists: self-loops were not yet a gene, and every "
                 "configuration is without self-loops. Fitness: main metric on the validation split.", "lrrl",
                 [["Method", "Configurations", "Best fitness", "Best configuration"]], rows)


def subgroup_counts(src: Sources) -> Table:
    summary = src.score("subgroups/summary.json")
    rows = []
    for name, block in subgroup_blocks(summary):
        counts = block["counts"]
        cells = [f"{whole(counts['categories'][category]['references'])} / "
                 f"{whole(counts['categories'][category]['negatives'])}" for category in CATS]
        rows.append([name, whole(counts["articles"]), *cells, whole(counts["total"]["references"]),
                     whole(counts["total"]["negatives"]), math(share(counts["total"]["prevalence"]))])
    return Table("subgroup_counts", "supplement",
                 "Subgroups of the test split of the main set: citing papers, then true references / constructed "
                 "negatives by category and over the three categories, with the prevalence of the negatives. A negative "
                 "belongs to the subgroup of its own cited work.", "lrrrrrrr",
                 ["& & " + spanning(3, 5, "True references / negatives") + " & " + spanning(6, 8, "Three categories") + r" \\",
                  rule(3, 5) + " " + rule(6, 8),
                  ["Subgroup", "Citing papers", *CATEGORY_HEAD, "True references", "Negatives", "Prevalence"]],
                 rows, size="footnotesize", wrap=0.2, colsep=3)


def retracted(src: Sources) -> Table:
    scores = src.score("subgroups/summary.json")["analyses"]["retracted"]["reference_scores"]
    overall = scores["global"]
    counts = src.score("subgroups/summary.json")["analyses"]["retracted"]["cuts"][0]["outside"]["counts"]
    with_category = sum(counts["categories"][category]["references"] for category in CATS)
    rows = [["As observed", whole(overall["n_group"]), n3(overall["mean_group"]), whole(overall["n_other"]),
             n3(overall["mean_other"]), *gap_cells(overall["raw"])],
            ["Same mix of categories", whole(overall["n_group"]), n3(overall["mean_group"]), whole(with_category),
             n3(overall["mean_other_standardized"]), *gap_cells(overall["standardized"])]]
    return Table("retracted", "supplement",
                 f"Mean score of {code(scores['model'])} on the true references of the test split of the main set: "
                 "references to a retracted work against the other true references, as observed and after giving the "
                 "other references the mix of categories of the first group. The first row counts the "
                 f"{whole(overall['n_other'] - with_category)} other true references without a thematic category; the "
                 "second gives them no weight. " + NS_NOTE, "lrrrrrr",
                 ["& " + spanning(2, 3, "To a retracted work") + " & " + spanning(4, 5, "Other true references") + r" & & \\",
                  rule(2, 3) + " " + rule(4, 5),
                  ["", "References", "Mean score", "References", "Mean score", "Difference", r"95\,\% CI"]], rows)


def cost(src: Sources) -> Table:
    rows = []
    for model in [name for name in MODEL_NAMES if name in src.models()]:
        meta = src.score(f"{model}.json")
        if not meta.get("runs"):
            continue
        batch = run_mean(meta, "batch_size")
        rows.append([code(model), math(str(len(meta["runs"]))), BLANK if batch is None else whole(batch),
                     optional(run_mean(meta, "epoch_seconds")), optional(run_mean(meta, "peak_gpu_mib"), scale=1 / 1024),
                     optional(run_mean(meta, "best_epoch")), optional(run_mean(meta, "seconds"), scale=1 / 60)])
    return Table("cost", "supplement",
                 "Cost of the trained models, means over the seeds: edges per mini-batch, duration of an epoch, peak GPU "
                 "memory, epoch retained by early stopping, and duration of one training.", "lrrrrrr",
                 [["Model", "Seeds", "Batch", "Epoch (s)", "Memory (GiB)", "Epoch retained", "Training (min)"]],
                 rows, size="footnotesize")


# ---------------------------------------------------------------- controls of phase 11 (Section S12)

CONTROLS_FILE = "controls/summary.json"     # written by citation_relevance.eval.report_controls
DECOMPOSITION_ROWS = (("total", "gat", "mlp_plain", "counts and message passing"),
                      ("counts_without_messages", "mlp", "mlp_plain", "counts, without message passing"),
                      ("messages_with_counts", "gat", "mlp", "message passing, counts read"),
                      ("messages_without_counts", "gat_plain", "mlp_plain", "message passing, without counts"),
                      ("counts_with_messages", "gat", "gat_plain", "counts, with message passing"))
FEATURE_ROWS = {"pair_counts": "four pair counts", "in_degree": "number of citing works of the cited work",
                "counts_vs_text": "counts without embeddings against embeddings without counts"}


def control_result(entry: dict[str, Any]) -> list[str]:
    """Cells of `result` for a model of the summary of the controls."""
    return [n3(entry["test"][MAIN]["mean"]), math(bracket(*entry["interval"][MAIN])),
            *[n3(entry["test"][f"auc_pr/{name}"]["mean"]) for name in CATS]]


def controls_decomposition(src: Sources) -> Table:
    summary = src.score(CONTROLS_FILE)
    split, plain = summary["decomposition"], summary["models"]
    extra = {gap["what"]: gap for gap in summary["feature_gaps"]}
    shown = {**{role: split["models"][role] for role in ("mlp_plain", "mlp", "gat_plain", "gat")},
             **{model: plain[model] for gap in extra.values() for model in (gap["first"], gap["second"])
                if model not in split["roles"].values()}}
    tags = {entry["model"]: tag(index) for index, entry in enumerate(shown.values())}
    rows: list[list[str] | str] = [[f"{tags[entry['model']]} {model_name(entry['model'])}", math(str(len(entry["seeds"]))),
                                    *control_result(entry)] for entry in shown.values()]
    rows.append(MIDRULE)
    roles = split["roles"]
    for key, first, second, what in DECOMPOSITION_ROWS:
        rows.append([f"{minus(tags[roles[first]], tags[roles[second]])}: {what}", BLANK, *difference(split["gaps"][key]["keys"])])
    rows.append([minus(tags[roles["gat_plain"]], tags[roles["mlp"]]), BLANK,
                 *difference(src.gap(roles["gat_plain"], roles["mlp"]))])
    rows.append(MIDRULE)
    for what, title in FEATURE_ROWS.items():
        gap = extra[what]
        rows.append([f"{minus(tags[gap['first']], tags[gap['second']])}: {title}", BLANK, *difference(gap["keys"])])
    return Table("controls_decomposition", "supplement",
                 "Structure counts and message passing on the test split of the main set, means over the seeds: main "
                 f"metric with its {level(src)} interval and AUC-PR by category. A model without structure counts reads the "
                 "cosine similarity and the five metadata features only. Middle part: paired differences that split what "
                 "the graph adds, in both orders; the two orders do not give the same parts, which overlap. Lower part: "
                 "paired differences between models that read different edge features, without any new training."
                 + ns_note(rows), "lrrrrrr", [["Model", "Seeds", *RESULT_HEAD]], rows, size="footnotesize", wrap=0.38)


ARCHITECTURE_ROWS = (("total", "gat", "mlp_plain", "counts and message passing"),
                     ("counts_without_messages", "mlp", "mlp_plain", "counts, without message passing"),
                     ("messages_with_counts", "gat", "mlp", "message passing, counts read"),
                     ("messages_without_counts", "gat_plain", "mlp_plain", "message passing, without counts"),
                     ("counts_with_messages", "gat", "gat_plain", "counts, with message passing"))


def controls_architecture(src: Sources) -> Table:
    """Control 6 (phase R9): the decomposition of ``controls_decomposition`` with the network with zero hops in the
    place of the perceptron, and the two decompositions side by side."""
    summary = src.score(CONTROLS_FILE)
    six, first = summary["architecture"], summary["decomposition"]
    shown = [six["models"][role] for role in ("mlp_plain", "mlp", "gat_plain", "gat")]
    tags = {entry["model"]: tag(index) for index, entry in enumerate(shown)}
    rows: list[list[str] | str] = [[f"{tags[entry['model']]} {model_name(entry['model'])}", math(str(len(entry["seeds"]))),
                                    *control_result(entry)] for entry in shown]
    rows.append(MIDRULE)
    roles = six["roles"]
    for key, one, two, what in ARCHITECTURE_ROWS:
        rows.append([f"{minus(tags[roles[one]], tags[roles[two]])}: {what}", BLANK, *difference(six["gaps"][key]["keys"])])
    rows.append([f"{minus(tags[roles['mlp']], tags[roles['gat_plain']])}: counts against message passing, same position", BLANK,
                 *difference(six["equal"]["keys"])])
    rows.append(MIDRULE)
    for key, _, _, what in ARCHITECTURE_ROWS:
        rows.append([f"Against the Embedding MLP: {what}", BLANK, *difference(first["gaps"][key]["keys"])])
    rows.append(["Against the Embedding MLP: counts against message passing, same position", BLANK,
                 *difference(first["equal"]["keys"])])
    return Table("controls_architecture", "supplement",
                 "Structure counts and message passing at equal architecture, test split of the main set, means over the "
                 f"seeds: main metric with its {level(src)} interval and AUC-PR by category. The model without message passing "
                 "is the network with zero hops, the code and the hyperparameters of the GAT without any message-passing "
                 "layer, with and without the five structure counts. Middle part: paired differences that split what the "
                 "graph adds, in both orders, and the difference between the two contributions at the same position. Lower "
                 "part: the same differences when the model without message passing is the Embedding MLP "
                 "(Table~\\ref{tab:controls-decomposition})." + ns_note(rows),
                 "lrrrrrr", [["Model", "Seeds", *RESULT_HEAD]], rows, size="footnotesize", wrap=0.38)


def controls_one_end(src: Sources) -> Table:
    summary = src.score(CONTROLS_FILE)
    end, five, chance = summary["one_end"], summary["neighbourhood"], summary["chance"]
    order = [end["models"]["mlp_citing"], end["models"]["gat_citing"], end["models"]["mlp_cited"], five["model"],
             end["models"]["gat_cited_noedge"], end["models"]["gat_cited"]]
    tags = {entry["model"]: tag(index) for index, entry in enumerate(order)}
    roc = lambda entry: [n3(entry["test"][f"auc_roc/{name}"]["mean"]) for name in CATS]
    rows: list[list[str] | str] = [[f"{tags[entry['model']]} {model_name(entry['model'])}", *control_result(entry), *roc(entry)]
                                   for entry in order]
    rows.append(["Chance (prevalence)", n3(chance[MAIN]), BLANK, *[n3(chance[f"auc_pr/{name}"]) for name in CATS],
                 *[n3(0.5)] * len(CATS)])
    rows.append(MIDRULE)
    gaps = [five["gap"], end["gaps"]["gat_cited_noedge_minus_mlp_cited"], five["indirect"],
            end["gaps"]["gat_cited_minus_gat_cited_noedge"], end["gaps"]["gat_citing_minus_mlp_citing"]]
    for gap in gaps:
        rows.append([minus(tags[gap["first"]], tags[gap["second"]]), *difference(gap["keys"]), *[BLANK] * len(CATS)])
    return Table("controls_one_end", "supplement",
                 f"Models that read one end of an edge, {seeds_text(end['seeds'])}, test split of the main set: main metric "
                 f"with its {level(src)} interval, AUC-PR and AUC-ROC by category. The three GATs that read the cited work "
                 "have no edge feature and differ by what reaches the cited work in a mini-batch: everything; "
                 "everything but the two messages between the ends of the edge to classify; nothing that comes from the "
                 f"citing paper, removed from the subgraph of the cited work at every hop. Lower part: paired differences; "
                 f"the first one is the difference that the rule of the control judges (threshold "
                 f"{number(five['threshold'], 2)})." + ns_note(rows),
                 "lrrrrrrrr",
                 ["& " + spanning(2, 3, "Mean AUC-PR") + " & " + spanning(4, 6, "AUC-PR") + " & " + spanning(7, 9, "AUC-ROC") + r" \\",
                  rule(2, 3) + " " + rule(4, 6) + " " + rule(7, 9),
                  ["Model", "Value", r"95\,\% CI", *CATEGORY_HEAD, *CATEGORY_HEAD]], rows, size="footnotesize", wrap=0.29,
                 colsep=3)


def seed_variation(src: Sources) -> Table:
    summary = src.score(CONTROLS_FILE)
    rows = []
    for model in MODEL_NAMES:
        entry = numbers.control_entries(summary).get(model)
        if entry is None or len(entry["seeds"]) < 2:
            continue
        test = entry["test"][MAIN]
        rows.append([code(model), math(str(len(entry["seeds"]))), n3(test["mean"]), n4(test["std"]), n3(test["min"]),
                     n3(test["max"]), n4(entry["val"][MAIN]["std"])])
    return Table("seed_variation", "supplement",
                 "Variation between training seeds: main metric on the test split of the main set, with its mean, its "
                 "standard deviation, and its smallest and largest value among the seeds; last column: standard deviation "
                 "on the validation split, which the selection rules use as their tolerance. The models with one seed "
                 "are deterministic and are left out. The bootstrap intervals of the other tables do not include this "
                 "variation.", "lrrrrrr",
                 ["& & " + spanning(3, 6, "Test") + r" & Validation \\", rule(3, 6),
                  ["Model", "Seeds", "Mean", "Std", "Min", "Max", "Std"]], rows, size="footnotesize")


def small_gaps(src: Sources) -> Table:
    summary = src.score(CONTROLS_FILE)
    rows = []
    for gap in summary["paper_gaps"]:
        if not gap["small"]:
            continue
        main = gap["keys"][MAIN]
        by_seed = main["by_seed"]
        rows.append([code(gap["first"]), code(gap["second"]), math(str(len(gap["seeds"]))), *gap_cells(main),
                     n4(gap["tolerance"]), math(delta(by_seed["min"])), math(delta(by_seed["max"])),
                     math(f"{by_seed['same_sign']}/{by_seed['n']}"), "yes" if gap["within_tolerance"] else "no"])
    return Table("small_gaps", "supplement",
                 f"The paired differences of the article that are below {number(summary['small_gap'], 2)} in absolute "
                 "value, on the main metric of the test split: difference and bootstrap interval; larger of the standard "
                 "deviations between seeds of the two models; smallest and largest difference among the seeds; number of "
                 "seeds whose difference has the sign of the mean; and whether the difference stays within the standard "
                 "deviation between seeds. " + NS_NOTE, "llrrrrrrrl",
                 [["Model", "Minus", "Seeds", "Difference", r"95\,\% CI", "Seed std", "Min", "Max", "Same sign", "Within"]],
                 rows, size="footnotesize", colsep=3)


def hyperparameters_gnn(src: Sources) -> Table:
    cfg = src.config("gat.search.space, han.search.space")
    found = {family: src.score(f"{family}/search.json") for family in ("gat", "han")}
    space = lambda family, name: (
        f"{values(cfg[family]['search']['space'][name])}" + (", logarithmic scale" if name == "lr" else ""))
    rows = [[code(name), *[cell for family in found for cell in (space(family, name), plain(found[family]["best_params"][name]))]]
            for name in cfg["gat"]["search"]["space"]]
    head = "".join(" & " + spanning(2 + 2 * i, 3 + 2 * i,
                                    f"{family.upper()}, searched with {hop_count(found[family]['hops'])}, {found[family]['trials_run']} trials")
                   for i, family in enumerate(found))
    return Table("hyperparameters_gnn", "supplement",
                 "Hyperparameters of the GAT and of the HAN: space searched on the validation split and value retained.",
                 "lrrrr", [head + r" \\", rule(2, 3) + " " + rule(4, 5), ["", "Space", "Retained", "Space", "Retained"]],
                 rows, size="footnotesize")


def hyperparameters_baselines(src: Sources) -> Table:
    rows = []
    for model in src.score("evaluation_summary.json")["models"]:
        meta = src.score(f"{model}.json")
        if not meta.get("hyperparameters"):
            continue
        tried = meta.get("configurations_tried")
        rows.append([code(model), settings(meta["hyperparameters"]),
                     code(meta["hyperparameters_from"]) if meta.get("hyperparameters_from") else BLANK,
                     BLANK if tried is None else whole(tried)])
    return Table("hyperparameters_baselines", "supplement",
                 "Hyperparameters retained for the models without message passing, the model whose search they come from, "
                 "and the number of configurations tried.", "llll",
                 [["Model", "Hyperparameters retained", "Taken from", "Tried"]], rows,
                 size="footnotesize", colsep=3, spec=r"@{}l>{\raggedright\arraybackslash}p{0.4\linewidth}lr@{}")


def search_spaces(src: Sources) -> Table:
    cfg = src.config("baselines, mlp.search.space")
    families = {"Logistic regression": cfg["baselines"]["logistic_regression"],
                "Gradient boosting": cfg["baselines"]["gradient_boosting"], "MLP": cfg["mlp"]["search"]["space"]}
    rows: list[list[str] | str] = []
    for family, space in families.items():
        rows += [[family if index == 0 else "", code(name), values(choices)] for index, (name, choices) in enumerate(space.items())]
        rows.append(MIDRULE)
    return Table("search_spaces", "supplement",
                 "Spaces searched for the models without message passing (the learning rate and the number of layers of the MLP "
                 "are given by their two bounds).", "lll", [["Model", "Hyperparameter", "Values or bounds"]], rows[:-1])


ARTICLE: list[Callable[[Sources], Table]] = [data, main_results, depth, han_diagnostics, attention, subgroups]
SUPPLEMENT: list[Callable[[Sources], Table]] = [
    models, corpus, splits, main_set, features, graph, baselines, main_full, other_metrics, variant, gatv2, han, han_gaps,
    metapath_weights, quoted, search, search_test, finalists, enumeration, first_run, subgroup_counts, retracted, cost,
    hyperparameters_gnn, hyperparameters_baselines, search_spaces, controls_decomposition, controls_architecture,
    controls_one_end,
    seed_variation, small_gaps]
TABLES = [*ARTICLE, *SUPPLEMENT]


def build(src: Sources) -> list[Table]:
    """Every table, each with the files its numbers were read in."""
    built = []
    for make in TABLES:
        src.used.clear()
        table = make(src)
        table.sources = sorted(src.used)
        built.append(table)
    src.used.clear()
    return built
