"""HAN edge classifier on the metapath graph.

Model: the same projection of the SPECTER2 embeddings and the same edge classifier as the GAT
(``models.gat``); the encoder is one ``HANConv`` per hop, with a residual connection, on the papers
linked by P-P (two relations: an article receives from its references, and from the papers citing
it), P-A-P, P-S-P and P-T-P. The variant ``pp`` (``han_<d>_pp``) is the same model on the two
citation relations only: full HAN minus this variant is what the metadata bring.

The training loop, the files and the rules (main set, views, every edge scored, search without the
test split) are those of ``models.gat``; this module only registers the architecture.

What ``HANConv`` of PyG does not return is recomputed by ``DetailedHANConv`` from the same parameters:

* the attention between neighbours of one relation (here "references": the weight an article gives
  to each of its references; inside a relation the weights of a node sum to 1);
* the semantic attention. PyG computes one weight per relation **for the whole mini-batch** (the
  scores are averaged over the nodes before the softmax). The weights really used are logged per
  layer; the per-node weights (same formula without the average) are a diagnostic, recorded for the
  two ends of every edge.

Steps: ``estimate`` (duration of the whole phase, before launching anything), ``search``, ``depths``,
``complete``, ``pp``.

Diagnostics of phase 8b (where the gap between the citation-only HAN and the GAT comes from; every decision reads
the validation split only, and the retained HAN is never changed here):

* ``han_0``: no message passing, with the hyper-parameters of the HAN (``gat_0`` has those of the GAT);
* ``pp_loops``: the citation-only HAN with a self-loop in every relation, as in Wang et al. (2019), where the
  metapath-based neighbours of a node include the node itself; ``GATConv`` adds self-loops, ``HANConv`` does not;
* ``pp_gathp``: the citation-only HAN unchanged, with the hyper-parameters of the GAT (a control, not an architecture);
* ``pp_joint``: ``pp_loops`` with one softmax over the incoming edges of both relations instead of one softmax per
  relation followed by the semantic attention; trained only when neither of the two above closes half of the gap;
* ``nearest``: the full HAN where the capped neighbours of some metapaths are the nearest by embedding similarity.

Steps: ``diag-stats``, ``diag-zero``, ``diag-loops``, ``diag-hp``, ``diag-second``, ``diag-nearest-build``,
``diag-nearest``; they write ``han/diagnostics.json``.

Phase 9: ``loops`` is the full HAN with a self-loop in every relation (step ``loops``). It replaces the retained HAN
as the reference only when it exceeds it on validation by more than the tolerance between seeds
(``han/reference.json``).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch_geometric.nn import HANConv
from torch_geometric.utils import softmax

from citation_relevance.data.extract import write_json_atomic
from citation_relevance.eval.scores import load_scores
from citation_relevance.graph.build import (
    CITED_BY,
    CITES,
    LEVELS,
    METAPATHS,
    build_nearest_metapaths,
    load_metapaths,
    load_store,
    metapath_graph,
    metapaths_file,
    supervised_edges,
    visible_edges,
)
from citation_relevance.graph.loaders import link_loader, restrict
from citation_relevance.models.gat import (
    ARCHITECTURES,
    Architecture,
    GraphData,
    depth_choice,
    edge_attention,
    family_file,
    largest,
    model_name,
    read_json,
    run_model,
    scores_dir,
    search,
    setup,
    time_batches,
)
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("han")

FAMILY = "han"
CITATIONS = (CITES, CITED_BY)                                    # P-P, as two relations
RELATIONS = (*CITATIONS, *[("paper", name, "paper") for name in METAPATHS])
RELATION_KEYS = {CITED_BY: "references", CITES: "cited_by", **{("paper", name, "paper"): name for name in METAPATHS}}


@dataclass(frozen=True)
class Variant:
    """What a variant of the HAN (``extra``) changes: the relations the model reads, a self-loop in every relation,
    one softmax over the edges of every relation, and the graph its mini-batches are sampled on (``pp``: citations
    only; ``none``: the capped metapaths drawn at random; ``nearest``: the nearest-neighbour metapaths). Variants
    with the same ``graph`` share their mini-batches."""

    relations: tuple[tuple[str, str, str], ...] = RELATIONS
    self_loops: bool = False
    joint: bool = False
    graph: str = "none"
    # a configuration of the genetic algorithm (phase 9); None for the fixed variants above
    metapaths: tuple[tuple[str, str, int], ...] | None = None    # (metapath, "random" or "nearest", neighbours kept)
    citers: int | None = None                                    # citing papers sampled at the first hop


VARIANTS: dict[str, Variant] = {
    "none": Variant(),
    "loops": Variant(self_loops=True),                    # the full HAN of Wang et al. (2019): a node is its own neighbour
    "nearest": Variant(graph="nearest"),
    "pp": Variant(CITATIONS, graph="pp"),
    "pp_gathp": Variant(CITATIONS, graph="pp"),
    "pp_loops": Variant(CITATIONS, self_loops=True, graph="pp"),
    "pp_joint": Variant(CITATIONS, self_loops=True, joint=True, graph="pp"),
}


def relations_of(extra: str) -> tuple[tuple[str, str, str], ...]:
    return VARIANTS[extra].relations


def first_per_target(index: torch.Tensor, count: int) -> torch.Tensor:
    """The first ``count`` neighbours of every target of a capped metapath file, whose edges are grouped by target.
    In the files drawn at random the neighbours of a target are in random order (a nested uniform subset); in the
    nearest-neighbour files they are sorted by decreasing similarity (the ``count`` nearest)."""
    target = index[1]
    if len(target) and not bool((target[1:] >= target[:-1]).all()):
        raise ValueError("les arêtes du méta-chemin ne sont pas groupées par cible")
    sizes = torch.bincount(target)
    rank = torch.arange(len(target)) - (torch.cumsum(sizes, 0) - sizes)[target]
    return index[:, rank < count]


def configured_graph(bundle: GraphData, split: str, variant: Variant) -> Any:
    """The view of a split for a configuration of the genetic algorithm: the citations of the view, and for every
    active metapath the neighbours of the chosen file (random or nearest) cut to the chosen number. Everything
    comes from the files of the view: nothing becomes visible that the view does not hold."""
    chosen = {name: first_per_target(bundle.metapaths(split, mode)[name], count) for name, mode, count in variant.metapaths}
    return metapath_graph(bundle.store, chosen, split)


def configured_neighbours(variant: Variant, cfg: dict) -> dict[tuple, list[int]]:
    """Neighbours sampled per hop for the citation relations of a configuration: an inactive relation is never
    followed; the outgoing references are all kept at the first hop (configuration of the loaders); the citing
    papers sampled at the first hop are those of the configuration."""
    out = {}
    for relation, key in ((CITED_BY, "references"), (CITES, "citations")):
        values = list(cfg[key])
        if relation not in variant.relations:
            values = [0] * len(values)
        elif relation == CITES and variant.citers is not None:
            values[0] = variant.citers
        out[relation] = values
    return out


# ====================================================================== mini-batches
@dataclass
class HeteroBatch:
    """A mini-batch of papers with one set of message edges per relation."""

    n_id: torch.Tensor                                   # paper number of every node
    edges: dict[tuple[str, str, str], torch.Tensor]      # relation -> (2, e) local edges, source -> target
    index: torch.Tensor                                  # (2, b) local ends of the edges to classify: citing, cited
    attr: torch.Tensor                                   # (b, 11) edge features
    target: torch.Tensor                                 # (b,) 1 for an irrelevant reference
    position: torch.Tensor                               # (b,) position of each edge in the supervised edges given

    def to(self, device: torch.device) -> HeteroBatch:
        return HeteroBatch(n_id=self.n_id.to(device), edges={key: value.to(device) for key, value in self.edges.items()},
                           index=self.index.to(device), attr=self.attr.to(device), target=self.target.to(device),
                           position=self.position.to(device))

    @property
    def n_messages(self) -> int:
        return sum(int(value.shape[1]) for value in self.edges.values())


def han_batches(bundle: GraphData, split: str, edges: dict[str, torch.Tensor], hops: int, shuffle: bool, seed: int,
                batch_size: int, extra: str) -> tuple[Any, int]:
    """Mini-batches with neighbor sampling on the metapath graph of the view (citations only for ``pp``)."""
    variant = VARIANTS[extra]
    key = ("han", split, variant.graph)  # the variants on the same graph share it, hence their mini-batches
    if key not in bundle.cache:          # no features inside: they stay on the device
        if variant.metapaths is not None:
            bundle.cache[key] = configured_graph(bundle, split, variant)
        else:
            bundle.cache[key] = (bundle.graph(split) if variant.graph == "pp" else metapath_graph(
                bundle.store, bundle.metapaths(split, "nearest" if variant.graph == "nearest" else "random"), split))
    relations = variant.relations
    neighbours = configured_neighbours(variant, bundle.loader_cfg) if variant.metapaths is not None else None
    loader = link_loader(bundle.cache[key], edges, bundle.loader_cfg, shuffle=shuffle, seed=seed, batch_size=batch_size,
                         hops=hops, neighbours=neighbours)

    def iterate() -> Iterator[HeteroBatch]:
        for batch in loader:
            store = batch[CITES]
            yield HeteroBatch(n_id=batch["paper"].n_id, edges={relation: batch[relation].edge_index for relation in relations},
                              index=store.edge_label_index, attr=edges["attr"][store.input_id],
                              target=1 - store.edge_label, position=store.input_id)

    return iterate, len(loader)


# ====================================================================== model
class DetailedHANConv(HANConv):
    """``HANConv`` on papers only, able to return its attention weights.

    ``detailed`` computes what ``forward`` computes, with the same parameters, and also returns the semantic
    weights of the mini-batch (those really applied), the semantic weights each node would get on its own, and the
    attention between neighbours of one relation.
    """

    def detailed(self, x: torch.Tensor, edges: dict[tuple[str, str, str], torch.Tensor],
                 relation: tuple[str, str, str]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        heads, dim = self.heads, self.out_channels // self.heads
        x = self.proj["paper"](x).view(-1, heads, dim)
        outs, alpha = [], None
        for edge_type, edge_index in edges.items():
            key = "__".join(edge_type)
            alpha_src, alpha_dst = (x * self.lin_src[key]).sum(dim=-1), (x * self.lin_dst[key]).sum(dim=-1)
            outs.append(torch.relu(self.propagate(edge_index, x=(x, x), alpha=(alpha_src, alpha_dst))))
            if edge_type == relation:        # the weights ``message`` computes for this relation, averaged over the heads
                raw = torch.nn.functional.leaky_relu(alpha_src[edge_index[0]] + alpha_dst[edge_index[1]], self.negative_slope)
                alpha = softmax(raw, edge_index[1], num_nodes=x.shape[0]).mean(dim=1)
        stack = torch.stack(outs)                                              # relations x nodes x channels
        scores = (self.q * torch.tanh(self.k_lin(stack))).sum(dim=-1)          # relations x nodes
        semantic = torch.softmax(scores.mean(dim=1), dim=0)                    # one weight per relation for the batch
        out = (semantic.view(-1, 1, 1) * stack).sum(dim=0)
        return out, {"semantic": semantic, "semantic_per_node": torch.softmax(scores, dim=0), "alpha": alpha}


class JointHANConv(DetailedHANConv):
    """The same projection and the same attention vectors per relation, but **one softmax per node over its incoming
    edges of every relation**, and no semantic attention: how much a node listens to a relation depends on the node
    and on the head, as in ``GATConv`` with the direction as an edge attribute. (``q`` and ``k_lin`` are unused.)

    What ``detailed`` returns under ``semantic`` is then the share of the attention each relation receives (mean over
    the nodes of the mini-batch), and under ``semantic_per_node`` that share for every node.
    """

    def detailed(self, x: torch.Tensor, edges: dict[tuple[str, str, str], torch.Tensor],
                 relation: tuple[str, str, str] | None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        heads, dim, n = self.heads, self.out_channels // self.heads, x.shape[0]
        x = self.proj["paper"](x).view(-1, heads, dim)
        raw, sizes = [], []
        for edge_type, edge_index in edges.items():
            key = "__".join(edge_type)
            alpha_src, alpha_dst = (x * self.lin_src[key]).sum(dim=-1), (x * self.lin_dst[key]).sum(dim=-1)
            raw.append(torch.nn.functional.leaky_relu(alpha_src[edge_index[0]] + alpha_dst[edge_index[1]], self.negative_slope))
            sizes.append(edge_index.shape[1])
        src, dst = torch.cat(list(edges.values()), dim=1)
        weights = softmax(torch.cat(raw), dst, num_nodes=n)                        # edges of every relation x heads
        out = torch.zeros_like(x).index_add_(0, dst, weights.unsqueeze(-1) * x[src])
        mean, per_node, alpha = weights.mean(dim=1), [], None
        for edge_type, part, part_dst in zip(edges, mean.split(sizes), dst.split(sizes), strict=True):
            per_node.append(torch.zeros(n, device=x.device).index_add_(0, part_dst, part))
            if edge_type == relation:
                alpha = part
        per_node = torch.stack(per_node)                                           # relations x nodes
        return torch.relu(out.view(n, self.out_channels)), {"semantic": per_node.mean(dim=1), "semantic_per_node": per_node,
                                                            "alpha": alpha}

    def forward(self, x_dict: dict[str, torch.Tensor], edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
                ) -> dict[str, torch.Tensor]:
        return {"paper": self.detailed(x_dict["paper"], edge_index_dict, None)[0]}


def with_self_loops(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """The edges followed by one self-loop per node (the views hold no citation of a paper by itself)."""
    return torch.cat([edge_index, torch.arange(n, device=edge_index.device).repeat(2, 1)], dim=1)


class EdgeHAN(torch.nn.Module):
    def __init__(self, in_dim: int, n_features: int, layers: int, hidden: int, heads: int, dropout: float,
                 classifier_width: int, relations: tuple[tuple[str, str, str], ...] = RELATIONS, self_loops: bool = False,
                 joint: bool = False) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError("la taille cachée doit être un multiple du nombre de têtes")
        self.relations = tuple(relations)
        self.self_loops = self_loops
        self.project = torch.nn.Linear(in_dim, hidden)                     # the same projection as the GAT
        layer = JointHANConv if joint else DetailedHANConv
        self.convs = torch.nn.ModuleList(layer(hidden, hidden, (["paper"], list(self.relations)), heads=heads)
                                         for _ in range(layers))
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Sequential(torch.nn.Linear(4 * hidden + n_features, classifier_width), torch.nn.ReLU(),
                                              torch.nn.Dropout(dropout), torch.nn.Linear(classifier_width, 1))
        self._log: list[torch.Tensor] = []            # semantic weights of the mini-batches, layers x relations

    def forward(self, x: torch.Tensor, batch: HeteroBatch, attention: bool = False,
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Logit of every edge to classify. With ``attention``: the attention of the citing article on each of these
        references (last layer) and the per-node semantic weights of the two ends; the semantic weights of the
        mini-batch are logged for every layer (``pop_log``)."""
        h = self.dropout(torch.relu(self.project(x[batch.n_id])))
        per_edge, semantic = None, []
        given = {relation: batch.edges[relation] for relation in self.relations} if len(self.convs) else {}   # none at depth 0
        edges = {relation: with_self_loops(index, len(batch.n_id)) for relation, index in given.items()} if self.self_loops else given
        for i, conv in enumerate(self.convs):
            if attention:
                out, detail = conv.detailed(h, edges, CITED_BY)
                semantic.append(detail["semantic"])
                if i == len(self.convs) - 1:
                    per_edge = {}
                    if CITED_BY in given:                     # no attention on the references without that relation
                        src, dst = given[CITED_BY]            # cited -> citing: what an article receives from its references
                        alpha = detail["alpha"][:src.shape[0]]    # self-loops, if any, come after the given edges
                        per_edge = edge_attention(src, dst, alpha, batch.index, len(batch.n_id))
                    for r, relation in enumerate(self.relations):
                        weights = detail["semantic_per_node"][r]
                        per_edge[f"citing_{RELATION_KEYS[relation]}"] = weights[batch.index[0]]
                        per_edge[f"cited_{RELATION_KEYS[relation]}"] = weights[batch.index[1]]
            else:
                out = conv({"paper": h}, edges)["paper"]
            h = h + self.dropout(out)                         # residual: the signal of the pair itself is kept
        if attention:
            self._log.append(torch.stack(semantic).detach().cpu())
        citing, cited = h[batch.index[0]], h[batch.index[1]]
        pair = torch.cat([citing, cited, (citing - cited).abs(), citing * cited, batch.attr], dim=1)
        return self.classifier(pair).squeeze(1), per_edge

    def pop_log(self) -> dict[str, Any]:
        """Semantic weights really applied, averaged over the mini-batches seen since the last call:
        ``{"layer_1": {relation: weight}, ...}``."""
        mean = torch.stack(self._log).mean(dim=0) if self._log else torch.zeros(0, len(self.relations))
        self._log = []
        return {f"layer_{i + 1}": {RELATION_KEYS[relation]: float(layer[r]) for r, relation in enumerate(self.relations)}
                for i, layer in enumerate(mean)}


def build_han(in_dim: int, n_features: int, hops: int, hp: dict, extra: str = "none") -> EdgeHAN:
    variant = VARIANTS[extra]
    return EdgeHAN(in_dim, n_features, hops, hp["hidden"], hp["heads"], hp["dropout"], hp["classifier_width"],
                   variant.relations, self_loops=variant.self_loops, joint=variant.joint)


ARCHITECTURES[FAMILY] = Architecture(family=FAMILY, build=build_han, batches=han_batches)


# ====================================================================== steps
def han_file(cfg_all: dict, name: str) -> Any:
    return family_file(cfg_all, FAMILY, name)


def run_han(cfg_all: dict, bundle: GraphData, device: torch.device, hops: int, extra: str, seeds: list[int],
            hp: dict, hp_from: str | None = None) -> dict[int, float]:
    return run_model(cfg_all, bundle, device, hops, extra, seeds, hp, conv=FAMILY, hp_from=hp_from)


def measure(bundle: GraphData, device: torch.device, hp: dict, hops: int, extra: str, batch_size: int,
            fit: dict, val: dict) -> dict[str, Any]:
    """Time of a mini-batch and peak memory of one configuration; ``fits`` is False when the memory cap is exceeded."""
    entry: dict[str, Any] = {"hidden": hp["hidden"], "hops": hops, "extra": extra, "batch_size": batch_size}
    model = build_han(bundle.x.shape[1], fit["attr"].shape[1], hops, hp, extra).to(device)
    torch.cuda.reset_peak_memory_stats()
    try:
        train_provider, n_train = bundle.provider("train", fit, hops, True, 0, batch_size, extra, FAMILY)
        val_provider, n_val = bundle.provider("val", val, hops, False, 0, batch_size, extra, FAMILY)
        train_step = time_batches(model, bundle.x, train_provider, device, 10, training=True)
        val_step = time_batches(model, bundle.x, val_provider, device, 5, training=False)
        entry.update(fits=True, train_step_seconds=round(train_step, 3), val_step_seconds=round(val_step, 3),
                     train_batches=n_train, val_batches=n_val, epoch_seconds=round(n_train * train_step + n_val * val_step, 1),
                     peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    except torch.OutOfMemoryError:
        entry.update(fits=False)
    del model
    torch.cuda.empty_cache()
    return entry


def run_estimate(cfg_all: dict) -> None:
    """Duration of the whole phase before launching it. For every hidden size of the search space and every depth:
    the largest batch size that fits under the memory cap, the time of a mini-batch and the peak memory, for the
    full HAN and for the citation-only variant. The durations are given for the hidden sizes that fit at every
    depth with the configured batch size."""
    cfg = cfg_all[FAMILY]
    budget = cfg["search"]
    bundle, device = setup(cfg_all, "Mesure de durée du HAN", eval_splits=("val",))
    fit = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    val = restrict(bundle.supervised("val"), bundle.supervised("val")["in_main_set"])
    sizes = [cfg["batch_size"] // d for d in (1, 2, 4)]
    deepest = max(cfg["depths"])
    measures: dict[str, list[dict]] = {}
    for hidden in budget["space"]["hidden"]:
        hp = {**largest(budget["space"]), "hidden": hidden}
        for extra, hops in [("none", h) for h in cfg["depths"]] + [("pp", deepest)]:
            tried = []
            for batch_size in sizes:                     # stop at the first batch size that fits
                tried.append(measure(bundle, device, hp, hops, extra, batch_size, fit, val))
                logger.info("%s", tried[-1])
                if tried[-1]["fits"]:
                    break
            measures[f"{model_name(hops, extra, FAMILY)}@{hidden}"] = tried
    hours: dict[str, dict] = {}
    for hidden in budget["space"]["hidden"]:
        last = {key.split("@")[0]: tried[-1] for key, tried in measures.items() if key.endswith(f"@{hidden}")}
        if not all(entry["fits"] and entry["batch_size"] == cfg["batch_size"] for entry in last.values()):
            continue                                     # this hidden size needs a smaller batch somewhere
        first = last[model_name(budget["hops"], "none", FAMILY)]
        search_epoch = budget["train_fraction"] * first["train_batches"] * first["train_step_seconds"] \
            + first["val_batches"] * first["val_step_seconds"]
        hours[str(hidden)] = {}
        for label, n_epochs in (("expected", cfg["expected_epochs"]), ("max", cfg["max_epochs"])):
            runs = {d: n_epochs * last[model_name(d, "none", FAMILY)]["epoch_seconds"] for d in cfg["depths"]}
            parts = {"search": budget["n_trials"] * budget["max_epochs"] * search_epoch * (0.6 if label == "expected" else 1.0),
                     "depths": cfg["depth_seeds"] * sum(runs.values()),
                     "complete_deepest": (len(cfg_all["seeds"]) - cfg["depth_seeds"]) * runs[deepest],
                     "pp_deepest": cfg["depth_seeds"] * n_epochs * last[model_name(deepest, "pp", FAMILY)]["epoch_seconds"]}
            hours[str(hidden)][label] = {**{k: round(v / 3600, 2) for k, v in parts.items()},
                                         "total_hours": round(sum(parts.values()) / 3600, 2)}
    write_json_atomic(han_file(cfg_all, "estimate.json"), {
        "batch_sizes_tried": sizes, "measures": measures, "hours": hours,
        "epochs_assumed": {"expected": cfg["expected_epochs"], "max": cfg["max_epochs"]},
        "note": "complete and pp are counted at the deepest depth; a shallower retained depth costs less"})
    for key, tried in measures.items():
        print(key, " | ".join(f"lot {e['batch_size']}: " + (f"{e['epoch_seconds']} s par époque, pic {e['peak_gpu_mib'] / 1024:.1f} Gio"
                                                           if e["fits"] else "hors mémoire") for e in tried))
    for hidden, by_label in hours.items():
        for label, values in by_label.items():
            print(f"taille cachée {hidden}, durée {label} de la phase : {values['total_hours']} h ({values})")
    if not hours:
        print("aucune taille cachée ne tient à toutes les profondeurs avec le lot configuré")


def run_search(cfg_all: dict) -> None:
    bundle, device = setup(cfg_all, "Recherche d'hyperparamètres du HAN", eval_splits=("val",))     # no test split
    result = search(cfg_all[FAMILY], bundle, device, cfg_all["seeds"][0], conv=FAMILY)
    write_json_atomic(han_file(cfg_all, "search.json"), result)
    logger.info("%d essais en %.0f s, meilleur %.4f avec %s", result["trials_run"], result["seconds"],
                result["best_val_main_metric"], result["best_params"])


def saved_validation(cfg_all: dict, bundle: GraphData, name: str, seeds: list[int]) -> list[float]:
    """Validation main metric of a model already trained, read from its saved scores."""
    scores, _ = load_scores(scores_dir(cfg_all), name, bundle.data.sets)
    return [bundle.data.selection_metric(scores[seed]["val"]) for seed in seeds]


def depth_zero_validation(cfg_all: dict, bundle: GraphData, seeds: list[int]) -> list[float]:
    """Validation main metric of the model without message passing of phase 7 (``gat_0``), read from its scores."""
    return saved_validation(cfg_all, bundle, model_name(0), seeds)


def run_depths(cfg_all: dict) -> None:
    cfg = cfg_all[FAMILY]
    bundle, device = setup(cfg_all, "Entraînement du HAN par profondeur")
    hp = read_json(han_file(cfg_all, "search.json"))["best_params"]
    seeds = cfg_all["seeds"][:cfg["depth_seeds"]]
    val = {0: depth_zero_validation(cfg_all, bundle, seeds)}        # depth 0 is the GAT without message passing
    for hops in cfg["depths"]:
        by_seed = run_han(cfg_all, bundle, device, hops, "none", seeds, hp)
        val[hops] = [by_seed[seed] for seed in seeds]
    choice = depth_choice(val)
    path = han_file(cfg_all, "selection.json")
    previous = read_json(path) if path.exists() else {}
    if previous and previous["depth"] != choice["depth"]:
        raise SystemExit(f"la profondeur retenue changerait de {previous['depth']} à {choice['depth']} : à examiner avant de continuer")
    write_json_atomic(path, {"seeds": seeds, **choice, "depth_zero_model": model_name(0),
                             "retained_model": model_name(choice["depth"], "none", FAMILY)})
    logger.info("profondeur retenue sur la validation : %d (%s)", choice["depth"],
                ", ".join(f"{d} : {m:.4f}" for d, m in choice["val_mean"].items()))


def run_complete(cfg_all: dict) -> None:
    """Complete the retained depth to every seed of the configuration."""
    bundle, device = setup(cfg_all, "Complément des graines du HAN")
    selection = read_json(han_file(cfg_all, "selection.json"))
    hp = read_json(han_file(cfg_all, "search.json"))["best_params"]
    run_han(cfg_all, bundle, device, selection["depth"], "none", cfg_all["seeds"], hp)


def run_pp(cfg_all: dict) -> None:
    """The same HAN on the citation relations only, at the retained depth, on the depth seeds."""
    cfg = cfg_all[FAMILY]
    bundle, device = setup(cfg_all, "HAN sans les méta-chemins de métadonnées")
    selection_path = han_file(cfg_all, "selection.json")
    selection = read_json(selection_path)
    hp = read_json(han_file(cfg_all, "search.json"))["best_params"]
    seeds = cfg_all["seeds"][:cfg["depth_seeds"]]
    by_seed = run_han(cfg_all, bundle, device, selection["depth"], "pp", seeds, hp)
    selection["pp"] = {"model": model_name(selection["depth"], "pp", FAMILY), "seeds": seeds,
                       "val": [by_seed[seed] for seed in seeds], "val_mean": float(np.mean([by_seed[seed] for seed in seeds]))}
    write_json_atomic(selection_path, selection)
    logger.info("P-P seul à %d saut(s) : validation %.4f contre %.4f pour le HAN complet", selection["depth"],
                selection["pp"]["val_mean"], selection["val_mean"][str(selection["depth"])])


# ====================================================================== diagnostics (phase 8b)
def empty_relations(store: dict, splits: tuple[str, ...] = ("train", "val")) -> dict[str, Any]:
    """For the two ends of the main-set edges of each split, in the view of that split: how often a citation
    relation brings no message at all (no visible reference, no visible citing paper). Structure only, no label."""
    n, out = store["num_nodes"]["paper"], {}
    for split in splits:
        src, dst = visible_edges(store, "cites", split)
        references, citers = torch.bincount(src, minlength=n), torch.bincount(dst, minlength=n)
        edges = supervised_edges(store, split)
        citing, cited = edges["index"][:, edges["in_main_set"]]
        share = lambda count, nodes, value=0: float((count[nodes] == value).float().mean())
        out[split] = {"edges": int(edges["in_main_set"].sum()), "self_citations_in_view": int((src == dst).sum()),
                      "citing_without_citer": share(citers, citing), "citing_without_reference": share(references, citing),
                      "citing_with_one_citer": share(citers, citing, 1),
                      "cited_without_reference": share(references, cited), "cited_without_citer": share(citers, cited),
                      "median_references_of_citing": float(references[citing].float().median()),
                      "median_citers_of_cited": float(citers[cited].float().median())}
    return out


def gap_threshold(val_base: float, val_target: float, share: float) -> float:
    """Validation value a variant must reach to close ``share`` of the gap between ``val_base`` and ``val_target``."""
    return val_base + share * (val_target - val_base)


def second_test_needed(reached: dict[str, bool]) -> bool:
    """The second architecture test runs only when none of the first variants reached the threshold."""
    return not any(reached.values())


def beats_tolerance(candidate: list[float], base: list[float]) -> dict[str, Any]:
    """Whether a variant exceeds its base on validation by more than the tolerance between seeds (the larger of the
    two standard deviations between seeds)."""
    difference, tolerance = float(np.mean(candidate) - np.mean(base)), float(max(np.std(candidate), np.std(base)))
    return {"difference": difference, "tolerance": tolerance, "go_deeper": bool(difference > tolerance)}


def diagnostics_path(cfg_all: dict) -> Any:
    return han_file(cfg_all, "diagnostics.json")


def read_diagnostics(cfg_all: dict) -> dict:
    path = diagnostics_path(cfg_all)
    return read_json(path) if path.exists() else {}


def record(cfg_all: dict, key: str, value: dict) -> None:
    """Add or replace one entry of ``han/diagnostics.json``."""
    write_json_atomic(diagnostics_path(cfg_all), {**read_diagnostics(cfg_all), key: value})


def diagnostic_context(cfg_all: dict) -> tuple[dict, list[int], int]:
    """(hyper-parameters of the HAN, seeds, depth of the citation-only HAN) of the diagnostics."""
    selection = read_json(han_file(cfg_all, "selection.json"))
    hp = read_json(han_file(cfg_all, "search.json"))["best_params"]
    return hp, cfg_all["seeds"][:cfg_all[FAMILY]["depth_seeds"]], selection["depth"]


def run_diag_stats(cfg_all: dict) -> None:
    store = load_store(ROOT / cfg_all["graph"]["out_dir"])
    stats = empty_relations(store)
    record(cfg_all, "empty_relations", stats)
    for split, values in stats.items():
        logger.info("%s : %.1f %% des citants sans citant visible, %.1f %% des cités sans référence visible", split,
                    100 * values["citing_without_citer"], 100 * values["cited_without_reference"])


def run_diag_zero(cfg_all: dict) -> None:
    """Depth 0 with the hyper-parameters of the HAN: the base of what the graph brings to the HAN."""
    bundle, device = setup(cfg_all, "HAN à la profondeur 0")
    hp, seeds, _ = diagnostic_context(cfg_all)
    start = time.time()
    by_seed = run_han(cfg_all, bundle, device, 0, "none", seeds, hp)
    record(cfg_all, "depth_zero", {"model": model_name(0, "none", FAMILY), "seeds": seeds, "val": [by_seed[s] for s in seeds],
                                   "val_gat_0": depth_zero_validation(cfg_all, bundle, seeds), "step_seconds": round(time.time() - start, 1)})


def run_gap_variant(cfg_all: dict, key: str, extra: str, purpose: str, gat_hp: bool = False) -> None:
    """Train one variant of the citation-only HAN at its depth and tell whether it closes the configured share of the
    validation gap between the citation-only HAN and the GAT of the same depth."""
    bundle, device = setup(cfg_all, purpose)
    hp, seeds, depth = diagnostic_context(cfg_all)
    if gat_hp:
        hp = read_json(family_file(cfg_all, "gat", "search.json"))["best_params"]
    base, target = model_name(depth, "pp", FAMILY), model_name(depth)
    val_base, val_target = saved_validation(cfg_all, bundle, base, seeds), saved_validation(cfg_all, bundle, target, seeds)
    share = cfg_all[FAMILY]["diagnostics"]["gap_share"]
    threshold = gap_threshold(float(np.mean(val_base)), float(np.mean(val_target)), share)
    start = time.time()
    by_seed = run_han(cfg_all, bundle, device, depth, extra, seeds, hp, hp_from="gat_search" if gat_hp else None)
    val = [by_seed[s] for s in seeds]
    record(cfg_all, key, {"model": model_name(depth, extra, FAMILY), "seeds": seeds, "hyperparameters": hp, "val": val,
                          "val_mean": float(np.mean(val)), "base": base, "val_base_mean": float(np.mean(val_base)),
                          "target": target, "val_target_mean": float(np.mean(val_target)), "gap_share": share,
                          "threshold": threshold, "reached": bool(np.mean(val) >= threshold),
                          "share_closed": float((np.mean(val) - np.mean(val_base)) / (np.mean(val_target) - np.mean(val_base))),
                          "step_seconds": round(time.time() - start, 1)})
    logger.info("%s : validation %.4f, seuil %.4f (%s contre %s) : %s", model_name(depth, extra, FAMILY), np.mean(val), threshold,
                base, target, "atteint" if np.mean(val) >= threshold else "non atteint")


def run_diag_loops(cfg_all: dict) -> None:
    run_gap_variant(cfg_all, "loops", "pp_loops", "HAN « P-P seul » avec auto-boucles")


def run_diag_hp(cfg_all: dict) -> None:
    run_gap_variant(cfg_all, "gat_hp", "pp_gathp", "HAN « P-P seul » avec les hyperparamètres du GAT", gat_hp=True)


def run_diag_second(cfg_all: dict) -> None:
    """One softmax over both directions, only when neither the self-loops nor the hyper-parameters of the GAT reach
    the threshold; nothing else is tried afterwards."""
    done = read_diagnostics(cfg_all)
    missing = [key for key in ("loops", "gat_hp") if key not in done]
    if missing:
        raise SystemExit(f"étapes à lancer d'abord : {missing}")
    reached = {key: done[key]["reached"] for key in ("loops", "gat_hp")}
    if not second_test_needed(reached):
        record(cfg_all, "second", {"run": False, "reached_before": reached})
        logger.info("second test non lancé : le seuil est atteint (%s)", reached)
        return
    run_gap_variant(cfg_all, "second", "pp_joint", "HAN « P-P seul » avec un softmax commun aux deux sens")
    record(cfg_all, "second", {**read_diagnostics(cfg_all)["second"], "run": True, "reached_before": reached})


def run_diag_nearest_build(cfg_all: dict) -> None:
    """Metapath files where the neighbours of the configured metapaths are the nearest by embedding similarity."""
    cfg = cfg_all[FAMILY]["diagnostics"]["nearest"]
    bundle, _ = setup(cfg_all, "Voisins les plus proches par méta-chemin")
    directory, start = ROOT / cfg_all["graph"]["out_dir"], time.time()
    random = {view: load_metapaths(directory, view) for view in LEVELS}
    paths, summary = build_nearest_metapaths(bundle.store, random, bundle.x, cfg_all["graph"]["metapath_cap"],
                                             cfg["metapaths"], cfg["block_cells"])
    for view, by_name in paths.items():
        torch.save(by_name, metapaths_file(directory, view, "nearest"))
    record(cfg_all, "nearest_metapaths", {"metapaths": cfg["metapaths"], "cap": cfg_all["graph"]["metapath_cap"],
                                          "views": summary, "step_seconds": round(time.time() - start, 1)})


def run_diag_nearest(cfg_all: dict) -> None:
    """At the first depth: the citation-only HAN and the full HAN on the nearest-neighbour metapaths; the latter goes
    to the retained depth only when it exceeds the full HAN on validation by more than the tolerance between seeds."""
    cfg = cfg_all[FAMILY]["diagnostics"]["nearest"]
    bundle, device = setup(cfg_all, "HAN sur les voisins les plus proches")
    hp, seeds, depth = diagnostic_context(cfg_all)
    hops, start = cfg["first_hops"], time.time()
    pp = run_han(cfg_all, bundle, device, hops, "pp", seeds, hp)
    nearest = run_han(cfg_all, bundle, device, hops, "nearest", seeds, hp)
    base = saved_validation(cfg_all, bundle, model_name(hops, "none", FAMILY), seeds)
    decision = beats_tolerance([nearest[s] for s in seeds], base)
    entry = {"hops": hops, "seeds": seeds, "val": {model_name(hops, "none", FAMILY): base,
                                                    model_name(hops, "pp", FAMILY): [pp[s] for s in seeds],
                                                    model_name(hops, "nearest", FAMILY): [nearest[s] for s in seeds]},
             **decision, "deeper_hops": depth}
    record(cfg_all, "nearest", {**entry, "step_seconds": round(time.time() - start, 1)})
    logger.info("voisins proches à %d saut(s) : écart de validation %+.4f, tolérance %.4f : %s", hops, decision["difference"],
                decision["tolerance"], "profondeur suivante lancée" if decision["go_deeper"] else "arrêt")
    if decision["go_deeper"]:
        deeper = run_han(cfg_all, bundle, device, depth, "nearest", seeds, hp)
        entry["val"][model_name(depth, "nearest", FAMILY)] = [deeper[s] for s in seeds]
        record(cfg_all, "nearest", {**entry, "step_seconds": round(time.time() - start, 1)})


# ====================================================================== reference HAN (phase 9)
def reference_path(cfg_all: dict) -> Any:
    return han_file(cfg_all, "reference.json")


def reference_choice(candidate: list[float], base: list[float]) -> dict[str, Any]:
    """Whether the full HAN with self-loops replaces the retained HAN: it must exceed it on validation by more than
    the tolerance between seeds (the larger of the two standard deviations)."""
    decision = beats_tolerance(candidate, base)
    return {"difference": decision["difference"], "tolerance": decision["tolerance"], "adopted": decision["go_deeper"]}


def run_loops(cfg_all: dict) -> None:
    """The full HAN with a self-loop in every relation, at the retained depth, on the depth seeds. When it exceeds
    the retained HAN on validation by more than the tolerance between seeds, it becomes the reference HAN and is
    completed to every seed; otherwise the retained HAN stays. The decision goes to ``han/reference.json``."""
    bundle, device = setup(cfg_all, "HAN complet avec auto-boucles")
    hp, seeds, depth = diagnostic_context(cfg_all)
    base, candidate = model_name(depth, "none", FAMILY), model_name(depth, "loops", FAMILY)
    start = time.time()
    by_seed = run_han(cfg_all, bundle, device, depth, "loops", seeds, hp)
    val, val_base = [by_seed[seed] for seed in seeds], saved_validation(cfg_all, bundle, base, seeds)
    choice = reference_choice(val, val_base)
    path = reference_path(cfg_all)
    if path.exists() and read_json(path)["self_loops"] != choice["adopted"]:
        raise SystemExit("la décision sur les auto-boucles changerait : à examiner avant de continuer")
    entry = {"reference_model": candidate if choice["adopted"] else base, "self_loops": choice["adopted"],
             "candidate": candidate, "base": base, "depth": depth, "seeds": seeds, "val": {candidate: val, base: val_base},
             "val_mean": {candidate: float(np.mean(val)), base: float(np.mean(val_base))}, **choice,
             "rule": "validation: candidate - base > max(std between seeds)"}
    write_json_atomic(path, {**entry, "step_seconds": round(time.time() - start, 1)})
    logger.info("%s : validation %.4f contre %.4f pour %s, écart %+.4f, tolérance %.4f : %s", candidate, np.mean(val),
                np.mean(val_base), base, choice["difference"], choice["tolerance"],
                "devient le HAN de référence" if choice["adopted"] else f"{base} reste le HAN de référence")
    if choice["adopted"]:
        run_han(cfg_all, bundle, device, depth, "loops", cfg_all["seeds"], hp)
        write_json_atomic(path, {**entry, "completed_seeds": cfg_all["seeds"], "step_seconds": round(time.time() - start, 1)})


# ====================================================================== best HAN (closure of phase 9)
def best_entry(best: str, standard: str, val_best: dict[int, float], val_standard: dict[int, float],
               decision_seeds: list[int], seeds: list[int]) -> dict[str, Any]:
    """What the validation says of the best HAN, chosen by the user, against the standard HAN with five relations:
    on the seeds the decision was taken on, and on every seed once the model is completed."""
    def compared(some: list[int]) -> dict[str, Any]:
        mine, other = [val_best[seed] for seed in some], [val_standard[seed] for seed in some]
        decision = beats_tolerance(mine, other)
        return {"seeds": list(some), "val": {best: mine, standard: other},
                "val_mean": {best: float(np.mean(mine)), standard: float(np.mean(other))},
                "difference": decision["difference"], "tolerance": decision["tolerance"],
                "beyond_tolerance": decision["go_deeper"]}

    return {"best_model": best, "standard_model": standard, "decided_by": "user", "decision": compared(decision_seeds),
            "every_seed": compared(seeds), "rule": "validation: best - standard > max(std between seeds)"}


def run_best(cfg_all: dict) -> None:
    """Complete the best HAN (``han.best``, a decision of the user) to every seed of the configuration, at the
    retained depth; the seeds already trained are kept. The validation of both models goes to ``han/best.json``."""
    bundle, device = setup(cfg_all, "Complément des graines du meilleur HAN")
    hp, decision_seeds, depth = diagnostic_context(cfg_all)
    extra, seeds = cfg_all[FAMILY]["best"], cfg_all["seeds"]
    best, standard = model_name(depth, extra, FAMILY), model_name(depth, "none", FAMILY)
    by_seed = run_han(cfg_all, bundle, device, depth, extra, seeds, hp)
    val_standard = dict(zip(seeds, saved_validation(cfg_all, bundle, standard, seeds), strict=True))
    entry = best_entry(best, standard, by_seed, val_standard, decision_seeds, seeds)
    write_json_atomic(han_file(cfg_all, "best.json"), {**entry, "depth": depth, "variant": extra})
    for name, part in (("graines de la décision", entry["decision"]), ("toutes les graines", entry["every_seed"])):
        logger.info("%s, %s : validation %.4f contre %.4f pour %s, écart %+.4f, tolérance %.4f (%s)", best, name,
                    part["val_mean"][best], part["val_mean"][standard], standard, part["difference"], part["tolerance"],
                    "au-delà" if part["beyond_tolerance"] else "SOUS LA TOLÉRANCE")


STEPS = {"estimate": run_estimate, "search": run_search, "depths": run_depths, "complete": run_complete, "pp": run_pp,
         "diag-stats": run_diag_stats, "diag-zero": run_diag_zero, "diag-loops": run_diag_loops, "diag-hp": run_diag_hp,
         "diag-second": run_diag_second, "diag-nearest-build": run_diag_nearest_build, "diag-nearest": run_diag_nearest,
         "loops": run_loops, "best": run_best}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=list(STEPS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    STEPS[args.step](load_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
