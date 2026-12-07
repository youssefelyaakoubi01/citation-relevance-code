"""GAT edge classifier on the homogeneous citation graph.

Model: the SPECTER2 embedding of every paper (L2-normalized) is projected to the hidden size; one
``GATConv`` per hop, with the direction of the citation as an edge attribute (``edge_dim=2``) and a
residual connection; the edge classifier reads [h_citing, h_cited, |h_citing - h_cited|,
h_citing * h_cited, the eleven edge features]. With zero hop (``gat_0``) the same code runs without
any message passing: it is the graph-free end of the depth ablation.

Rules of the project applied here:

* message passing on the view of the split (train, val, test); the two ends of an edge to classify
  keep all their outgoing references, incoming citations are sampled (``graph.loaders``);
* supervision on the train edges of the main set, early stopping on the main metric of the
  validation edges of the main set, and a score for **every** edge of val and test, saved in the
  common format;
* a search never loads the test split (``GraphData(..., eval_splits=("val",))``).

Variants of the mini-batches (``extra``): ``references`` adds the citations of the view between the
references of a same citing article of the batch; ``induced`` keeps every citation of the view
between the sampled nodes.

Attention: for every test edge, the weight that the citing article gives to this reference (message
cited -> citing) in the last layer, averaged over the heads, and its share among the references of
the article. The citing article sees all its references, so this weight exists for every edge.

``conv="gatv2"`` swaps ``GATConv`` for ``GATv2Conv`` (same configuration, same classifier): the attention of
the original GAT is static (Brody et al., 2022), the ranking of the neighbours does not depend on the
node that looks at them; GATv2 lifts that limit. The attention is recorded for the validation edges
too, so that a decision about it never reads the test split.

Controls of phase 11 (``CONTROLS``, decided after the cold review of the article and after the test split had been
read; nothing is selected from them and ``selection.json`` is never written): the retained model with a classifier
that does not read the five counts computed on the citation graph (``nocounts``), or that reads the representation
of the cited paper alone (``cited``) or of the citing article alone (``citing``), without any edge feature.
``cited_noedge`` also removes, in every mini-batch, the two messages between the ends of each edge to classify, so
that the cited paper does not receive its citing article as a neighbour. ``cited_nociting`` (control 5) removes the
citing article from the whole computation graph of the cited paper: one sampled subgraph per edge to classify, seeded
from the cited paper alone, from which every message entering or leaving the citing article is dropped; a mini-batch
may then be cut into sub-batches whose gradients are accumulated into one optimizer step. The controls record no
attention.

Steps: ``estimate`` (time of one epoch of the search, before launching it), ``search``, ``depths``,
``complete``, ``variant``, ``gatv2`` (one hop, and the decision to go deeper), ``gatv2-deep``; ``control``,
``control-reach`` and ``control-trial`` for the controls; ``control-architecture`` for control 6 (the network with
zero hops without the structure counts, and the network with zero hops completed to the same seeds).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch_geometric.nn import GATConv, GATv2Conv

from citation_relevance.data.extract import write_json_atomic
from citation_relevance.eval.metrics import CATEGORY_KEYS, EvalSet, main_metric, roc_auc
from citation_relevance.eval.scores import load_scores
from citation_relevance.features.edge_features import FEATURES_11, METADATA, TEXT
from citation_relevance.graph.build import (
    CITES,
    load_metapaths,
    load_store,
    paper_features,
    paper_graph,
    supervised_edges,
    to_directed_homogeneous,
)
from citation_relevance.graph.loaders import ViewCitations, add_citations, link_loader, node_loader, restrict
from citation_relevance.models.common import ModelData, load_model_data, save_model_scores
from citation_relevance.utils.config import ROOT, load_config
from citation_relevance.utils.device import prepare_gpu
from citation_relevance.utils.seed import set_seed

logger = logging.getLogger("gat")

EXTRAS = ("none", "references", "induced")
SUFFIX = {"none": "", "references": "_references", "induced": "_induced", "pp": "_pp",
          # diagnostics of the HAN (phase 8b), see ``models.han``
          "pp_loops": "_pp_loops", "pp_gathp": "_pp_gathp", "pp_joint": "_pp_joint", "nearest": "_nearest",
          # phase 9: the full HAN with self-loops; the configurations retained by the genetic algorithm and by the
          # random search (``ga.search``)
          "loops": "_loops", "ga": "_ga", "rs": "_rs",
          # phase 11: controls of the retained GAT (``CONTROLS``)
          "nocounts": "_nocounts", "cited": "_cited", "citing": "_citing", "cited_noedge": "_cited_noedge",
          "cited_nociting": "_cited_nociting"}
CONVS = {"gat": GATConv, "gatv2": GATv2Conv}
ATTENTION = ("weight", "share", "n_references")


@dataclass(frozen=True)
class Control:
    """A control of phase 11: what the edge classifier reads, and which messages a mini-batch keeps."""

    features: tuple[str, ...] | None = None     # edge features given to the classifier (None: all of them)
    readout: str = "pair"                       # "pair"; "cited" or "citing": that representation alone, no edge feature
    drop_edge: bool = False                     # remove the two messages between the ends of each edge to classify
    drop_citing: bool = False                   # one subgraph per edge, seeded from the cited paper, the citing one removed


CONTROLS: dict[str, Control] = {
    "nocounts": Control(features=(*TEXT, *METADATA)),          # without the five counts computed on the citation graph
    "cited": Control(readout="cited"),
    "citing": Control(readout="citing"),
    "cited_noedge": Control(readout="cited", drop_edge=True),
    "cited_nociting": Control(readout="cited", drop_citing=True),
}


@dataclass
class Architecture:
    """What the shared training loop needs from a kind of model (``conv``): how to build it, how to make its
    mini-batches, and which family it belongs to (configuration section and folder of its files)."""

    family: str
    build: Callable[..., torch.nn.Module]        # (in_dim, n_features, hops, hp, extra) -> model
    batches: Callable[..., tuple[Any, int]]      # (bundle, split, edges, hops, shuffle, seed, batch_size, extra)


ARCHITECTURES: dict[str, Architecture] = {}     # filled below for the GAT, and by ``models.han`` for the HAN


def model_name(hops: int, extra: str = "none", conv: str = "gat") -> str:
    return f"{conv}_{hops}{SUFFIX[extra]}"


# ====================================================================== mini-batches
@dataclass
class Batch:
    """A mini-batch as a homogeneous graph: the first ``n_forward`` edges go citing -> cited, the others
    cited -> citing (a paper receives messages from its references)."""

    n_id: torch.Tensor          # paper number of every node
    edge_index: torch.Tensor    # (2, e) local message edges
    edge_attr: torch.Tensor     # (e, 2) direction of the citation
    index: torch.Tensor         # (2, b) local ends of the edges to classify: citing, cited
    attr: torch.Tensor          # (b, 11) edge features
    target: torch.Tensor        # (b,) 1 for an irrelevant reference
    position: torch.Tensor      # (b,) position of each edge in the supervised edges given to the provider
    n_forward: int
    # a mini-batch cut into sub-batches (``cited_batches``): the gradients of the sub-batches of a group are accumulated,
    # each loss weighted by its share of the edges of the group, and the optimizer steps once, after the last one
    first: bool = True
    last: bool = True
    weight: float = 1.0

    def to(self, device: torch.device) -> Batch:
        moved = {name: getattr(self, name).to(device) for name in ("n_id", "edge_index", "edge_attr", "index", "attr",
                                                                    "target", "position")}
        return Batch(**moved, n_forward=self.n_forward, first=self.first, last=self.last, weight=self.weight)

    @property
    def n_messages(self) -> int:
        return int(self.edge_index.shape[1])


Provider = Callable[[], Iterator[Batch]]


def direct_messages(batch: Batch) -> torch.Tensor:
    """Mask of the message edges that link the two ends of an edge to classify: citing -> cited among the forward
    edges, cited -> citing among the others."""
    n = len(batch.n_id)
    keys = batch.edge_index[0] * n + batch.edge_index[1]
    forward = torch.arange(len(keys), device=keys.device) < batch.n_forward
    return torch.where(forward, torch.isin(keys, batch.index[0] * n + batch.index[1]),
                       torch.isin(keys, batch.index[1] * n + batch.index[0]))


def without_direct_messages(batch: Batch) -> Batch:
    """The same mini-batch without the two messages between the ends of each edge to classify (``cited_noedge``)."""
    keep = ~direct_messages(batch)
    return Batch(n_id=batch.n_id, edge_index=batch.edge_index[:, keep], edge_attr=batch.edge_attr[keep], index=batch.index,
                 attr=batch.attr, target=batch.target, position=batch.position, n_forward=int(keep[:batch.n_forward].sum()))


def citing_reaches_cited(batch: Batch) -> torch.Tensor:
    """For every edge to classify: is the message citing -> cited in the mini-batch, that is, does the cited paper
    have its citing article among the neighbours it listens to?"""
    n = len(batch.n_id)
    forward = batch.edge_index[:, :batch.n_forward]
    return torch.isin(batch.index[0] * n + batch.index[1], forward[0] * n + forward[1])


def graph_batches(graph: Any, supervised: dict[str, torch.Tensor], loader_cfg: dict, hops: int, shuffle: bool, seed: int,
                  batch_size: int, extra: str = "none", citations: ViewCitations | None = None) -> tuple[Provider, int]:
    """Mini-batches with neighbor sampling over ``supervised``; returns the provider and its number of batches."""
    loader = link_loader(graph, supervised, loader_cfg, shuffle=shuffle, seed=seed, batch_size=batch_size, hops=hops)
    drop_edge = extra in CONTROLS and CONTROLS[extra].drop_edge

    def iterate() -> Iterator[Batch]:
        for batch in loader:
            store = batch[CITES]
            n_id = batch["paper"].n_id
            if extra == "references":      # citations between the references of a same citing article of the batch
                add_citations(batch, citations.between_references(n_id[store.edge_label_index[0]].numpy()))
            elif extra == "induced":       # every citation of the view between the sampled nodes
                add_citations(batch, citations.among(n_id.numpy()), replace=True)
            data = to_directed_homogeneous(batch)
            out = Batch(n_id=n_id, edge_index=data.edge_index, edge_attr=data.edge_attr, index=store.edge_label_index,
                        attr=supervised["attr"][store.input_id], target=1 - store.edge_label, position=store.input_id,
                        n_forward=int(store.edge_index.shape[1]))
            yield without_direct_messages(out) if drop_edge else out

    return iterate, len(loader)


def without_citing(batch: Any, supervised: dict[str, torch.Tensor]) -> tuple[Batch, torch.Tensor]:
    """A mini-batch of ``node_loader`` seeded from the cited papers of some supervised edges, as a ``Batch`` where, in
    the subgraph of each edge, **every message that enters or leaves its citing article is removed**: the citing
    article cannot reach the cited paper at any hop. Also returns, per edge, whether the citing article had been
    sampled in that subgraph. The removal comes after the sampling: a place among the sampled neighbours that the
    citing article took is not drawn again. Both ends of ``index`` are the cited paper: only its representation is
    read (``readout="cited"``)."""
    papers = batch["paper"]
    position = papers.input_id
    n_seeds = len(position)
    seeds = torch.arange(n_seeds)
    if not torch.equal(papers.n_id[:n_seeds], supervised["index"][1][position]) or not torch.equal(papers.batch[:n_seeds], seeds):
        raise ValueError("les graines du mini-lot ne sont pas les travaux cités des arêtes à classer")
    removed = papers.n_id == supervised["index"][0][position][papers.batch]       # the citing article, in its own subgraph
    data = to_directed_homogeneous(batch)
    keep = ~(removed[data.edge_index[0]] | removed[data.edge_index[1]])
    n_forward = int(batch[CITES].edge_index.shape[1])
    present = torch.zeros(n_seeds, dtype=torch.bool)
    present[papers.batch[removed]] = True
    out = Batch(n_id=papers.n_id, edge_index=data.edge_index[:, keep], edge_attr=data.edge_attr[keep],
                index=torch.stack([seeds, seeds]), attr=supervised["attr"][position], target=1 - supervised["label"][position],
                position=position, n_forward=int(keep[:n_forward].sum()))
    return out, present


def cited_batches(graph: Any, supervised: dict[str, torch.Tensor], loader_cfg: dict, hops: int, shuffle: bool, seed: int,
                  batch_size: int) -> tuple[Provider, int]:
    """Mini-batches of control 5 (``without_citing``). The subgraphs of a mini-batch share no node, so it is larger
    than a mini-batch of the retained model: ``disjoint_split`` cuts it into that many sub-batches, marked so that
    the training accumulates their gradients into the step of the whole mini-batch (same step, less memory). Returns
    the provider and its number of whole mini-batches."""
    split = int(loader_cfg.get("disjoint_split", 1))
    if batch_size % split:
        raise ValueError(f"un lot de {batch_size} arêtes ne se coupe pas en {split} sous-lots égaux")
    n = len(supervised["label"])
    loader = node_loader(graph, supervised["index"][1], loader_cfg, shuffle=shuffle, seed=seed, batch_size=batch_size // split,
                         hops=hops)

    def iterate() -> Iterator[Batch]:
        for number, batch in enumerate(loader):
            out, _ = without_citing(batch, supervised)
            group = number // split
            out.first, out.last = number % split == 0, (number + 1) % split == 0 or number == len(loader) - 1
            out.weight = len(out.position) / (min(n, (group + 1) * batch_size) - group * batch_size)
            yield out

    return iterate, math.ceil(n / batch_size)


def plain_batches(supervised: dict[str, torch.Tensor], shuffle: bool, seed: int, batch_size: int) -> tuple[Provider, int]:
    """Mini-batches without any graph (zero hop): the two ends of every edge and nothing else."""
    n = len(supervised["label"])
    generator = torch.Generator().manual_seed(seed)

    def iterate() -> Iterator[Batch]:
        order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        for start in range(0, n, batch_size):
            position = order[start:start + batch_size]
            nodes, local = torch.unique(supervised["index"][:, position], return_inverse=True)
            yield Batch(n_id=nodes, edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 2)),
                        index=local, attr=supervised["attr"][position], target=1 - supervised["label"][position],
                        position=position, n_forward=0)

    return iterate, math.ceil(n / batch_size)


# ====================================================================== model
class EdgeGAT(torch.nn.Module):
    def __init__(self, in_dim: int, n_features: int, layers: int, hidden: int, heads: int, dropout: float,
                 classifier_width: int, conv: str = "gat", feature_columns: list[int] | None = None,
                 readout: str = "pair") -> None:
        """``feature_columns`` and ``readout`` are those of a control (``CONTROLS``): the edge features the classifier
        reads (every one when None), and whether it reads the pair or one end alone, then without any edge feature."""
        super().__init__()
        if hidden % heads:
            raise ValueError("la taille cachée doit être un multiple du nombre de têtes")
        if readout not in ("pair", "cited", "citing"):
            raise ValueError(f"lecture inconnue : {readout}")
        self.feature_columns, self.readout = feature_columns, readout
        if feature_columns is not None:
            n_features = len(feature_columns)
        in_classifier = 4 * hidden + n_features if readout == "pair" else hidden
        self.project = torch.nn.Linear(in_dim, hidden)
        # concatenated heads of hidden / heads channels: the size of a message does not depend on the number of heads
        self.convs = torch.nn.ModuleList(CONVS[conv](hidden, hidden // heads, heads=heads, edge_dim=2) for _ in range(layers))
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Sequential(torch.nn.Linear(in_classifier, classifier_width), torch.nn.ReLU(),
                                              torch.nn.Dropout(dropout), torch.nn.Linear(classifier_width, 1))

    def encode(self, x: torch.Tensor, batch: Batch, attention: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Representation of every node of the batch; with ``attention``, the weights of the last layer (one per
        message edge, averaged over the heads)."""
        h = self.dropout(torch.relu(self.project(x[batch.n_id])))
        alpha = None
        for i, conv in enumerate(self.convs):
            if attention and i == len(self.convs) - 1:
                out, (edges, weights) = conv(h, batch.edge_index, batch.edge_attr, return_attention_weights=True)
                n_edges = batch.edge_index.shape[1]                # self loops are appended after the given edges
                assert torch.equal(edges[:, :n_edges], batch.edge_index), "attention weights are not aligned with the edges"
                alpha = weights[:n_edges].mean(dim=1)
            else:
                out = conv(h, batch.edge_index, batch.edge_attr)
            h = h + self.dropout(torch.nn.functional.elu(out))     # residual: the signal of the pair itself is kept
        return h, alpha

    def forward(self, x: torch.Tensor, batch: Batch, attention: bool = False,
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Logit of every edge to classify; with ``attention`` (and at least one layer), what ``reference_attention``
        gives for these edges."""
        h, alpha = self.encode(x, batch, attention)
        citing, cited = h[batch.index[0]], h[batch.index[1]]
        if self.readout == "pair":
            attr = batch.attr if self.feature_columns is None else batch.attr[:, self.feature_columns]
            pair = torch.cat([citing, cited, (citing - cited).abs(), citing * cited, attr], dim=1)
        else:                                                   # a control: one end of the edge, no edge feature
            pair = cited if self.readout == "cited" else citing
        return self.classifier(pair).squeeze(1), (reference_attention(batch, alpha) if alpha is not None else None)


def edge_attention(src: torch.Tensor, dst: torch.Tensor, weights: torch.Tensor, index: torch.Tensor,
                   n: int) -> dict[str, torch.Tensor]:
    """For every edge to classify (citing a, cited c) among the messages ``src -> dst`` that go from a reference to
    the article citing it: the attention a gives to the message c -> a, its share among the messages a receives from
    its references, and the number of those references."""
    keys, query = dst * n + src, index[0] * n + index[1]
    order = torch.argsort(keys)
    found = torch.searchsorted(keys[order], query).clamp(max=max(len(keys) - 1, 0))
    if len(keys) == 0 or not torch.equal(keys[order][found], query):
        raise ValueError("une arête à classer n'a pas son message cité -> citant dans le mini-lot")
    weight = weights[order][found]
    total = torch.zeros(n, device=weights.device).scatter_add(0, dst, weights)
    count = torch.zeros(n, device=weights.device).scatter_add(0, dst, torch.ones_like(weights))
    return {"weight": weight, "share": weight / total[index[0]], "n_references": count[index[0]]}


def reference_attention(batch: Batch, alpha: torch.Tensor) -> dict[str, torch.Tensor]:
    """``edge_attention`` on a homogeneous mini-batch: its messages cited -> citing come after the ``n_forward`` first."""
    src, dst = batch.edge_index[:, batch.n_forward:]
    return edge_attention(src, dst, alpha[batch.n_forward:], batch.index, len(batch.n_id))


# ====================================================================== data of a run
class GraphData:
    """What a run needs: node features on the device, graphs of the views, supervised edges, model data.

    Only the splits of ``eval_splits`` (and train) can be reached: a search built with ``("val",)`` cannot load
    the test view or its edges.
    """

    def __init__(self, cfg_all: dict, device: torch.device, eval_splits: tuple[str, ...] = ("val", "test")) -> None:
        directory = ROOT / cfg_all["graph"]["out_dir"]
        self.loader_cfg = cfg_all["graph"]["loader"]
        self.store = load_store(directory)
        self.data: ModelData = load_model_data(cfg_all, eval_splits)
        self.eval_splits = eval_splits
        x = paper_features(ROOT / cfg_all["features"]["embeddings_dir"], self.store, directory)
        self.x = torch.nn.functional.normalize(x.to(device), dim=1)
        self.directory: Path | None = directory
        self._graphs: dict[str, Any] = {}
        self._citations: dict[str, ViewCitations] = {}
        self._supervised: dict[str, dict] = {}
        self._metapaths: dict[str, dict] = {}
        self._nearest: dict[str, dict] = {}
        self.cache: dict[Any, Any] = {}              # what an architecture builds once per view

    @classmethod
    def from_parts(cls, store: dict, data: ModelData, x: torch.Tensor, loader_cfg: dict,
                   eval_splits: tuple[str, ...], metapaths: dict[str, dict] | None = None) -> GraphData:
        """For tests: the same object from parts already in memory."""
        self = cls.__new__(cls)
        self.loader_cfg, self.store, self.data, self.eval_splits = loader_cfg, store, data, eval_splits
        self.x = torch.nn.functional.normalize(x, dim=1)
        self.directory = None
        self._graphs, self._citations, self._supervised, self.cache = {}, {}, {}, {}
        self._metapaths = dict(metapaths or {})
        self._nearest = {}
        return self

    def metapaths(self, view: str, kind: str = "random") -> dict[str, torch.Tensor]:
        """Capped metapath neighbours (P-A-P, P-S-P, P-T-P) visible at a view. ``kind="nearest"``: the files of
        phase 8b, where the neighbours of some metapaths are the nearest by embedding instead of a random draw."""
        self._check(view)
        kept = self._nearest if kind == "nearest" else self._metapaths
        if view not in kept:
            kept[view] = load_metapaths(self.directory, view, kind)
        return kept[view]

    def _check(self, split: str) -> None:
        if split != "train" and split not in self.eval_splits:
            raise RuntimeError(f"le split {split} n'est pas chargé dans cette exécution")

    def graph(self, view: str) -> Any:
        self._check(view)
        if view not in self._graphs:
            self._graphs[view] = paper_graph(self.store, view)        # no features inside: they stay on the device
        return self._graphs[view]

    def citations(self, view: str) -> ViewCitations:
        self._check(view)
        if view not in self._citations:
            self._citations[view] = ViewCitations(self.store, view)
        return self._citations[view]

    def supervised(self, split: str) -> dict[str, torch.Tensor]:
        self._check(split)
        if split not in self._supervised:
            edges = supervised_edges(self.store, split)
            assert np.array_equal(edges["rows"].numpy(), self.data.rows[split]), "the graph store and the model data differ"
            self._supervised[split] = edges
        return self._supervised[split]

    def provider(self, split: str, edges: dict[str, torch.Tensor], hops: int, shuffle: bool, seed: int, batch_size: int,
                 extra: str = "none", conv: str = "gat") -> tuple[Provider, int]:
        self._check(split)
        if hops == 0:
            return plain_batches(edges, shuffle, seed, batch_size)
        return ARCHITECTURES[conv].batches(self, split, edges, hops, shuffle, seed, batch_size, extra)


def gat_batches(bundle: GraphData, split: str, edges: dict[str, torch.Tensor], hops: int, shuffle: bool, seed: int,
                batch_size: int, extra: str) -> tuple[Provider, int]:
    if extra in CONTROLS and CONTROLS[extra].drop_citing:
        return cited_batches(bundle.graph(split), edges, bundle.loader_cfg, hops, shuffle, seed, batch_size)
    citations = bundle.citations(split) if extra in ("references", "induced") else None
    return graph_batches(bundle.graph(split), edges, bundle.loader_cfg, hops, shuffle, seed, batch_size, extra, citations)


def build_gat(in_dim: int, n_features: int, hops: int, hp: dict, extra: str = "none", conv: str = "gat") -> EdgeGAT:
    """The GAT of a variant: the same model for the variants of the mini-batches, a control for those of ``CONTROLS``."""
    control = CONTROLS.get(extra, Control())
    columns = None
    if control.features is not None:
        if n_features != len(FEATURES_11):
            raise ValueError(f"{n_features} caractéristiques d'arête au lieu de {len(FEATURES_11)} : colonnes inconnues")
        columns = [FEATURES_11.index(name) for name in control.features]
    return EdgeGAT(in_dim, n_features, hops, hp["hidden"], hp["heads"], hp["dropout"], hp["classifier_width"], conv,
                   columns, control.readout)


for _conv in CONVS:
    ARCHITECTURES[_conv] = Architecture(
        family="gat", batches=gat_batches,
        build=lambda in_dim, n_features, hops, hp, extra="none", _conv=_conv: build_gat(in_dim, n_features, hops, hp,
                                                                                        extra, _conv))


# ====================================================================== training
@torch.no_grad()
def predict(model: torch.nn.Module, x: torch.Tensor, provider: Provider, n: int, device: torch.device,
            attention: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
    """Probability that each edge is an irrelevant reference, in the order of the supervised edges of the provider;
    with ``attention``, what the model records for each of these edges (the attention of the citing article on the
    reference, and whatever else its architecture gives)."""
    model.eval()
    scores = torch.zeros(n, device=device)
    weights: dict[str, torch.Tensor] | None = {} if attention else None
    for batch in provider():
        batch = batch.to(device)
        logits, per_edge = model(x, batch, attention)
        scores[batch.position] = torch.sigmoid(logits)
        if attention:
            for name, values in per_edge.items():
                if name not in weights:
                    weights[name] = torch.zeros(n, device=device)
                weights[name][batch.position] = values.float()
    return scores.cpu().numpy(), ({name: values.cpu().numpy() for name, values in weights.items()} if attention else None)


def accumulate(optimizer: torch.optim.Optimizer, loss: torch.Tensor, batch: Any) -> None:
    """The backward pass of a mini-batch and, after the last sub-batch of its group, the optimizer step. A whole
    mini-batch (every model but control 5, and every mini-batch of another architecture, which carries no mark)
    weighs 1 and steps at once; the mean losses of sub-batches, each weighted by its share of the edges, add up to
    the mean loss of the whole mini-batch: the same step."""
    first, last, weight = getattr(batch, "first", True), getattr(batch, "last", True), getattr(batch, "weight", 1.0)
    if first:
        optimizer.zero_grad()
    (loss if weight == 1.0 else loss * weight).backward()
    if last:
        optimizer.step()


def train(hp: dict, hops: int, seed: int, bundle: GraphData, device: torch.device, max_epochs: int, patience: int,
          batch_size: int, eval_splits: tuple[str, ...] = ("val",), extra: str = "none", train_fraction: float = 1.0,
          on_epoch: Callable[[int, float], None] | None = None, conv: str = "gat",
          ) -> tuple[dict[str, np.ndarray], dict, dict[str, dict] | None]:
    """Train one model. Returns the scores of every edge of ``eval_splits`` from the best epoch, what happened,
    and the attention of the edges of every split of ``eval_splits`` (None when the model has no layer).

    ``train_fraction`` below 1 trains on a fixed part of the train edges of the main set (shortened runs of the
    search); ``on_epoch(epoch, value)`` may raise to stop the run (pruning).
    """
    set_seed(seed)
    data = bundle.data
    fit = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    if train_fraction < 1:
        keep = torch.randperm(len(fit["label"]), generator=torch.Generator().manual_seed(0))[:int(train_fraction * len(fit["label"]))]
        fit = restrict(fit, torch.sort(keep).values)
    val_all = bundle.supervised("val")
    val_main = restrict(val_all, val_all["in_main_set"])
    assert np.array_equal(val_main["rows"].numpy(), data.main_sets["val"].rows)
    model = ARCHITECTURES[conv].build(bundle.x.shape[1], fit["attr"].shape[1], hops, hp, extra).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    train_batches, n_batches = bundle.provider("train", fit, hops, True, seed, batch_size, extra, conv)
    val_batches, _ = bundle.provider("val", val_main, hops, False, seed, batch_size, extra, conv)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_state, best_epoch, history, epoch_seconds, nodes, edges = -1.0, None, 0, [], [], 0, 0
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_start = time.time()
        for batch in train_batches():
            batch = batch.to(device)
            logits, _ = model(bundle.x, batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch.target)
            accumulate(optimizer, loss, batch)
            if epoch == 1:
                nodes, edges = nodes + len(batch.n_id), edges + batch.n_messages
        epoch_seconds.append(time.time() - epoch_start)
        value = main_metric(predict(model, bundle.x, val_batches, len(val_main["label"]), device)[0], data.main_sets["val"])
        history.append(round(value, 5))
        if value > best:
            best, best_epoch, best_state = value, epoch, copy.deepcopy(model.state_dict())
        if on_epoch is not None:
            on_epoch(epoch, value)
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    record = hops > 0 and extra not in CONTROLS                 # a control keeps no attention (its message may be removed)
    scores, attention, logs = {}, ({} if record else None), {}
    for split in eval_splits:                                   # every edge of the split gets a score
        every = bundle.supervised(split)
        batches, _ = bundle.provider(split, every, hops, False, seed, batch_size, extra, conv)
        scores[split], weights = predict(model, bundle.x, batches, len(every["label"]), device, record)
        if record:
            attention[split] = weights
        if hops > 0 and hasattr(model, "pop_log"):              # what the architecture measured over the mini-batches
            logs[split] = model.pop_log()
    info = {"val_main_metric": best, "best_epoch": best_epoch, "epochs_run": len(history), "history": history,
            "seconds": round(time.time() - start, 1), "epoch_seconds": round(float(np.mean(epoch_seconds)), 1),
            "batch_size": batch_size, "batches_per_epoch": n_batches, "train_edges": len(fit["label"]),
            "nodes_per_batch": round(nodes / n_batches), "message_edges_per_batch": round(edges / n_batches),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.type == "cuda" else 0.0}
    if logs:
        info["logs"] = logs
    return scores, info, attention


def train_within_memory(*args: Any, batch_size: int, min_batch_size: int = 256, **kwargs: Any) -> tuple[dict, dict, dict | None]:
    """``train``, with the batch size halved when the GPU memory cap is exceeded (recorded in the run)."""
    tried = []
    while True:
        try:
            scores, info, attention = train(*args, batch_size=batch_size, **kwargs)
            info["batch_sizes_out_of_memory"] = tried
            return scores, info, attention
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            tried.append(batch_size)
            logger.warning("mémoire GPU dépassée avec un lot de %d", batch_size)
            if batch_size // 2 < min_batch_size:
                raise
            batch_size //= 2


# ====================================================================== files
def scores_dir(cfg_all: dict) -> Path:
    return ROOT / cfg_all["evaluation"]["scores_dir"]


def family_file(cfg_all: dict, family: str, name: str) -> Path:
    """A file of a family of models (``gat``, ``han``): search, selection, estimates."""
    path = scores_dir(cfg_all) / family / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def gat_file(cfg_all: dict, name: str) -> Path:
    return family_file(cfg_all, "gat", name)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def attention_file(cfg_all: dict, model: str) -> Path:
    return scores_dir(cfg_all) / "attention" / f"{model}.parquet"


def read_attention(path: Path) -> pd.DataFrame:
    """One row per (edge, seed); files written before the validation attention was recorded only hold the test."""
    frame = pq.read_table(path).to_pandas()
    if "split" not in frame:
        frame["split"] = "test"
    return frame


def save_attention(cfg_all: dict, model: str, attention: dict[int, dict[str, dict[str, np.ndarray]]],
                   rows: dict[str, np.ndarray], keep_existing: bool) -> None:
    """``attention/<model>.parquet``: one row per (edge of val or test, seed)."""
    path = attention_file(cfg_all, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [read_attention(path)] if keep_existing and path.exists() else []
    for seed, by_split in sorted(attention.items()):
        for split, values in by_split.items():
            frames.append(pd.DataFrame({"edge_row": rows[split].astype(np.int32), "split": split, "seed": np.int8(seed),
                                        **{name: column.astype(np.int32 if name == "n_references" else np.float32)
                                           for name, column in values.items()}}))
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(["edge_row", "seed"], keep="last")
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")


def load_attention(path: Path, rows: np.ndarray, split: str) -> dict[int, dict[str, np.ndarray]]:
    """Attention of the edges ``rows`` of a split, per seed, aligned with ``rows``; only the seeds that hold it."""
    frame = read_attention(path)
    out = {}
    for seed, part in frame[frame.split == split].groupby("seed"):
        part = part.set_index("edge_row").reindex(rows)
        if part.weight.isna().any():
            raise ValueError(f"{path.stem}, graine {seed}, {split} : il manque des poids d'attention")
        out[int(seed)] = {name: part[name].to_numpy(dtype=np.float64) for name in part.columns
                          if name not in ("split", "seed")}
    return out


def attention_separation(attention: dict[int, dict[str, np.ndarray]], data: EvalSet, mask: np.ndarray) -> dict[str, Any]:
    """How well the relative attention (share among the references x number of references) separates the irrelevant
    references of ``data`` (edges of a split in its main set, ``mask`` selecting them among the edges of the split).

    Per category: the AUC-ROC of "high attention => irrelevant", averaged over the seeds. ``separation`` is the mean
    over the categories of that AUC in its better direction (0.5: no separation)."""
    per_category = {}
    for c, name in enumerate(CATEGORY_KEYS):
        idx = data.subset(c)
        per_category[name] = float(np.mean([roc_auc(data.y[idx], (values["share"] * values["n_references"])[mask][idx])[0]
                                            for values in attention.values()]))
    return {"auc_roc_high_is_irrelevant": per_category,
            "separation": float(np.mean([max(value, 1 - value) for value in per_category.values()]))}


def run_model(cfg_all: dict, bundle: GraphData, device: torch.device, hops: int, extra: str, seeds: list[int],
              hp: dict, batch_size: int | None = None, conv: str = "gat", hp_from: str | None = None) -> dict[int, float]:
    """Train ``seeds`` of one model, add them to the seeds already saved, save scores and attention.
    Returns the validation main metric of every saved seed (from the saved scores of every val edge).
    ``hp_from`` names where the hyper-parameters come from when it is not the search of the family."""
    family = ARCHITECTURES[conv].family
    cfg, data, name = cfg_all[family], bundle.data, model_name(hops, extra, conv)
    directory = scores_dir(cfg_all)
    scores, runs = {}, {}
    if (directory / f"{name}.parquet").exists():                # seeds already trained are kept
        scores, meta = load_scores(directory, name, data.sets)
        runs = meta.get("runs", {})
        if meta["hyperparameters"] != hp:
            raise SystemExit(f"{name} existe déjà avec d'autres hyperparamètres : le supprimer avant de relancer")
    attention, trained = {}, []
    for seed in seeds:
        if seed in scores:
            logger.info("%s graine %d : déjà entraînée, gardée", name, seed)
            continue
        trained.append(seed)
        scores[seed], info, weights = train_within_memory(
            hp, hops, seed, bundle, device, cfg["max_epochs"], cfg["patience"], batch_size=batch_size or cfg["batch_size"],
            eval_splits=("val", "test"), extra=extra, conv=conv)
        runs[str(seed)] = info
        if weights is not None:
            attention[seed] = weights
        logger.info("%s graine %d : validation %.4f à l'époque %d sur %d, %.0f s (%.0f s par époque), pic %.1f Gio",
                    name, seed, info["val_main_metric"], info["best_epoch"], info["epochs_run"], info["seconds"],
                    info["epoch_seconds"], info["peak_gpu_mib"] / 1024)
    validation = lambda: {seed: data.selection_metric(by_split["val"]) for seed, by_split in sorted(scores.items())}
    if not trained:                                             # nothing new: the saved files stay as they are
        return validation()
    search = read_json(family_file(cfg_all, family, "search.json"))
    searched = (hops, extra, conv) == (cfg["search"]["hops"], "none", family)        # the model the search was run on
    save_model_scores(cfg_all, name, scores, data, {
        "inputs": "graph", "hops": hops, "extra_edges": extra, "conv": conv, "hyperparameters": hp,
        **({"control": asdict(CONTROLS[extra])} if extra in CONTROLS else {}),
        **({"disjoint_split": int(bundle.loader_cfg.get("disjoint_split", 1))}
           if extra in CONTROLS and CONTROLS[extra].drop_citing else {}),
        "hyperparameters_from": hp_from or f"{family}_search",
        "configurations_tried": search["trials_run"] if searched else 0,
        "search_seconds": search["seconds"] if searched else 0.0,
        "runs": runs, "seconds": round(sum(run["seconds"] for run in runs.values()), 1)})
    if attention:
        save_attention(cfg_all, name, attention, data.rows, keep_existing=True)
    return validation()


# ====================================================================== search
def suggest(trial: optuna.Trial, space: dict) -> dict:
    return {"hidden": trial.suggest_categorical("hidden", space["hidden"]),
            "heads": trial.suggest_categorical("heads", space["heads"]),
            "dropout": trial.suggest_categorical("dropout", space["dropout"]),
            "lr": trial.suggest_float("lr", *space["lr"], log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", space["weight_decay"]),
            "classifier_width": trial.suggest_categorical("classifier_width", space["classifier_width"])}


def search(cfg: dict, bundle: GraphData, device: torch.device, seed: int, conv: str = "gat") -> dict:
    """Hyper-parameter search within the announced budget, on the validation split only."""
    assert "test" not in bundle.eval_splits and "test" not in bundle.data.sets, "the search must not see the test split"
    budget = cfg["search"]
    records: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        hp = suggest(trial, budget["space"])
        record: dict[str, Any] = {"params": hp, "state": "complete"}
        records.append(record)

        def on_epoch(epoch: int, value: float) -> None:
            record["history"] = [*record.get("history", []), round(value, 5)]
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        start = time.time()
        try:
            _, info, _ = train(hp, budget["hops"], seed, bundle, device, budget["max_epochs"], budget["patience"],
                               cfg["batch_size"], train_fraction=budget["train_fraction"], on_epoch=on_epoch, conv=conv)
        except optuna.TrialPruned:
            record.update(state="pruned", seconds=round(time.time() - start, 1), val_main_metric=max(record["history"]))
            logger.info("essai %d abandonné après %d époque(s) : %.4f %s", len(records), len(record["history"]),
                        record["val_main_metric"], hp)
            raise
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            record.update(state="out_of_memory", seconds=round(time.time() - start, 1))
            logger.info("essai %d : mémoire GPU dépassée %s", len(records), hp)
            raise optuna.TrialPruned() from None
        record.update({key: info[key] for key in ("val_main_metric", "best_epoch", "epochs_run", "seconds", "epoch_seconds",
                                                   "peak_gpu_mib")})
        logger.info("essai %d : %.4f (%d époques, %.0f s, pic %.1f Gio) %s", len(records), info["val_main_metric"],
                    info["epochs_run"], info["seconds"], info["peak_gpu_mib"] / 1024, hp)
        return info["val_main_metric"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=budget["sampler_seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=budget["pruner_startup_trials"],
                                                                   n_warmup_steps=1))
    start = time.time()
    study.optimize(objective, n_trials=budget["n_trials"], timeout=budget["timeout_seconds"])
    return {"hops": budget["hops"], "best_params": study.best_params, "best_val_main_metric": study.best_value,
            "trials_run": len(records), "trials_budget": budget["n_trials"], "timeout_seconds": budget["timeout_seconds"],
            "train_fraction": budget["train_fraction"], "max_epochs": budget["max_epochs"], "patience": budget["patience"],
            "seconds": round(time.time() - start, 1), "training_seed": seed, "trials": records}


def largest(space: dict) -> dict:
    """The most expensive configuration of the search space (to bound time and memory)."""
    return {"hidden": max(space["hidden"]), "heads": max(space["heads"]), "dropout": 0.0, "lr": space["lr"][0],
            "weight_decay": 0.0, "classifier_width": max(space["classifier_width"])}


def time_batches(model: torch.nn.Module, x: torch.Tensor, provider: Provider, device: torch.device, n: int, training: bool) -> float:
    """Mean seconds per mini-batch (sampling, transfer and step) over ``n`` batches, the first one left out."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train(training)
    stamps = [time.time()]
    for i, batch in enumerate(provider()):
        batch = batch.to(device)
        with torch.set_grad_enabled(training):
            logits, _ = model(x, batch)
            if training:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch.target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        stamps.append(time.time())
        if i + 1 >= n:
            break
    steps = np.diff(stamps)
    return float(steps[1:].mean() if len(steps) > 1 else steps.mean())


# ====================================================================== steps
def depth_choice(val: dict[int, list[float]]) -> dict[str, Any]:
    """Depth chosen on validation among the depths with message passing: the best mean of the main metric; a
    shallower depth is preferred when it is within the standard deviation between seeds of the best one."""
    means = {depth: float(np.mean(values)) for depth, values in val.items()}
    candidates = {depth: mean for depth, mean in means.items() if depth > 0}
    best = max(candidates, key=candidates.get)
    tolerance = float(np.std(val[best]))
    chosen = min(depth for depth, mean in candidates.items() if mean >= candidates[best] - tolerance)
    return {"depth": chosen, "best_mean_depth": best, "tolerance": tolerance, "val_mean": means,
            "val_std": {depth: float(np.std(values)) for depth, values in val.items()}, "val": val}


def setup(cfg_all: dict, purpose: str, eval_splits: tuple[str, ...] = ("val", "test")) -> tuple[GraphData, torch.device]:
    prepare_gpu(cfg_all["graph"]["loader"]["gpu_memory_cap_gib"], purpose)
    device = torch.device("cuda")
    return GraphData(cfg_all, device, eval_splits), device


def run_estimate(cfg_all: dict) -> None:
    """Time of the search before launching it: mini-batches of the most expensive configuration at the search depth."""
    cfg = cfg_all["gat"]
    budget = cfg["search"]
    bundle, device = setup(cfg_all, "Mesure de durée du GAT", eval_splits=("val",))
    hp, hops = largest(budget["space"]), budget["hops"]
    fit = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    val = restrict(bundle.supervised("val"), bundle.supervised("val")["in_main_set"])
    model = EdgeGAT(bundle.x.shape[1], fit["attr"].shape[1], hops, hp["hidden"], hp["heads"], hp["dropout"],
                    hp["classifier_width"]).to(device)
    torch.cuda.reset_peak_memory_stats()
    train_provider, _ = bundle.provider("train", fit, hops, True, 0, cfg["batch_size"])
    val_provider, _ = bundle.provider("val", val, hops, False, 0, cfg["batch_size"])
    train_step = time_batches(model, bundle.x, train_provider, device, 25, training=True)
    val_step = time_batches(model, bundle.x, val_provider, device, 10, training=False)
    train_batches = math.ceil(budget["train_fraction"] * len(fit["label"]) / cfg["batch_size"])
    val_batches = math.ceil(len(val["label"]) / cfg["batch_size"])
    epoch = train_batches * train_step + val_batches * val_step
    result = {"hops": hops, "configuration": hp, "batch_size": cfg["batch_size"], "train_step_seconds": round(train_step, 3),
              "val_step_seconds": round(val_step, 3), "train_batches": train_batches, "val_batches": val_batches,
              "epoch_seconds": round(epoch, 1), "trial_max_seconds": round(budget["max_epochs"] * epoch, 1),
              "search_max_seconds": round(budget["n_trials"] * budget["max_epochs"] * epoch, 1),
              "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    write_json_atomic(gat_file(cfg_all, "estimate.json"), result)
    print(f"époque de recherche (plus grande configuration, {hops} sauts) : {epoch:.0f} s ; essai au plus "
          f"{result['trial_max_seconds'] / 60:.1f} min ; {budget['n_trials']} essais au plus "
          f"{result['search_max_seconds'] / 3600:.2f} h ; pic {result['peak_gpu_mib'] / 1024:.1f} Gio")


def run_search(cfg_all: dict) -> None:
    bundle, device = setup(cfg_all, "Recherche d'hyperparamètres du GAT", eval_splits=("val",))   # no test split
    result = search(cfg_all["gat"], bundle, device, cfg_all["seeds"][0])
    write_json_atomic(gat_file(cfg_all, "search.json"), result)
    logger.info("%d essais en %.0f s, meilleur %.4f avec %s", result["trials_run"], result["seconds"],
                result["best_val_main_metric"], result["best_params"])


def run_depths(cfg_all: dict) -> None:
    cfg = cfg_all["gat"]
    bundle, device = setup(cfg_all, "Entraînement du GAT par profondeur")
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    seeds = cfg_all["seeds"][:cfg["depth_seeds"]]
    val = {}
    for hops in cfg["depths"]:
        by_seed = run_model(cfg_all, bundle, device, hops, "none", seeds, hp)
        val[hops] = [by_seed[seed] for seed in seeds]
    choice = depth_choice(val)
    path = gat_file(cfg_all, "selection.json")
    previous = read_json(path) if path.exists() else {}
    if previous and previous["depth"] != choice["depth"]:
        raise SystemExit(f"la profondeur retenue changerait de {previous['depth']} à {choice['depth']} : à examiner avant de continuer")
    kept = {key: previous[key] for key in ("variant", "retained_model") if key in previous}      # decisions already taken
    write_json_atomic(path, {"seeds": seeds, **choice, "retained_model": model_name(choice["depth"]), **kept})
    logger.info("profondeur retenue sur la validation : %d (%s)", choice["depth"],
                ", ".join(f"{d} : {m:.4f}" for d, m in choice["val_mean"].items()))


def run_complete(cfg_all: dict) -> None:
    """Complete the retained model to every seed of the configuration."""
    bundle, device = setup(cfg_all, "Complément des graines du GAT")
    selection = read_json(gat_file(cfg_all, "selection.json"))
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    extra = selection.get("variant", {}).get("retained_extra", "none")
    run_model(cfg_all, bundle, device, selection["depth"], extra, cfg_all["seeds"], hp)


def run_variant(cfg_all: dict, extra: str) -> None:
    """Train a variant of the mini-batches on the retained depth and compare it on validation with the base model,
    same seeds. (With one layer the extra edges already matter: a reference that cites the cited paper now sends
    it a message. The links between two other references need a second layer.)"""
    cfg = cfg_all["gat"]
    bundle, device = setup(cfg_all, f"Variante du GAT ({extra})")
    selection_path = gat_file(cfg_all, "selection.json")
    selection = read_json(selection_path)
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    seeds = cfg_all["seeds"][:cfg["depth_seeds"]]
    hops = selection["depth"]
    base = run_model(cfg_all, bundle, device, hops, "none", seeds, hp)       # already trained: only read
    by_seed = run_model(cfg_all, bundle, device, hops, extra, seeds, hp)
    means = {"none": float(np.mean([base[s] for s in seeds])), extra: float(np.mean([by_seed[s] for s in seeds]))}
    variant = selection.get("variant", {"depth": hops, "seeds": seeds, "val_mean": {}, "val": {}, "retained_extra": "none"})
    variant["val_mean"].update(means)
    variant["val"].update({"none": [base[s] for s in seeds], extra: [by_seed[s] for s in seeds]})
    variant["retained_extra"] = max(variant["val_mean"], key=variant["val_mean"].get)
    selection["variant"] = variant
    selection["retained_model"] = model_name(hops, variant["retained_extra"])
    write_json_atomic(selection_path, selection)
    logger.info("variante %s à %d sauts : validation %.4f contre %.4f pour le modèle de base ; retenu : %s", extra, hops,
                means[extra], means["none"], selection["retained_model"])


def gatv2_decision(val: dict[str, float], separation: dict[str, float], margin: float) -> dict[str, Any]:
    """GATv2 goes to the retained depth when it is better than the GAT on validation at the first depth, or when its
    attention separates the irrelevant references clearly better (``margin`` of AUC-ROC). Validation only."""
    better_metric = val["gatv2"] > val["gat"]
    better_attention = separation["gatv2"] - separation["gat"] >= margin
    return {"better_validation_metric": bool(better_metric), "clearly_better_attention": bool(better_attention),
            "attention_margin": margin, "go_deeper": bool(better_metric or better_attention)}


def has_validation_attention(cfg_all: dict, model: str, seeds: list[int]) -> bool:
    path = attention_file(cfg_all, model)
    if not path.exists():
        return False
    frame = read_attention(path)
    return set(seeds) <= set(frame.loc[frame.split == "val", "seed"].unique().tolist())


def run_gatv2(cfg_all: dict) -> None:
    """GATv2 at the first depth on the depth seeds, next to the GAT of the same depth, and the decision to train it
    at the retained depth. The decision reads the validation split only: metric and attention."""
    cfg = cfg_all["gat"]
    bundle, device = setup(cfg_all, "GATv2 à la première profondeur")
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    seeds, hops, data = cfg_all["seeds"][:cfg["depth_seeds"]], cfg["gatv2"]["first_hops"], bundle.data
    base_name, name = model_name(hops), model_name(hops, conv="gatv2")
    if not has_validation_attention(cfg_all, base_name, seeds):       # trained before the validation attention was kept
        logger.info("%s n'a pas d'attention sur la validation : réentraîné sur les graines %s", base_name, seeds)
        for path in (scores_dir(cfg_all) / f"{base_name}.parquet", scores_dir(cfg_all) / f"{base_name}.json",
                     attention_file(cfg_all, base_name)):
            path.unlink(missing_ok=True)
    base = run_model(cfg_all, bundle, device, hops, "none", seeds, hp)
    new = run_model(cfg_all, bundle, device, hops, "none", seeds, hp, conv="gatv2")
    mask = data.main[data.rows["val"]]
    separation = {conv: attention_separation(load_attention(attention_file(cfg_all, model), data.rows["val"], "val"),
                                             data.main_sets["val"], mask)
                  for conv, model in (("gat", base_name), ("gatv2", name))}
    val = {"gat": float(np.mean([base[s] for s in seeds])), "gatv2": float(np.mean([new[s] for s in seeds]))}
    decision = gatv2_decision(val, {conv: values["separation"] for conv, values in separation.items()},
                              cfg["gatv2"]["attention_margin"])
    write_json_atomic(gat_file(cfg_all, "gatv2.json"), {
        "hops": hops, "seeds": seeds, "val_mean": val, "val": {"gat": [base[s] for s in seeds], "gatv2": [new[s] for s in seeds]},
        "attention_on_validation": separation, **decision})
    # the scores of the first depth may have been retrained: the depth choice is recomputed from the saved scores
    selection_path = gat_file(cfg_all, "selection.json")
    selection = read_json(selection_path)
    choice_val = {int(depth): values for depth, values in selection["val"].items()}
    choice_val[hops] = [base[s] for s in seeds]
    choice = depth_choice(choice_val)
    if choice["depth"] != selection["depth"]:
        raise SystemExit(f"la profondeur retenue changerait de {selection['depth']} à {choice['depth']} : à examiner")
    write_json_atomic(selection_path, {**selection, **choice})
    logger.info("GATv2 à %d saut(s) : validation %.4f contre %.4f pour le GAT ; séparation par l'attention %.3f contre %.3f ; "
                "profondeur retenue à entraîner : %s", hops, val["gatv2"], val["gat"], separation["gatv2"]["separation"],
                separation["gat"]["separation"], "oui" if decision["go_deeper"] else "non")


def run_gatv2_deep(cfg_all: dict) -> None:
    """GATv2 at the retained depth, with the mini-batches of the retained GAT; only when the decision says so."""
    cfg = cfg_all["gat"]
    decision = read_json(gat_file(cfg_all, "gatv2.json"))
    if not decision["go_deeper"]:
        raise SystemExit("la règle de décision ne demande pas d'entraîner GATv2 à la profondeur retenue")
    bundle, device = setup(cfg_all, "GATv2 à la profondeur retenue")
    selection = read_json(gat_file(cfg_all, "selection.json"))
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    extra = selection.get("variant", {}).get("retained_extra", "none")
    run_model(cfg_all, bundle, device, selection["depth"], extra, cfg_all["seeds"][:cfg["depth_seeds"]], hp, conv="gatv2")


def run_memory(cfg_all: dict, extra: str) -> None:
    """Peak memory and time of a few training mini-batches of a variant, at the batch size of the base model."""
    cfg = cfg_all["gat"]
    bundle, device = setup(cfg_all, f"Mesure de mémoire de la variante {extra}")
    selection = read_json(gat_file(cfg_all, "selection.json"))
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    hops = selection["depth"]
    fit = restrict(bundle.supervised("train"), bundle.supervised("train")["in_main_set"])
    model = EdgeGAT(bundle.x.shape[1], fit["attr"].shape[1], hops, hp["hidden"], hp["heads"], hp["dropout"],
                    hp["classifier_width"]).to(device)
    provider, n_batches = bundle.provider("train", fit, hops, True, 0, cfg["batch_size"], extra)
    torch.cuda.reset_peak_memory_stats()
    result: dict[str, Any] = {"extra_edges": extra, "hops": hops, "batch_size": cfg["batch_size"], "batches_per_epoch": n_batches}
    try:
        step = time_batches(model, bundle.x, provider, device, 8, training=True)
        result.update(fits=True, step_seconds=round(step, 3), epoch_seconds=round(step * n_batches, 1),
                      peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    except torch.OutOfMemoryError:
        result.update(fits=False)
    write_json_atomic(gat_file(cfg_all, f"memory_{extra}.json"), result)
    print(result)


# ====================================================================== controls (phase 11)
def control_seeds(cfg_all: dict, extra: str, n_seeds: int | None = None) -> list[int]:
    """Seeds of a control: the first ones of the configuration, as many as ``controls.gat`` plans (``n_seeds`` may
    ask for fewer, to train the first seeds of every control before the others)."""
    planned = cfg_all["controls"]["gat"][extra]
    return cfg_all["seeds"][:min(n_seeds or planned, planned)]


def run_control(cfg_all: dict, extra: str, n_seeds: int | None = None) -> None:
    """Train a control of the retained GAT: same depth, same hyper-parameters, same mini-batches, same seeds.
    Nothing is selected from it and ``selection.json`` is not written."""
    bundle, device = setup(cfg_all, f"Contrôle du GAT ({extra})")
    selection = read_json(gat_file(cfg_all, "selection.json"))
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    run_model(cfg_all, bundle, device, selection["depth"], extra, control_seeds(cfg_all, extra, n_seeds), hp)


def architecture_models(cfg_all: dict) -> dict[str, str]:
    """Control 6: the two models without message passing of the decomposition at equal architecture, the network
    with zero hops that reads the structure counts (``counts``) and the same without them (``plain``)."""
    cfg = cfg_all["controls"]["architecture"]
    return {"counts": model_name(cfg["hops"]), "plain": model_name(cfg["hops"], cfg["plain"])}


def run_control_architecture(cfg_all: dict) -> None:
    """Control 6: the network without message passing, without the structure counts, on the seeds of the retained
    model; and the network without message passing that reads them, completed to the same seeds (those already
    trained are kept). Same code and same hyper-parameters as the retained GAT; nothing is selected from them and
    ``selection.json`` is not written."""
    cfg = cfg_all["controls"]["architecture"]
    if cfg["hops"] != 0:
        raise SystemExit("le contrôle à architecture égale porte sur le modèle à zéro saut")
    bundle, device = setup(cfg_all, "Contrôle du GAT (architecture égale, zéro saut)")
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    seeds = cfg_all["seeds"][:cfg["seeds"]]
    for extra in (cfg["plain"], "none"):
        run_model(cfg_all, bundle, device, cfg["hops"], extra, seeds, hp)


def reach_file(cfg_all: dict, extra: str = "cited") -> Path:
    """What ``control-reach`` measured for a control: ``cited`` (is the message citing -> cited in the mini-batch?)
    or ``cited_nociting`` (had the citing article been sampled in the subgraph of the cited paper, before its removal?)."""
    return scores_dir(cfg_all) / "controls" / {"cited": "direct_message.npz", "cited_nociting": "citing_sampled.npz"}[extra]


def run_control_reach(cfg_all: dict, extra: str = "cited") -> None:
    """For every test edge and every seed of a control, a pass over the mini-batches that score the test split.
    ``cited``: is the message citing -> cited there? ``cited_nociting``: was the citing article in the sampled
    subgraph of the cited paper, at any hop, before it was removed? Sampling only, no model; the pass is drawn again
    with the settings and the seed of the evaluation, it is not the very pass that gave the saved scores."""
    cfg = cfg_all["gat"]
    bundle = GraphData(cfg_all, torch.device("cpu"), ("test",))
    hops = read_json(gat_file(cfg_all, "selection.json"))["depth"]
    every = bundle.supervised("test")
    flags = {}
    for seed in control_seeds(cfg_all, extra):
        reached = torch.zeros(len(every["label"]), dtype=torch.bool)
        if CONTROLS[extra].drop_citing:
            split = int(bundle.loader_cfg.get("disjoint_split", 1))
            for batch in node_loader(bundle.graph("test"), every["index"][1], bundle.loader_cfg, shuffle=False, seed=seed,
                                     batch_size=cfg["batch_size"] // split, hops=hops):
                out, present = without_citing(batch, every)
                reached[out.position] = present
        else:
            provider, _ = bundle.provider("test", every, hops, False, seed, cfg["batch_size"], extra)
            for batch in provider():
                reached[batch.position] = citing_reaches_cited(batch)
        flags[f"seed_{seed}"] = reached.numpy()
        logger.info("%s, graine %d : le citant est dans le voisinage échantillonné du cité pour %.1f %% des arêtes du test",
                    extra, seed, 100 * float(reached.float().mean()))
    path = reach_file(cfg_all, extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rows=bundle.data.rows["test"], hops=np.array(hops), **flags)


def run_control_trial(cfg_all: dict, only: str | None = None) -> None:
    """A short run of every control (or of ``only``) before the real ones: one epoch on a small part of the train
    edges, validation only, nothing saved. It shows that each control trains and scores, and gives its peak memory
    and the time of a whole epoch, to announce before the launch."""
    cfg = cfg_all["gat"]
    bundle, device = setup(cfg_all, "Essai court des contrôles du GAT", eval_splits=("val",))
    hops = read_json(gat_file(cfg_all, "selection.json"))["depth"]
    hp = read_json(gat_file(cfg_all, "search.json"))["best_params"]
    fraction = 0.05
    for extra in ([only] if only else CONTROLS):
        scores, info, attention = train(hp, hops, cfg_all["seeds"][0], bundle, device, 1, 1, cfg["batch_size"],
                                        eval_splits=("val",), extra=extra, train_fraction=fraction)
        assert attention is None and np.isfinite(scores["val"]).all()
        logger.info("essai %s : validation %.4f après une époque sur 5 %% du train, %.0f s en tout, %.0f s pour cette "
                    "part d'époque (soit environ %.0f s par époque entière), pic %.1f Gio, %d arêtes de messages par lot",
                    model_name(hops, extra), info["val_main_metric"], info["seconds"], info["epoch_seconds"],
                    info["epoch_seconds"] / fraction, info["peak_gpu_mib"] / 1024, info["message_edges_per_batch"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["estimate", "search", "depths", "complete", "variant", "memory", "gatv2", "gatv2-deep",
                                         "control", "control-reach", "control-trial", "control-architecture"])
    parser.add_argument("--extra", choices=[*EXTRAS[1:], *CONTROLS], default="references")
    parser.add_argument("--seeds", type=int, default=None, help="control: train the first seeds only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg_all = load_config()
    control_step = args.step in ("control", "control-reach", "control-trial")
    if args.extra in CONTROLS and not control_step or args.step == "control" and args.extra not in CONTROLS:
        raise SystemExit(f"--extra {args.extra} ne va pas avec l'étape {args.step}")
    if args.step == "control":
        run_control(cfg_all, args.extra, args.seeds)
    elif args.step == "control-reach":                          # without --extra: the ``cited`` control
        run_control_reach(cfg_all, args.extra if args.extra in CONTROLS else "cited")
    elif args.step == "control-trial":                          # without --extra: every control
        run_control_trial(cfg_all, args.extra if args.extra in CONTROLS else None)
    elif args.step == "control-architecture":
        run_control_architecture(cfg_all)
    elif args.step in ("variant", "memory"):
        (run_variant if args.step == "variant" else run_memory)(cfg_all, args.extra)
    else:
        {"estimate": run_estimate, "search": run_search, "depths": run_depths, "complete": run_complete,
         "gatv2": run_gatv2, "gatv2-deep": run_gatv2_deep}[args.step](cfg_all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
