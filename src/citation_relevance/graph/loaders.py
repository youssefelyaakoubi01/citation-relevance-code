"""Mini-batches of supervised edges with neighbor sampling, and a trial run on the GPU.

Node features stay in main memory; only the mini-batch goes to the GPU. For the two ends of an edge
to classify, **every outgoing reference is kept** (relation ``cited_by``, whose target is the citing
paper) and only the incoming citations (relation ``cites``, whose target is the cited paper) are
sampled: an evaluated article sees its whole reference list.

``python -m citation_relevance.graph.loaders`` runs one forward-backward pass of a small GAT and a
small HAN on the GPU, looks for the largest batch size that fits under ``graph.loader.gpu_memory_cap_gib``
and writes ``trial.json`` (peak memory, time per mini-batch, estimated time per epoch). These are
trial models: nothing is trained here.

``ViewCitations`` and ``add_citations`` serve the variants of phase 7 that add edges to a mini-batch: the
citations of the view between the references of a same citing article, or between all the sampled nodes.
Only citations visible at the view are ever added.

Every training must start with ``prepare_gpu`` (``utils.device``): it checks that the memory cap is
really free and stops with a clear message otherwise, instead of failing halfway.
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any

import numpy as np
import torch
from scipy import sparse
from torch_geometric.data import HeteroData
from torch_geometric.loader import LinkNeighborLoader, NeighborLoader
from torch_geometric.nn import GATConv, HANConv

from citation_relevance.graph.build import (
    CITED_BY,
    CITES,
    METAPATHS,
    load_metapaths,
    load_store,
    metapath_graph,
    paper_features,
    paper_graph,
    supervised_edges,
    to_directed_homogeneous,
    visible_edges,
)
from citation_relevance.utils.config import ROOT, load_config
from citation_relevance.utils.device import gpu_info, prepare_gpu
from citation_relevance.utils.seed import set_seed

logger = logging.getLogger("loaders")


def neighbor_settings(graph: HeteroData, cfg: dict, hops: int | None = None,
                      neighbours: dict[tuple, list[int]] | None = None) -> dict[tuple, list[int]]:
    """Number of neighbours sampled per relation and per hop (-1: all of them); ``hops`` shortens the lists.
    ``neighbours`` replaces the list of some relations (0 at every hop: the relation is never followed)."""
    out = {}
    for edge_type in graph.edge_types:
        if edge_type == CITED_BY:
            out[edge_type] = list(cfg["references"])      # the references of a paper: all of them at the first hop
        elif edge_type == CITES:
            out[edge_type] = list(cfg["citations"])       # the papers citing it: sampled
        elif edge_type[1] in METAPATHS:
            out[edge_type] = list(cfg["metapath"])
        else:
            out[edge_type] = list(cfg["metadata"])
    for edge_type, values in (neighbours or {}).items():
        if edge_type not in out or len(values) != len(out[edge_type]):
            raise ValueError(f"voisins par saut invalides pour {edge_type} : {values}")
        out[edge_type] = list(values)
    return {edge_type: values[:hops] for edge_type, values in out.items()} if hops else out


def link_loader(graph: HeteroData, supervised: dict[str, torch.Tensor], cfg: dict, shuffle: bool, seed: int,
                batch_size: int | None = None, hops: int | None = None,
                neighbours: dict[tuple, list[int]] | None = None) -> LinkNeighborLoader:
    """Mini-batches over the supervised edges of a split, with message passing on ``graph`` (a view)."""
    set_seed(seed)
    return LinkNeighborLoader(
        graph, num_neighbors=neighbor_settings(graph, cfg, hops, neighbours), edge_label_index=(CITES, supervised["index"]),
        edge_label=supervised["label"], batch_size=batch_size or cfg["batch_size"], shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )


def node_loader(graph: HeteroData, nodes: torch.Tensor, cfg: dict, shuffle: bool, seed: int, batch_size: int | None = None,
                hops: int | None = None) -> NeighborLoader:
    """Mini-batches seeded from the papers ``nodes`` alone, with **one separate sampled subgraph per seed**
    (``disjoint``): ``batch["paper"].batch`` tells which seed a sampled node belongs to, and the seed of subgraph i is
    node i. Same numbers of neighbours per hop as ``link_loader``. A paper given twice is two seeds."""
    set_seed(seed)
    return NeighborLoader(
        graph, num_neighbors=neighbor_settings(graph, cfg, hops), input_nodes=("paper", nodes), disjoint=True,
        batch_size=batch_size or cfg["batch_size"], shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


def batch_edges(batch: HeteroData, supervised: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Edges to classify of a mini-batch: local endpoints, label, and their features looked up by row."""
    store = batch[CITES]
    return {"index": store.edge_label_index, "label": store.edge_label, "attr": supervised["attr"][store.input_id],
            "rows": supervised["rows"][store.input_id]}


def restrict(supervised: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """The supervised edges selected by ``mask`` (for instance those of the main set), in the same order."""
    return {key: (value[:, mask] if key == "index" else value[mask]) for key, value in supervised.items()}


# ====================================================================== extra edges of a mini-batch
class ViewCitations:
    """The citations visible at a view, as a sparse matrix (citing rows, cited columns)."""

    def __init__(self, store: dict, view: str) -> None:
        index = visible_edges(store, "cites", view).numpy()
        n = store["num_nodes"]["paper"]
        self.n = n
        self.adjacency = sparse.csr_matrix((np.ones(index.shape[1], dtype=np.int8), (index[0], index[1])), shape=(n, n))
        self.adjacency.sort_indices()
        self._links: dict[int, np.ndarray] = {}        # per citing article: the citations between its references

    def links_of(self, article: int) -> np.ndarray:
        """Citations u -> v between two references of ``article``, as numbers ``u * n + v`` (kept once computed)."""
        if article not in self._links:
            matrix = self.adjacency
            references = matrix.indices[matrix.indptr[article]:matrix.indptr[article + 1]]        # sorted
            starts, ends = matrix.indptr[references], matrix.indptr[references + 1]
            cited = np.concatenate([matrix.indices[a:b] for a, b in zip(starts, ends, strict=True)]) if len(references) \
                else np.zeros(0, dtype=matrix.indices.dtype)
            citing = np.repeat(references, ends - starts)
            position = np.minimum(np.searchsorted(references, cited), max(len(references) - 1, 0))
            keep = references[position] == cited if len(references) else np.zeros(0, dtype=bool)
            self._links[article] = citing[keep].astype(np.int64) * self.n + cited[keep]
        return self._links[article]

    def between_references(self, citing: np.ndarray) -> np.ndarray:
        """Pairs (u, v), u cites v, where u and v are both references of a same article of ``citing``."""
        keys = np.unique(np.concatenate([self.links_of(int(article)) for article in np.unique(citing)]))
        return np.stack([keys // self.n, keys % self.n])

    def among(self, nodes: np.ndarray) -> np.ndarray:
        """Every pair (u, v), u cites v, with both ends in ``nodes``."""
        nodes = np.unique(nodes)
        found = self.adjacency[nodes][:, nodes].tocoo()
        return np.stack([nodes[found.row], nodes[found.col]])


def add_citations(batch: HeteroData, pairs: np.ndarray, replace: bool = False) -> HeteroData:
    """Add citations (global paper numbers, both ends in the mini-batch) to both relations of a mini-batch,
    without repeating an edge that is already there. With ``replace`` they become the only edges."""
    n_id = batch["paper"].n_id.numpy()
    order = np.argsort(n_id)
    position = np.searchsorted(n_id[order], pairs)
    if (n_id[order][np.minimum(position, len(n_id) - 1)] != pairs).any():
        raise ValueError("une arête ajoutée a une extrémité hors du mini-lot")
    citing, cited = order[position]
    for relation, (src, dst) in ((CITES, (citing, cited)), (CITED_BY, (cited, citing))):
        new = np.stack([src, dst]).astype(np.int64)
        if not replace:
            current = batch[relation].edge_index.numpy()
            known, keys = np.sort(current[0] * len(n_id) + current[1]), new[0] * len(n_id) + new[1]
            fresh = known[np.minimum(np.searchsorted(known, keys), len(known) - 1)] != keys if len(known) else np.ones(len(keys), bool)
            new = np.concatenate([current, new[:, fresh]], axis=1)
        batch[relation].edge_index = torch.from_numpy(new)
        if "e_id" in batch[relation]:
            del batch[relation].e_id                                      # no longer aligned with the edges
    return batch


# ====================================================================== trial models
class EdgeScorer(torch.nn.Module):
    """Score of an edge from the representations of its two ends and its features."""

    def __init__(self, hidden: int, n_features: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * hidden + n_features, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor, index: torch.Tensor, attr: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h[index[0]], h[index[1]], attr], dim=1)).squeeze(1)


class TrialGAT(torch.nn.Module):
    """One ``GATConv`` per hop; the direction of the citation is an edge attribute."""

    def __init__(self, in_dim: int, hidden: int, n_features: int, layers: int) -> None:
        super().__init__()
        self.convs = torch.nn.ModuleList(GATConv(in_dim if i == 0 else hidden, hidden, heads=2, edge_dim=2, concat=False)
                                         for i in range(layers))
        self.score = EdgeScorer(hidden, n_features)

    def forward(self, batch: HeteroData, edges: dict[str, torch.Tensor]) -> torch.Tensor:
        data = to_directed_homogeneous(batch)
        h = data.x
        for i, conv in enumerate(self.convs):
            h = conv(torch.relu(h) if i else h, data.edge_index, data.edge_attr)
        return self.score(h, edges["index"], edges["attr"])


class TrialHAN(torch.nn.Module):
    """One ``HANConv`` per hop: a layer already aggregates the neighbours reached through every metapath."""

    def __init__(self, in_dim: int, hidden: int, n_features: int, metadata: tuple, layers: int) -> None:
        super().__init__()
        self.convs = torch.nn.ModuleList(HANConv(in_dim if i == 0 else hidden, hidden, metadata, heads=2)
                                         for i in range(layers))
        self.score = EdgeScorer(hidden, n_features)

    def forward(self, batch: HeteroData, edges: dict[str, torch.Tensor]) -> torch.Tensor:
        h = batch["paper"].x
        for i, conv in enumerate(self.convs):
            h = conv({"paper": torch.relu(h) if i else h}, batch.edge_index_dict)["paper"]
        return self.score(h, edges["index"], edges["attr"])


def trial_step(model: torch.nn.Module, loader: LinkNeighborLoader, supervised: dict, device: torch.device,
               n_batches: int = 5) -> dict[str, Any]:
    """A few forward-backward passes; returns the batch sizes seen, the peak GPU memory and the timings."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    nodes, edges_seen, sample_times, step_times, losses = [], [], [], [], []
    iterator = iter(loader)
    for _ in range(n_batches):
        start = time.time()
        batch = next(iterator)
        sample_times.append(time.time() - start)
        edges = batch_edges(batch, supervised)
        start = time.time()
        batch = batch.to(device)
        edges = {k: v.to(device) for k, v in edges.items()}
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch, edges), edges["label"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.time() - start)
        nodes.append(int(batch["paper"].num_nodes))
        edges_seen.append(sum(int(batch[t].edge_index.shape[1]) for t in batch.edge_types))
        losses.append(float(loss))
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
    reserved = torch.cuda.max_memory_reserved() / 2**20 if device.type == "cuda" else 0.0
    mean = lambda values: sum(values) / len(values)
    return {"batches": n_batches, "nodes_per_batch": round(mean(nodes)), "max_nodes_per_batch": max(nodes),
            "edges_per_batch": round(mean(edges_seen)), "sampling_seconds": round(mean(sample_times), 4),
            "step_seconds": round(mean(step_times[1:] or step_times), 4), "first_step_seconds": round(step_times[0], 4),
            "peak_gpu_mib": round(peak, 1), "peak_reserved_mib": round(reserved, 1),
            "loss_first_batch": round(losses[0], 4)}




def run_trial(cfg_all: dict) -> dict:
    """Largest batch size that fits under the GPU memory cap for each model variant; writes ``trial.json``."""
    cfg, loader_cfg = cfg_all["graph"], cfg_all["graph"]["loader"]
    cap = loader_cfg["gpu_memory_cap_gib"]
    free = prepare_gpu(cap, "Essai de mini-lots")       # stops here when the cap is not free
    device = torch.device("cuda")
    directory = ROOT / cfg["out_dir"]
    store = load_store(directory)
    x = paper_features(ROOT / cfg_all["features"]["embeddings_dir"], store, directory)
    supervised = supervised_edges(store, "train")
    n_train, n_features, hidden = len(supervised["label"]), supervised["attr"].shape[1], cfg["trial_hidden"]
    result: dict[str, Any] = {"device": str(device), "gpu": gpu_info(), "free_gib_at_start": round(free, 2),
                              "cap_gib": cap, "hidden": hidden, "n_train_edges": n_train,
                              "features_in_memory_gib": round(x.numel() * 4 / 2**30, 2), "models": {}}
    graphs = {"GAT": paper_graph(store, "train", x),
              "HAN": metapath_graph(store, load_metapaths(directory, "train"), "train", x)}
    for kind, hops in [(kind, hops) for kind in graphs for hops in loader_cfg["depths"]]:
        key, graph = f"{kind.lower()}_{hops}", graphs[kind]
        entry: dict[str, Any] = {"model": kind, "hops": hops, "sizes": {}, "largest_batch": None,
                                 "settings": {" ".join(k): v for k, v in neighbor_settings(graph, loader_cfg, hops).items()}}
        for batch_size in loader_cfg["trial_batch_sizes"]:      # increasing: stop at the first one that does not fit
            loader = link_loader(graph, supervised, loader_cfg, shuffle=True, seed=cfg["seed"], batch_size=batch_size,
                                 hops=hops)
            model = (TrialGAT(x.shape[1], hidden, n_features, hops) if kind == "GAT"
                     else TrialHAN(x.shape[1], hidden, n_features, graph.metadata(), hops))
            try:
                outcome = trial_step(model, loader, supervised, device)
                batches = math.ceil(n_train / batch_size)
                outcome["batches_per_epoch"] = batches
                outcome["epoch_seconds"] = round(batches * (outcome["sampling_seconds"] + outcome["step_seconds"]), 1)
                entry["largest_batch"] = batch_size
            except torch.OutOfMemoryError:
                outcome = {"out_of_memory": True}
            del model, loader
            torch.cuda.empty_cache()
            entry["sizes"][str(batch_size)] = outcome
            logger.info("%s, lot de %d : %s", key, batch_size, outcome)
            if outcome.get("out_of_memory"):
                break
        result["models"][key] = entry
    (directory / "trial.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    result = run_trial(load_config())
    for key, entry in result["models"].items():
        best = entry["sizes"].get(str(entry["largest_batch"]), {})
        print(f"{key:11s} plus grand lot {entry['largest_batch']}, époque estimée {best.get('epoch_seconds')} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
