"""PyTorch Geometric graphs: heterogeneous, metapath-based (HAN) and homogeneous (GAT).

Everything follows the visibility rule: labels of val and test are hidden, not edges. An edge is
visible from a split on (``LEVELS``): a ``cites`` edge from the split of its citing paper
(``graph_edges.visible_from``), a metadata edge (author, source, topic, institution) from the split of
the publication year of its paper. A *view* holds the edges visible at a split: train, train + val,
everything. References set aside in phase 3 are in no view. Injected negatives are in the views
like real references, without their label.

The supervised edges (label, split, type, thematic category, normalized features of phase 4) are
kept in a separate store that never takes part in message passing.

Files written to ``graph.out_dir``: ``graph.pt`` (structure, as plain tensors), ``node_ids.npz``,
``metapaths_<view>.pt`` (capped P-A-P, P-S-P and P-T-P neighbours), ``graph_summary.json``.
Paper features are the SPECTER2 embeddings, attached when a graph is assembled.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy import sparse
from torch_geometric.data import Data, HeteroData

from citation_relevance.data.extract import write_json_atomic
from citation_relevance.data.labels import CATEGORIES, NEG_TYPES, class_edges, load_papers, split_of
from citation_relevance.features.edge_features import FEATURES_11, MAIN_SET
from citation_relevance.features.embeddings import load_embeddings
from citation_relevance.utils.config import ROOT, load_config

logger = logging.getLogger("graph")

VIEWS = ("train", "val", "test")
LEVELS = {name: level for level, name in enumerate(VIEWS)}
# name -> (source type, relation, target type, name of the inverse relation)
RELATIONS = {
    "cites": ("paper", "cites", "paper", "cited_by"),
    "written_by": ("paper", "written_by", "author", "writes"),
    "published_in": ("paper", "published_in", "source", "publishes"),
    "has_topic": ("paper", "has_topic", "topic", "topic_of"),
    "paper_institution": ("paper", "affiliated_with", "institution", "hosts"),
    "author_institution": ("author", "affiliated_with", "institution", "employs"),
}
METAPATHS = {"pap": "written_by", "psp": "published_in", "ptp": "has_topic"}   # P-A-P, P-S-P, P-T-P
METAPATH_FR = {"pap": "P-A-P", "psp": "P-S-P", "ptp": "P-T-P"}
CITES = ("paper", "cites", "paper")          # citing -> cited: a paper aggregates from the papers citing it
CITED_BY = ("paper", "cited_by", "paper")    # cited -> citing: a paper aggregates from its references


# ====================================================================== construction
def sorted_edges(src: np.ndarray, dst: np.ndarray, level: np.ndarray) -> dict[str, torch.Tensor]:
    order = np.lexsort((dst, src))
    return {"index": torch.from_numpy(np.stack([src[order], dst[order]]).astype(np.int64)),
            "level": torch.from_numpy(level[order].astype(np.int8))}


def build_store(tables: Path, labels: Path, features: Path, labels_cfg: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Structure of the graph as tensors, and the identifiers of the nodes of every type."""
    read = lambda path, cols=None: pq.read_table(path, columns=cols).to_pandas()
    p = load_papers(tables, class_edges(labels_cfg))
    paper_level = np.vectorize(LEVELS.get)(split_of(p.year, labels_cfg["splits"])).astype(np.int8)

    ids: dict[str, np.ndarray] = {"paper": p.ids.astype(str)}
    nodes: dict[str, pd.DataFrame] = {}
    for kind, table, key in (("author", "authors", "author_id"), ("source", "sources", "source_id"),
                             ("topic", "topics", "topic_id"), ("institution", "institutions", "institution_id")):
        nodes[kind] = read(tables / f"{table}.parquet").sort_values(key, ignore_index=True)
        ids[kind] = nodes[kind][key].to_numpy(dtype=str)
    position = {kind: pd.Index(values) for kind, values in ids.items()}

    edges: dict[str, dict] = {}
    graph = read(labels / "graph_edges.parquet")
    edges["cites"] = sorted_edges(p.index_of(graph.citing_id), p.index_of(graph.cited_id),
                                  graph.visible_from.map(LEVELS).to_numpy())
    for name, table, kind, key in (("written_by", "written_by", "author", "author_id"),
                                   ("published_in", "published_in", "source", "source_id"),
                                   ("has_topic", "has_topic", "topic", "topic_id")):
        frame = read(tables / f"{table}.parquet", ["paper_id", key]).drop_duplicates()
        src = p.index_of(frame.paper_id)
        edges[name] = sorted_edges(src, position[kind].get_indexer(frame[key]), paper_level[src])
    triples = read(tables / "affiliated_with.parquet")
    triples["level"] = paper_level[p.index_of(triples.paper_id)]
    pairs = triples.drop_duplicates(["paper_id", "institution_id"])
    edges["paper_institution"] = sorted_edges(p.index_of(pairs.paper_id),
                                              position["institution"].get_indexer(pairs.institution_id),
                                              pairs.level.to_numpy())
    # an author-institution pair is visible from the first paper that carries it
    pairs = triples.groupby(["author_id", "institution_id"], as_index=False)["level"].min()
    edges["author_institution"] = sorted_edges(position["author"].get_indexer(pairs.author_id),
                                               position["institution"].get_indexer(pairs.institution_id),
                                               pairs.level.to_numpy())

    labeled = read(labels / "edges_labeled.parquet")
    normalized = read(features / "edge_features_normalized.parquet")
    if not (labeled[["citing_id", "cited_id"]].to_numpy() == normalized[["citing_id", "cited_id"]].to_numpy()).all():
        raise SystemExit("edges_labeled et edge_features_normalized ne décrivent pas les mêmes arêtes")
    supervised = {
        "index": torch.from_numpy(np.stack([p.index_of(labeled.citing_id), p.index_of(labeled.cited_id)]).astype(np.int64)),
        "label": torch.tensor(labeled.label.to_numpy(dtype=np.int8)),
        "split": torch.from_numpy(labeled.split.map(LEVELS).to_numpy(dtype=np.int8)),
        "neg_type": torch.from_numpy(labeled.neg_type.map({k: i for i, k in enumerate(NEG_TYPES)}).fillna(-1)
                                     .to_numpy(dtype=np.int8)),
        "category": torch.from_numpy(labeled.thematic_category.map({k: i for i, k in enumerate(CATEGORIES)})
                                     .fillna(-1).to_numpy(dtype=np.int8)),
        "attr": torch.tensor(normalized[FEATURES_11].to_numpy(dtype=np.float32)),
        # supervised and evaluated only when the cited paper has another visible citer (phase 6 rule)
        "in_main_set": torch.tensor(normalized[MAIN_SET].to_numpy(dtype=bool)),
    }
    code = lambda series: torch.from_numpy(pd.factorize(series.fillna("?"), sort=True)[0].astype(np.int64))
    store = {
        "num_nodes": {kind: len(values) for kind, values in ids.items()},
        "paper_level": torch.from_numpy(paper_level),
        "edges": edges,
        "supervised": supervised,
        "feature_names": list(FEATURES_11),   # the ten features of phase 4, then cited_in_degree
        # categorical attributes of the other node types; none of them derives from a label
        "node_attr": {"source": {"type": code(nodes["source"]["type"])},
                      "institution": {"type": code(nodes["institution"]["type"]),
                                      "country": code(nodes["institution"]["country_code"])},
                      "topic": {"field": code(nodes["topic"]["field_id"]), "subfield": code(nodes["topic"]["subfield_id"])}},
    }
    return store, ids


# ====================================================================== metapaths
def cap_per_target(target: np.ndarray, neighbour: np.ndarray, cap: int, rng: np.random.Generator,
                   n: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct (target, neighbour) pairs, at most ``cap`` neighbours per target, chosen uniformly at random."""
    key = np.unique(target.astype(np.int64) * n + neighbour)
    target, neighbour = key // n, key % n
    order = np.lexsort((rng.random(len(target)), target))
    target, neighbour = target[order], neighbour[order]
    starts = np.flatnonzero(np.diff(target, prepend=-1))
    rank = np.arange(len(target)) - np.repeat(starts, np.diff(np.append(starts, len(target))))
    keep = rank < cap
    return target[keep], neighbour[keep]


def sample_metapath(papers: np.ndarray, entities: np.ndarray, visible: np.ndarray, cap: int,
                    rng: np.random.Generator) -> tuple[torch.Tensor, dict]:
    """Capped P-X-P neighbours among the visible papers; edges go from the neighbour to the paper.

    A paper with few path-neighbours has them listed and subsampled exactly. A paper with many gets
    ``2 * cap`` paths drawn at random (so a neighbour reached through several entities is more likely),
    deduplicated and cut to ``cap``. Only the paper-entity links are read: no label is involved.
    """
    n = len(visible)
    keep = visible[papers]
    p, e = papers[keep], entities[keep]
    order = np.lexsort((p, e))
    p, e = p[order], e[order]
    codes, start, size = np.unique(e, return_index=True, return_counts=True)
    entity = np.searchsorted(codes, e)
    position = np.arange(len(p)) - start[entity]          # rank of the paper among the members of its entity
    weight = size[entity] - 1                              # path-neighbours brought by this (paper, entity) link
    n_paths = np.bincount(p, weights=weight, minlength=n).astype(np.int64)
    small = n_paths[p] <= 4 * cap

    # ---- papers with few path-neighbours: list them all
    links = np.flatnonzero(small & (weight > 0))
    repeat = size[entity[links]]
    link = np.repeat(links, repeat)
    offset = np.arange(int(repeat.sum())) - np.repeat(np.cumsum(repeat) - repeat, repeat)
    target, neighbour = p[link], p[start[entity[link]] + offset]
    not_self = neighbour != target
    targets, neighbours = [target[not_self]], [neighbour[not_self]]

    # ---- papers with many: draw paths at random
    links = np.flatnonzero(~small)
    links = links[np.argsort(p[links], kind="stable")]
    if len(links):
        cumulative = np.cumsum(weight[links])
        first = np.flatnonzero(np.diff(p[links], prepend=-1))
        large = p[links][first]
        before = np.concatenate([[0], cumulative])[first]
        draws = 2 * cap
        u = (rng.random((len(large), draws)) * n_paths[large][:, None]).astype(np.int64) + before[:, None]
        at = np.searchsorted(cumulative, u, side="right")
        chosen = links[at]
        member = u - (cumulative[at] - weight[chosen])
        member = member + (member >= position[chosen])    # skip the paper itself
        targets.append(np.repeat(large, draws))
        neighbours.append(p[start[entity[chosen]] + member].ravel())

    target, neighbour = cap_per_target(np.concatenate(targets), np.concatenate(neighbours), cap, rng, n)
    with_neighbours = n_paths[n_paths > 0]
    stats = {"paths_uncapped": int(weight.sum()), "papers_with_neighbours": len(with_neighbours),
             "path_neighbours_median": float(np.median(with_neighbours)) if len(with_neighbours) else 0.0,
             "path_neighbours_max": int(n_paths.max()), "edges_capped": len(target),
             "papers_at_cap": int((np.bincount(target, minlength=n) == cap).sum())}
    return torch.from_numpy(np.stack([neighbour, target]).astype(np.int64)), stats


def nearest_metapath(papers: np.ndarray, entities: np.ndarray, visible: np.ndarray, x: torch.Tensor, cap: int,
                     block_cells: int = 2**28) -> tuple[torch.Tensor, dict]:
    """P-X-P neighbours among the visible papers, the ``cap`` nearest by cosine similarity of the embeddings instead of
    a random draw; edges go from the neighbour to the paper.

    ``x`` holds one L2-normalized row per paper, on the device where the similarities are computed. Inside every
    entity, each member gets its ``cap`` nearest other members (by blocks of ``block_cells`` similarities); a paper
    with several entities keeps the ``cap`` nearest of all of them. Only the paper-entity links, the visibility of
    the papers and their embeddings are read: no label is involved.
    """
    n = len(visible)
    keep = visible[papers]
    p, e = papers[keep], entities[keep]
    order = np.lexsort((p, e))
    p = p[order]
    _, start, size = np.unique(e[order], return_index=True, return_counts=True)
    targets, neighbours, values = [], [], []
    for first, count in zip(start[size > 1].tolist(), size[size > 1].tolist(), strict=True):
        members = torch.from_numpy(p[first:first + count]).to(x.device)
        vectors = x[members]
        k, rows = min(cap, count - 1), max(1, block_cells // count)
        for begin in range(0, count, rows):
            block = torch.arange(begin, min(begin + rows, count), device=x.device)
            similarity = vectors[block] @ vectors.T
            similarity[torch.arange(len(block), device=x.device), block] = -torch.inf      # not the paper itself
            value, index = torch.topk(similarity, k, dim=1)
            targets.append(members[block].repeat_interleave(k).cpu().numpy())
            neighbours.append(members[index].reshape(-1).cpu().numpy())
            values.append(value.reshape(-1).cpu().numpy())
    if not targets:
        return torch.empty((2, 0), dtype=torch.long), {"edges": 0, "papers_with_neighbours": 0, "mean_cosine": None}
    target, neighbour, value = np.concatenate(targets), np.concatenate(neighbours), np.concatenate(values)
    # a neighbour reached through several entities is kept once; then the ``cap`` nearest of every paper
    _, first = np.unique(target.astype(np.int64) * n + neighbour, return_index=True)
    target, neighbour, value = target[first], neighbour[first], value[first]
    order = np.lexsort((neighbour, -value, target))
    target, neighbour, value = target[order], neighbour[order], value[order]
    starts = np.flatnonzero(np.diff(target, prepend=-1))
    rank = np.arange(len(target)) - np.repeat(starts, np.diff(np.append(starts, len(target))))
    kept = rank < cap
    stats = {"edges": int(kept.sum()), "papers_with_neighbours": len(starts), "mean_cosine": float(value[kept].mean())}
    return torch.from_numpy(np.stack([neighbour[kept], target[kept]]).astype(np.int64)), stats


def mean_cosine(index: torch.Tensor, x: torch.Tensor, block: int = 2**20) -> float | None:
    """Mean cosine similarity between the two ends of the edges ``index`` (``x``: L2-normalized rows)."""
    if index.shape[1] == 0:
        return None
    total = 0.0
    for begin in range(0, index.shape[1], block):
        src, dst = index[:, begin:begin + block].to(x.device)
        total += float((x[src] * x[dst]).sum())
    return total / index.shape[1]


def build_nearest_metapaths(store: dict, random: dict[str, dict[str, torch.Tensor]], x: torch.Tensor, cap: int,
                            names: list[str], block_cells: int = 2**28) -> tuple[dict[str, dict], dict]:
    """For every view: the metapaths of ``random`` (phase 5), those of ``names`` replaced by their nearest-neighbour
    version; and, per view and metapath, the sizes and the mean similarity of the neighbours before and after."""
    level = store["paper_level"].numpy()
    out: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    for view, paths in random.items():
        visible = level <= LEVELS[view]
        out[view], summary[view] = dict(paths), {}
        for name in names:
            papers, entities = store["edges"][METAPATHS[name]]["index"].numpy()
            out[view][name], stats = nearest_metapath(papers, entities, visible, x, cap, block_cells)
            summary[view][name] = {**stats, "edges_random": int(paths[name].shape[1]),
                                   "mean_cosine_random": mean_cosine(paths[name], x)}
            logger.info("vue %s, %s : %d arêtes vers les voisins les plus proches (cosinus moyen %.3f, contre %.3f au hasard)",
                        view, METAPATH_FR[name], stats["edges"], stats["mean_cosine"] or 0.0,
                        summary[view][name]["mean_cosine_random"] or 0.0)
    return out, summary


def distinct_pairs(papers: np.ndarray, entities: np.ndarray, visible: np.ndarray) -> int:
    """Exact number of distinct directed P-X-P pairs (affordable for authors only)."""
    keep = visible[papers]
    incidence = sparse.csr_matrix((np.ones(int(keep.sum()), dtype=np.int32), (papers[keep], entities[keep])),
                                  shape=(len(visible), int(entities.max()) + 1))
    product = incidence @ incidence.T
    return int(product.nnz - (product.diagonal() > 0).sum())


def build_metapaths(store: dict, cap: int, seed: int) -> tuple[dict[str, dict], dict]:
    """Capped metapath neighbours for every view, and their sizes before and after the cap."""
    level = store["paper_level"].numpy()
    metapaths: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    for view_index, view in enumerate(VIEWS):
        visible = level <= view_index
        metapaths[view], summary[view] = {}, {}
        for path_index, (name, relation) in enumerate(METAPATHS.items()):
            papers, entities = store["edges"][relation]["index"].numpy()
            rng = np.random.default_rng([seed, view_index, path_index])
            metapaths[view][name], stats = sample_metapath(papers, entities, visible, cap, rng)
            if name == "pap":
                stats["distinct_pairs_uncapped"] = distinct_pairs(papers, entities, visible)
            elif name == "psp":   # a paper has one source: every path is a distinct pair
                stats["distinct_pairs_uncapped"] = stats["paths_uncapped"]
            summary[view][name] = stats
            logger.info("vue %s, %s : %d chemins sans plafond, %d arêtes après plafond", view, METAPATH_FR[name],
                        stats["paths_uncapped"], stats["edges_capped"])
    return metapaths, summary


# ====================================================================== views
def visible_edges(store: dict, name: str, view: str) -> torch.Tensor:
    edge = store["edges"][name]
    return edge["index"][:, edge["level"] <= LEVELS[view]]


def add_relation(data: HeteroData, name: str, index: torch.Tensor) -> None:
    src, relation, dst, inverse = RELATIONS[name]
    data[src, relation, dst].edge_index = index
    data[dst, inverse, src].edge_index = index.flip(0)


def paper_graph(store: dict, view: str, x: torch.Tensor | None = None) -> HeteroData:
    """Papers only, with ``cites`` and its inverse as two relations (so a loader can treat them differently)."""
    data = HeteroData()
    data["paper"].num_nodes = store["num_nodes"]["paper"]
    if x is not None:
        data["paper"].x = x
    add_relation(data, "cites", visible_edges(store, "cites", view))
    return data


def message_passing_graph(store: dict, view: str, x: torch.Tensor | None = None) -> HeteroData:
    """The heterogeneous graph visible at a view; the supervised store is not part of it."""
    data = paper_graph(store, view, x)
    for kind, n in store["num_nodes"].items():
        data[kind].num_nodes = n
        for attr, values in store["node_attr"].get(kind, {}).items():
            data[kind][attr] = values
    for name in RELATIONS:
        if name != "cites":
            add_relation(data, name, visible_edges(store, name, view))
    return data


def metapath_graph(store: dict, metapaths: dict[str, torch.Tensor], view: str, x: torch.Tensor | None = None) -> HeteroData:
    """Papers linked by P-P (both directions, as two relations), P-A-P, P-S-P and P-T-P, for ``HANConv``."""
    data = paper_graph(store, view, x)
    for name, index in metapaths.items():
        data["paper", name, "paper"].edge_index = index
    return data


def homogeneous_graph(store: dict, view: str, x: torch.Tensor | None = None) -> Data:
    """Papers and citations with the inverse edges; ``edge_attr`` gives the direction: [cites, is cited by]."""
    return to_directed_homogeneous(paper_graph(store, view, x))


def to_directed_homogeneous(data: HeteroData) -> Data:
    """A paper-only graph (or mini-batch) as a homogeneous one, the direction kept as a one-hot edge attribute."""
    forward, backward = data[CITES].edge_index, data[CITED_BY].edge_index
    direction = torch.cat([torch.zeros(forward.shape[1], dtype=torch.long, device=forward.device),
                           torch.ones(backward.shape[1], dtype=torch.long, device=forward.device)])
    out = Data(edge_index=torch.cat([forward, backward], dim=1),
               edge_attr=torch.nn.functional.one_hot(direction, 2).float(), num_nodes=data["paper"].num_nodes)
    if "x" in data["paper"]:
        out.x = data["paper"].x
    return out


def supervised_edges(store: dict, split: str) -> dict[str, torch.Tensor]:
    """The edges to classify of a split: endpoints, label, type, category, normalized features, row numbers.

    ``in_main_set`` tells which ones are supervised and evaluated: a model trains on the main set of the
    train split and is evaluated on the main set of val and test, but still scores every edge.
    """
    sup = store["supervised"]
    rows = torch.nonzero(sup["split"] == LEVELS[split]).squeeze(1)
    return {"rows": rows, "index": sup["index"][:, rows], "label": sup["label"][rows].float(),
            "neg_type": sup["neg_type"][rows], "category": sup["category"][rows], "attr": sup["attr"][rows],
            "in_main_set": sup["in_main_set"][rows]}


# ====================================================================== files
def load_store(directory: Path) -> dict:
    return torch.load(directory / "graph.pt", weights_only=True)


def metapaths_file(directory: Path, view: str, kind: str = "random") -> Path:
    """``kind="nearest"``: the neighbours chosen by embedding similarity (``build_nearest_metapaths``)."""
    return directory / (f"metapaths_{view}.pt" if kind == "random" else f"metapaths_{kind}_{view}.pt")


def load_metapaths(directory: Path, view: str, kind: str = "random") -> dict[str, torch.Tensor]:
    return torch.load(metapaths_file(directory, view, kind), weights_only=True)


def paper_features(embeddings: Path, store: dict, directory: Path) -> torch.Tensor:
    """SPECTER2 embeddings in memory, in the order of the paper nodes."""
    ids, vectors = load_embeddings(embeddings)
    if not np.array_equal(ids, np.load(directory / "node_ids.npz")["paper"]):
        raise SystemExit("l'ordre des embeddings ne correspond pas aux nœuds du graphe")
    return torch.from_numpy(np.ascontiguousarray(vectors))


def degree_stats(store: dict) -> dict[str, Any]:
    """Outgoing references and incoming citations per paper in the full view."""
    n = store["num_nodes"]["paper"]
    src, dst = store["edges"]["cites"]["index"]
    out, incoming = torch.bincount(src, minlength=n), torch.bincount(dst, minlength=n)
    citing = torch.unique(store["supervised"]["index"][0])
    q = lambda t, f: float(torch.quantile(t.float(), f))
    return {"max_outgoing_references": int(out.max()), "max_outgoing_references_corpus": int(out[citing].max()),
            "median_outgoing_references_corpus": q(out[citing], 0.5), "max_incoming_citations": int(incoming.max()),
            "median_incoming_citations": q(incoming[incoming > 0], 0.5)}


def build_graph(tables: Path, labels: Path, features: Path, out_dir: Path, cfg: dict, labels_cfg: dict) -> dict:
    """Build and save the store and the capped metapaths; returns the summary."""
    store, ids = build_store(tables, labels, features, labels_cfg)
    metapaths, metapath_summary = build_metapaths(store, cfg["metapath_cap"], cfg["seed"])
    summary = {
        "nodes": store["num_nodes"],
        "edges": {name: {view: int((edge["level"] <= level).sum()) for view, level in LEVELS.items()}
                  for name, edge in store["edges"].items()},
        "main_set": {view: int(((store["supervised"]["split"] == level) & store["supervised"]["in_main_set"]).sum())
                     for view, level in LEVELS.items()},
        "supervised": {view: {"edges": int((store["supervised"]["split"] == level).sum()),
                              "positives": int(((store["supervised"]["split"] == level)
                                                & (store["supervised"]["label"] == 1)).sum())}
                       for view, level in LEVELS.items()},
        "papers_visible": {view: int((store["paper_level"] <= level).sum()) for view, level in LEVELS.items()},
        "metapath_cap": cfg["metapath_cap"], "seed": cfg["seed"], "metapaths": metapath_summary,
        "degrees": degree_stats(store), "n_features": len(FEATURES_11),
    }
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    torch.save(store, tmp / "graph.pt")
    np.savez(tmp / "node_ids.npz", **ids)
    for view, paths in metapaths.items():
        torch.save(paths, tmp / f"metapaths_{view}.pt")
    write_json_atomic(tmp / "graph_summary.json", summary)
    if (out_dir / "trial.json").exists():   # the GPU trial does not depend on the rebuild: keep its results
        shutil.copy2(out_dir / "trial.json", tmp / "trial.json")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg_all = load_config()
    cfg, feat = cfg_all["graph"], cfg_all["features"]
    out_dir = (ROOT / cfg["out_dir"]).resolve()
    if (ROOT / "data" / "processed").resolve() not in out_dir.parents:
        raise SystemExit("graph.out_dir doit être un sous-dossier de data/processed (il est remplacé à chaque run)")
    summary = build_graph(ROOT / feat["tables_dir"], ROOT / feat["labels_dir"], ROOT / feat["out_dir"], out_dir, cfg,
                          cfg_all["labels"])
    print("nœuds :", summary["nodes"])
    for name, counts in summary["edges"].items():
        print(f"{name:20s}", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
