"""Fitness of a configuration of the genetic algorithm: a shortened training of the HAN, validation only.

A configuration (``ga.genome``) becomes a variant of the HAN (``models.han.Variant``): the relations it reads, the
metapath neighbours cut from the files of the view, the citing papers sampled at the first hop, self-loops or not.
The fitness is the main metric on the validation split of the main set, averaged over the seeds asked for; the test split is never
loaded (the evaluator refuses a bundle that holds it).

Every training is written to ``ga/evaluations.jsonl`` (one line per configuration and seed) and never run twice
under the same protocol, whichever method asks for it (enumeration, genetic algorithm, random search, finalists).

The first lines of that file were written when the self-loops were a setting of the protocol, always off, and not a
gene: ``read_records`` reads them as the same configurations without self-loops. The file itself is never rewritten.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from citation_relevance.data.extract import read_jsonl
from citation_relevance.ga.genome import LOOPS, MODED, config_key
from citation_relevance.models import han
from citation_relevance.models.gat import GraphData, train

logger = logging.getLogger("ga")

KEPT = ("val_main_metric", "best_epoch", "epochs_run", "history", "seconds", "epoch_seconds", "batches_per_epoch",
        "train_edges", "nodes_per_batch", "message_edges_per_batch", "peak_gpu_mib")


def variant_of(config: dict[str, Any], name: str) -> han.Variant:
    """The variant of the HAN a configuration describes; ``name`` identifies its graph in the cache of the bundle."""
    reads = {"references": bool(config["references"]), "cited_by": config["cited_by"] is not None,
             "pap": config["pap"] is not None, **{metapath: config[metapath] is not None for metapath in MODED}}
    relations = tuple(relation for relation in han.RELATIONS if reads[han.RELATION_KEYS[relation]])
    metapaths = ([("pap", "random", config["pap"])] if reads["pap"] else []) \
        + [(metapath, *config[metapath]) for metapath in MODED if reads[metapath]]
    return han.Variant(relations, self_loops=config[LOOPS], graph=name, metapaths=tuple(metapaths), citers=config["cited_by"])


def release(bundle: GraphData, name: str) -> None:
    """Forget the graphs built for a configuration (one per view)."""
    for key in [key for key in bundle.cache if isinstance(key, tuple) and len(key) == 3 and key[0] == han.FAMILY and key[2] == name]:
        del bundle.cache[key]


def train_config(bundle: GraphData, device: torch.device, config: dict[str, Any], protocol: dict[str, Any], seed: int) -> dict:
    """One shortened training of a configuration; nothing is scored after it and nothing is saved."""
    name = f"ga:{config_key(config)}"
    han.VARIANTS[name] = variant_of(config, name)
    start = time.time()
    try:
        _, info, _ = train(protocol["hyperparameters"], protocol["hops"], seed, bundle, device, protocol["max_epochs"],
                           protocol["patience"], protocol["batch_size"], eval_splits=(), extra=name,
                           train_fraction=protocol["train_fraction"], conv=han.FAMILY)
    finally:
        del han.VARIANTS[name]
    return {**{key: info[key] for key in KEPT}, "wall_seconds": round(time.time() - start, 1)}


def legacy(record: dict) -> bool:
    """Whether a line of the cache dates from before the self-loops gene (they were a field of the protocol)."""
    return LOOPS in record["protocol"]


def read_records(path: Path, protocol: dict[str, Any]) -> list[dict]:
    """Lines of the cache made under ``protocol``. A line from before the self-loops gene is the same configuration
    without self-loops; such a line with self-loops would be another model under the same key, and is left out."""
    out = []
    for record in read_jsonl(path):
        if legacy(record):
            if record["protocol"][LOOPS]:
                continue
            record = {**record, "protocol": {k: v for k, v in record["protocol"].items() if k != LOOPS},
                      "config": {**record["config"], LOOPS: False}, "first_run": True}
        if record["protocol"] == protocol:                      # another protocol is another experiment
            out.append(record)
    return out


class Evaluator:
    """Cached fitness. ``runner(config, seed)`` does one training and returns what ``train_config`` returns."""

    def __init__(self, path: Path, protocol: dict[str, Any], runner: Any, after: Any = None) -> None:
        self.path, self.protocol, self.runner, self.after = path, protocol, runner, after
        self.records: dict[tuple[str, int], dict] = {}
        self.trained = 0                                        # trainings really run by this evaluator
        for record in read_records(path, protocol):
            if record["key"] != config_key(record["config"]):
                raise ValueError(f"cache : la clé {record['key']} ne correspond pas à sa configuration")
            self.records[(record["key"], record["seed"])] = record

    def run(self, config: dict[str, Any], seed: int) -> dict:
        key = config_key(config)
        if (key, seed) not in self.records:
            record = {"key": key, "config": config, "seed": seed, "protocol": self.protocol, **self.runner(config, seed)}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.records[(key, seed)] = record
            self.trained += 1
            logger.info("%s graine %d : validation %.4f (%d époques, %.0f s)", key, seed, record["val_main_metric"],
                        record["epochs_run"], record["wall_seconds"])
        return self.records[(key, seed)]

    def evaluate(self, config: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
        """Fitness of a configuration on ``seeds``: the mean of the validation main metric."""
        runs = [self.run(config, seed) for seed in seeds]
        if self.after is not None:
            self.after(config)
        values = [run["val_main_metric"] for run in runs]
        return {"key": config_key(config), "config": config, "seeds": list(seeds), "values": values,
                "fitness": float(np.mean(values)), "std": float(np.std(values)),
                "message_edges_per_batch": float(np.mean([run["message_edges_per_batch"] for run in runs])),
                "epoch_seconds": float(np.mean([run["epoch_seconds"] for run in runs])),
                "peak_gpu_mib": float(max(run["peak_gpu_mib"] for run in runs)),
                "wall_seconds": float(sum(run["wall_seconds"] for run in runs))}


def protocol_of(cfg_all: dict, hp: dict) -> dict[str, Any]:
    """What defines an evaluation besides the configuration and the seed."""
    cfg = cfg_all["ga"]
    return {"hops": cfg["hops"], "train_fraction": cfg["train_fraction"], "max_epochs": cfg["max_epochs"],
            "patience": cfg["patience"], "batch_size": cfg_all[han.FAMILY]["batch_size"], "hyperparameters": hp}


def graph_evaluator(path: Path, protocol: dict[str, Any], bundle: GraphData, device: torch.device) -> Evaluator:
    """The evaluator of the real runs: trainings on ``bundle``, which must not hold the test split."""
    if "test" in bundle.eval_splits or "test" in bundle.data.sets:
        raise RuntimeError("l'algorithme génétique ne doit pas charger le test")
    return Evaluator(path, protocol, lambda config, seed: train_config(bundle, device, config, protocol, seed),
                     after=lambda config: release(bundle, f"ga:{config_key(config)}"))
