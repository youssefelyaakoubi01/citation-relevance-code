"""MLP edge classifiers without a graph.

Variants (``VARIANTS``):

* ``mlp_features_10`` / ``_11``    the ten or eleven edge features;
* ``mlp_embeddings_10`` / ``_11``  for the citing paper a and the cited paper c: [a, c, |a - c|, a * c]
  on their SPECTER2 embeddings, plus the edge features;
* ``mlp_embeddings_6``            control of phase 11: the same model without the five counts computed on the
  citation graph (the four structural features and ``cited_in_degree``); it reads the text and metadata features;
* ``mlp_cited_only``              the cited paper alone: its embedding, citation percentile, publication
  year and ``cited_in_degree``; nothing from the citing article (a floor for every table);
* ``mlp_citing_only``             the embedding of the citing article alone (must stay close to chance).

The target is "irrelevant reference". A model is trained on the train edges of the main set and
stops early on the main metric of the validation edges of the main set; it scores every edge. ``search`` runs the announced Optuna budget on the validation split, without the test;
``train`` runs the final models on the seeds of the configuration and saves their scores; ``train --only <variant>``
trains that variant alone and leaves the files of the others as they are.
Embeddings are L2-normalized (no learned statistic).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch

from citation_relevance.features.edge_features import METADATA, TEXT
from citation_relevance.features.embeddings import load_embeddings
from citation_relevance.models.common import ModelData, cited_years, load_model_data, save_model_scores
from citation_relevance.utils.config import ROOT, load_config
from citation_relevance.utils.device import prepare_gpu
from citation_relevance.utils.seed import set_seed

logger = logging.getLogger("mlp")

VARIANTS: dict[str, dict[str, Any]] = {
    "mlp_features_10": {"inputs": "features", "n_features": 10, "search": "mlp_features_10"},
    "mlp_features_11": {"inputs": "features", "n_features": 11, "search": "mlp_features_10"},
    "mlp_embeddings_10": {"inputs": "pair", "n_features": 10, "search": "mlp_embeddings_10"},
    "mlp_embeddings_11": {"inputs": "pair", "n_features": 11, "search": "mlp_embeddings_10"},
    # control of phase 11 (after the cold review): no count computed on the citation graph
    "mlp_embeddings_6": {"inputs": "pair", "columns": [*TEXT, *METADATA], "search": "mlp_embeddings_10"},
    "mlp_cited_only": {"inputs": "cited", "search": "mlp_embeddings_10"},
    "mlp_citing_only": {"inputs": "citing", "search": "mlp_embeddings_10"},
}
SEARCHED = ("mlp_features_10", "mlp_embeddings_10")
CITED_FEATURES = ["cited_citation_percentile", "cited_in_degree"]     # plus the publication year of the cited paper


class Inputs:
    """Builds the input of a variant for a batch of supervised edges, on the training device."""

    def __init__(self, variant: str, data: ModelData, device: torch.device, embeddings: torch.Tensor | None = None,
                 cited_year: np.ndarray | None = None) -> None:
        spec = VARIANTS[variant]
        self.kind = spec["inputs"]
        self.index = torch.as_tensor(data.index, device=device)
        self.embeddings = embeddings
        features = torch.as_tensor(data.x, device=device)
        if "columns" in spec:                             # named features, wherever they are
            self.features = features[:, data.columns(spec["columns"])]
        elif self.kind in ("features", "pair"):
            self.features = features[:, :spec["n_features"]]
        elif self.kind == "cited":
            year = torch.as_tensor(cited_year, device=device).unsqueeze(1)
            self.features = torch.cat([features[:, data.columns(CITED_FEATURES)], year], dim=1)
        else:
            self.features = features[:, :0]
        dim = 0 if embeddings is None else embeddings.shape[1]
        self.dim = self.features.shape[1] + {"features": 0, "pair": 4 * dim, "cited": dim, "citing": dim}[self.kind]

    def __call__(self, edges: torch.Tensor) -> torch.Tensor:
        if self.kind == "features":
            return self.features[edges]
        citing, cited = self.embeddings[self.index[0, edges]], self.embeddings[self.index[1, edges]]
        if self.kind == "pair":
            return torch.cat([citing, cited, (citing - cited).abs(), citing * cited, self.features[edges]], dim=1)
        if self.kind == "cited":
            return torch.cat([cited, self.features[edges]], dim=1)
        return citing


class MLP(torch.nn.Module):
    def __init__(self, in_dim: int, layers: int, width: int, dropout: float) -> None:
        super().__init__()
        blocks: list[torch.nn.Module] = []
        for i in range(layers):
            blocks += [torch.nn.Linear(in_dim if i == 0 else width, width), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        self.net = torch.nn.Sequential(*blocks, torch.nn.Linear(width if layers else in_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


@torch.no_grad()
def predict(model: MLP, inputs: Inputs, rows: np.ndarray, device: torch.device, batch_size: int = 16384) -> np.ndarray:
    """Probability that each edge is an irrelevant reference."""
    model.eval()
    edges = torch.as_tensor(rows, device=device)
    return torch.cat([torch.sigmoid(model(inputs(edges[i:i + batch_size]))) for i in range(0, len(edges), batch_size)]).cpu().numpy()


def train(variant: str, hp: dict, seed: int, data: ModelData, inputs: Inputs, device: torch.device, max_epochs: int,
          patience: int, eval_splits: tuple[str, ...] = ("val",)) -> tuple[dict[str, np.ndarray], dict]:
    """Train one model on the train edges of the main set; early stopping on the main metric of the validation
    edges of the main set.

    Returns the scores of ``eval_splits`` from the best epoch, and what happened (best epoch, history).
    """
    set_seed(seed)
    model = MLP(inputs.dim, hp["layers"], hp["width"], hp["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    generator = torch.Generator(device=device).manual_seed(seed)
    train_rows = torch.as_tensor(data.fit_rows, device=device)
    target = torch.as_tensor(data.y, device=device)
    best, best_state, best_epoch, history = -1.0, None, 0, []
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = train_rows[torch.randperm(len(train_rows), generator=generator, device=device)]
        for i in range(0, len(order), hp["batch_size"]):
            edges = order[i:i + hp["batch_size"]]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(inputs(edges)), target[edges])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        value = data.selection_metric(predict(model, inputs, data.rows["val"], device))
        history.append(round(value, 5))
        if value > best:
            best, best_epoch, best_state = value, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    scores = {split: predict(model, inputs, data.rows[split], device) for split in eval_splits}
    return scores, {"val_main_metric": best, "best_epoch": best_epoch, "epochs_run": len(history), "history": history,
                    "seconds": round(time.time() - start, 1)}


def load_inputs(variants: list[str], cfg_all: dict, data: ModelData, device: torch.device) -> dict[str, Inputs]:
    """Inputs of the given variants; the embeddings are loaded once, L2-normalized, and kept on the device."""
    embeddings, years = None, None
    if any(VARIANTS[v]["inputs"] != "features" for v in variants):
        _, vectors = load_embeddings(ROOT / cfg_all["features"]["embeddings_dir"])
        embeddings = torch.nn.functional.normalize(torch.from_numpy(np.ascontiguousarray(vectors)).to(device), dim=1)
    if any(VARIANTS[v]["inputs"] == "cited" for v in variants):
        years = cited_years(ROOT / cfg_all["features"]["tables_dir"], data)
    return {v: Inputs(v, data, device, embeddings, years) for v in variants}


def suggest(trial: optuna.Trial, space: dict) -> dict:
    return {"layers": trial.suggest_int("layers", *space["layers"]),
            "width": trial.suggest_categorical("width", space["width"]),
            "dropout": trial.suggest_categorical("dropout", space["dropout"]),
            "lr": trial.suggest_float("lr", *space["lr"], log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", space["weight_decay"]),
            "batch_size": trial.suggest_categorical("batch_size", space["batch_size"])}


def search(variant: str, cfg: dict, data: ModelData, inputs: Inputs, device: torch.device, seed: int) -> dict:
    """Hyper-parameter search within the announced budget, on the validation split only."""
    assert "test" not in data.sets, "the search must not see the test split"
    budget = cfg["search"]
    records = []

    def objective(trial: optuna.Trial) -> float:
        hp = suggest(trial, budget["space"])
        _, info = train(variant, hp, seed, data, inputs, device, budget["max_epochs"], budget["patience"])
        records.append({"params": hp, **{k: info[k] for k in ("val_main_metric", "best_epoch", "epochs_run", "seconds")}})
        logger.info("%s essai %d : %.4f (%d époques, %.0f s) %s", variant, len(records), info["val_main_metric"],
                    info["epochs_run"], info["seconds"], hp)
        return info["val_main_metric"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=budget["sampler_seed"]))
    start = time.time()
    study.optimize(objective, n_trials=budget["n_trials"], timeout=budget["timeout_seconds"])
    return {"variant": variant, "best_params": study.best_params, "best_val_main_metric": study.best_value,
            "trials_run": len(records), "trials_budget": budget["n_trials"], "timeout_seconds": budget["timeout_seconds"],
            "seconds": round(time.time() - start, 1), "training_seed": seed, "trials": records}


def search_file(cfg_all: dict, variant: str) -> Path:
    return ROOT / cfg_all["evaluation"]["scores_dir"] / "search" / f"{variant}.json"


def run_search(cfg_all: dict) -> None:
    cfg = cfg_all["mlp"]
    prepare_gpu(cfg_all["graph"]["loader"]["gpu_memory_cap_gib"], "Recherche d'hyperparamètres des MLP")
    device = torch.device("cuda")
    data = load_model_data(cfg_all, eval_splits=("val",))             # no test split during the search
    inputs = load_inputs(list(SEARCHED), cfg_all, data, device)
    for variant in SEARCHED:
        result = search(variant, cfg, data, inputs[variant], device, cfg_all["seeds"][0])
        path = search_file(cfg_all, variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        logger.info("%s : %d essais en %.0f s, meilleur %.4f avec %s", variant, result["trials_run"], result["seconds"],
                    result["best_val_main_metric"], result["best_params"])


def run_training(cfg_all: dict, only: str | None = None) -> None:
    """Train every variant on the seeds of the configuration, or ``only`` one (the files of the others are kept)."""
    cfg = cfg_all["mlp"]
    prepare_gpu(cfg_all["graph"]["loader"]["gpu_memory_cap_gib"], "Entraînement des MLP")
    device = torch.device("cuda")
    data = load_model_data(cfg_all)
    variants = {only: VARIANTS[only]} if only else VARIANTS
    inputs = load_inputs(list(variants), cfg_all, data, device)
    for variant, spec in variants.items():
        found = json.loads(search_file(cfg_all, spec["search"]).read_text(encoding="utf-8"))
        hp = found["best_params"]
        scores, runs = {}, {}
        for seed in cfg_all["seeds"]:
            scores[seed], info = train(variant, hp, seed, data, inputs[variant], device, cfg["max_epochs"], cfg["patience"],
                                       eval_splits=("val", "test"))
            runs[str(seed)] = info
            logger.info("%s graine %d : validation %.4f à l'époque %d (%.0f s)", variant, seed, info["val_main_metric"],
                        info["best_epoch"], info["seconds"])
        save_model_scores(cfg_all, variant, scores, data, {
            "inputs": spec["inputs"], "n_inputs": inputs[variant].dim, "hyperparameters": hp,
            "hyperparameters_from": spec["search"], "configurations_tried": found["trials_run"] if variant in SEARCHED else 0,
            "search_seconds": found["seconds"] if variant in SEARCHED else 0.0, "runs": runs,
            "seconds": round(sum(r["seconds"] for r in runs.values()), 1)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["search", "train"])
    parser.add_argument("--only", choices=list(VARIANTS), default=None, help="train this variant alone")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.step == "search":
        run_search(load_config())
    else:
        run_training(load_config(), args.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
