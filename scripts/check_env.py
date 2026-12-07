"""Phase 0 report: hardware, package versions, configuration -> reports/phase_00_setup.md."""

from __future__ import annotations

import platform
import shutil
from datetime import date
from importlib.metadata import version

import torch
from torch_geometric.nn import GATConv

from citation_relevance.utils.config import ROOT, existing_data_dir, load_config, load_openalex_keys
from citation_relevance.utils.device import get_device, gpu_info
from citation_relevance.utils.seed import set_seed

PACKAGES = ["torch", "torch-geometric", "sentence-transformers", "pyalex", "pandas", "pyarrow",
            "scikit-learn", "deap", "optuna", "matplotlib", "numpy"]


def smoke_test(device: torch.device) -> str:
    """One GAT layer on a 4-node graph, on the chosen device."""
    set_seed(0)
    x = torch.randn(4, 8, device=device)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], device=device)
    out = GATConv(8, 4, heads=2).to(device)(x, edge_index)
    return f"sortie {tuple(out.shape)} sur `{out.device}`"


def main() -> None:
    cfg = load_config()
    device = get_device(cfg["device"])
    gpu = gpu_info()
    oa = cfg["openalex"]
    raw = existing_data_dir(cfg)
    disk = shutil.disk_usage(ROOT)

    lines = [
        "# Phase 0 — squelette et environnement",
        "",
        f"Rapport généré par `scripts/check_env.py` le {date.today().isoformat()}.",
        "",
        "## Fait",
        "",
        "- Arborescence, `pyproject.toml` + `uv.lock`, `configs/config.yaml`, `CLAUDE.md`, tests.",
        "- Aucune logique métier : pas de collecte, de variables, de graphe ni de modèle.",
        "",
        "## Matériel",
        "",
        f"- Python {platform.python_version()}, {platform.system()} {platform.release()}",
        f"- Périphérique retenu (`device: {cfg['device']}`) : **{device}**",
    ]
    if gpu["available"]:
        lines.append(
            f"- GPU : {gpu['name']} (CUDA {gpu['cuda_build']}), {gpu['total_gib']} Gio au total, "
            f"**{gpu['free_gib']} Gio libres** au moment du rapport"
        )
    else:
        lines += ["- GPU : aucun détecté, repli sur le CPU"]
    lines += [
        f"- Test GATConv : {smoke_test(device)}",
        f"- Disque : {disk.free / 2**30:.0f} Gio libres sur {disk.total / 2**30:.0f}",
        "",
        "## Paquets",
        "",
        "| Paquet | Version |",
        "|---|---|",
        *[f"| {p} | {version(p)} |" for p in PACKAGES],
        "",
        "## Configuration",
        "",
        f"- Sous-domaine : {oa['subfield']['name']} (`{oa['subfield']['id']}`, à vérifier contre l'API en phase 1)",
        f"- Années : {oa['year_start']}-{oa['year_end']} ; taille pilote : {oa['pilot_size']} articles",
        f"- Graines : {cfg['seeds']}",
        (f"- Clés OpenAlex trouvées dans `.env` : {len(load_openalex_keys(cfg))} sur {len(oa['api_key_envs'])} "
         "(valeurs jamais affichées ; bascule sur la suivante dès qu'une clé est épuisée)"),
        f"- Données réutilisées (lecture seule) : `{cfg['existing_data']['root']}/{cfg['existing_data']['raw']}` — "
        + (f"présent, {len(list(raw.glob('*.parquet')))} fichiers parquet" if raw.is_dir() else "**absent**"),
        "",
        "## Points d'attention",
        "",
    ]
    if gpu["available"] and gpu["free_gib"] < 0.5 * gpu["total_gib"]:
        lines.append(f"- Seulement {gpu['free_gib']} Gio de VRAM libres sur {gpu['total_gib']} : "
                     "un autre processus occupe le GPU ; à libérer avant d'entraîner GAT/HAN.")
    lines += [
        ("- Les données existantes ne couvrent pas la cible (866 articles citants en AI, presque rien "
         "après 2022) : complément OpenAlex à estimer en phase 1, avant tout téléchargement."),
        "",
        "## À trancher en phase 1",
        "",
        "- Définition des étiquettes « référence non pertinente ».",
        "- Stratégie et ratios de split train/val/test.",
        "",
    ]
    out = ROOT / cfg["paths"]["reports"] / "phase_00_setup.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"device={device} gpu={gpu}")
    print(f"report -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
