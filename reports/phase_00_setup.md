# Phase 0 — squelette et environnement

Rapport généré par `scripts/check_env.py` le 2026-11-29.

## Fait

- Arborescence, `pyproject.toml` + `uv.lock`, `configs/config.yaml`, `CLAUDE.md`, tests.
- Aucune logique métier : pas de collecte, de variables, de graphe ni de modèle.

## Matériel

- Python 3.11.16, Linux 5.15.0-203-generic
- Périphérique retenu (`device: auto`) : **cuda**
- GPU : NVIDIA RTX A4500 (CUDA 13.0), 19.6 Gio au total, **2.1 Gio libres** au moment du rapport
- Test GATConv : sortie (4, 8) sur `cuda:0`
- Disque : 35 Gio libres sur 1404

## Paquets

| Paquet | Version |
|---|---|
| torch | 2.14.1+cu130 |
| torch-geometric | 2.8.1 |
| sentence-transformers | 6.3.0 |
| pyalex | 0.21 |
| pandas | 3.1.1 |
| pyarrow | 26.0.1 |
| scikit-learn | 1.9.1 |
| deap | 1.4.4 |
| optuna | 5.1.0 |
| matplotlib | 3.11.2 |
| numpy | 2.4.6 |

## Configuration

- Sous-domaine : Artificial Intelligence (`subfields/1702`, à vérifier contre l'API en phase 1)
- Années : 2017-2026 ; taille pilote : 20000 articles
- Graines : [0, 1, 2, 3, 4]
- Clés OpenAlex trouvées dans `.env` : 3 sur 3 (valeurs jamais affichées ; bascule sur la suivante dès qu'une clé est épuisée)
- Données réutilisées (lecture seule) : `~/chromasem/impactgnn/data/raw/full` — présent, 15 fichiers parquet

## Points d'attention

- Seulement 2.1 Gio de VRAM libres sur 19.6 : un autre processus occupe le GPU ; à libérer avant d'entraîner GAT/HAN.
- Les données existantes ne couvrent pas la cible (866 articles citants en AI, presque rien après 2022) : complément OpenAlex à estimer en phase 1, avant tout téléchargement.

## À trancher en phase 1

- Définition des étiquettes « référence non pertinente ».
- Stratégie et ratios de split train/val/test.
