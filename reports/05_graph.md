# Phase 5 — graphes PyTorch Geometric

Rapport généré par `citation_relevance.graph.report` le 2026-11-29 05:17:12 UTC, à partir de `data/processed/pilot_graph/`.

## Ce qui est construit

- **Graphe hétérogène** (`message_passing_graph`) : nœuds `paper` (embeddings SPECTER2, 768 dimensions), `author`, `source`, `topic`, `institution` ; arêtes `cites`, `written_by`, `published_in`, `has_topic`, et les arêtes binaires article-institution et auteur-institution dérivées de `affiliated_with` ; chaque relation a son inverse.
- **Graphe de méta-chemins** (`metapath_graph`, pour HAN) : articles reliés par P-P (deux relations, une par sens), P-A-P, P-S-P et P-T-P.
- **Graphe homogène** (`homogeneous_graph`, pour GAT) : articles et citations, avec les arêtes inverses ; l'attribut d'arête à deux composantes donne le sens (« cite », « est cité par »), utilisable par `GATConv(edge_dim=2)`.
- **Arêtes supervisées** (`supervised_edges`) : label, split, type de négatif, catégorie thématique et les 11 caractéristiques normalisées de la phase 4, dans un magasin séparé qui ne sert jamais au passage de messages. Les mêmes arêtes figurent dans `cites` sans label.

## Visibilité : trois vues

On cache les labels de val et de test, pas les arêtes. Une arête `cites` est visible à partir du split de son article citant ; une arête de métadonnées, à partir du split de l'année de publication de son article (un article sans année n'est visible qu'au test) ; une paire auteur-institution, dès le premier article qui la porte. Les références mises de côté en phase 3 ne sont dans aucune vue.

| Vue | Articles visibles | Arêtes à classer du split | dont positives |
|---|---|---|---|
| train (train) | 392 387 | 416 351 | 353 398 |
| val (train + val) | 417 595 | 80 086 | 68 023 |
| test (tout) | 459 313 | 232 146 | 197 106 |

## Tailles

| Type de nœud | Nombre |
|---|---|
| paper (article) | 459 313 |
| author | 766 897 |
| source | 31 938 |
| topic | 4 203 |
| institution | 31 517 |

| Type d'arête (et son inverse) | Vue train | Vue train + val | Vue complète |
|---|---|---|---|
| `paper` –cites→ `paper` (`cited_by`) | 5 335 627 | 5 958 269 | 6 973 737 |
| `paper` –written_by→ `author` (`writes`) | 1 371 583 | 1 484 847 | 1 666 094 |
| `paper` –published_in→ `source` (`publishes`) | 380 463 | 405 501 | 445 046 |
| `paper` –has_topic→ `topic` (`topic_of`) | 1 175 691 | 1 251 213 | 1 376 250 |
| `paper` –affiliated_with→ `institution` (`hosts`) | 752 396 | 810 915 | 899 715 |
| `author` –affiliated_with→ `institution` (`employs`) | 879 345 | 948 290 | 1 057 139 |

Chaque nombre compte un sens ; avec les inverses, le graphe de passage de messages en contient le double.

## Méta-chemins : avant et après plafond

Plafond : **20 voisins par article** pour P-A-P, P-S-P et P-T-P, tirés au hasard avec la graine 0 parmi les articles visibles à la vue, sans lire aucun label. P-P n'est pas plafonné à la construction (c'est l'échantillonnage des mini-lots qui limite les citations entrantes).

| Méta-chemin | Vue | Chemins sans plafond | Paires distinctes sans plafond | Arêtes après plafond | Articles au plafond |
|---|---|---|---|---|---|
| P-P | train | 5 335 627 | 5 335 627 | non plafonné | – |
| P-P | train + val | 5 958 269 | 5 958 269 | non plafonné | – |
| P-P | tout | 6 973 737 | 6 973 737 | non plafonné | – |
| P-A-P | train | 12 951 540 | 10 928 876 | 4 121 432 | 137 947 (41,6 %) |
| P-A-P | train + val | 14 455 470 | 12 203 306 | 4 448 364 | 150 426 (42,4 %) |
| P-A-P | tout | 16 704 792 | 14 144 088 | 4 935 502 | 168 297 (43,2 %) |
| P-S-P | train | 410 017 518 | 410 017 518 | 6 472 196 | 294 351 (79,8 %) |
| P-S-P | train + val | 466 555 974 | 466 555 974 | 6 917 896 | 315 448 (80,2 %) |
| P-S-P | tout | 561 387 994 | 561 387 994 | 7 603 714 | 347 765 (80,6 %) |
| P-T-P | train | 5 611 001 768 | non calculé | 7 837 230 | 391 794 (100,0 %) |
| P-T-P | train + val | 6 526 768 998 | non calculé | 8 340 704 | 416 966 (100,0 %) |
| P-T-P | tout | 8 320 017 496 | non calculé | 9 174 378 | 458 659 (100,0 %) |

- Un chemin est un triplet article-entité-article ; deux articles qui partagent deux topics comptent pour deux chemins et une seule paire. Pour P-T-P, le nombre de paires distinctes n'est pas calculé (plusieurs milliards).
- Voisins par article sans plafond, vue complète (médiane / maximum) : P-A-P 18 / 1 741 ; P-S-P 171 / 12 700 ; P-T-P 13 898 / 84 528.

## Échantillonnage des voisins dans les mini-lots

- Références sortantes par article : au plus **727** dans le graphe observé (626 pour un article du corpus, médiane 31).
- Citations entrantes par travail : jusqu'à **18 051** (médiane 4 parmi les travaux cités).

| Sens / relation | 1er saut | 2e saut | 3e saut |
|---|---|---|---|
| références sortantes (relation `cited_by`) | toutes | 5 | 2 |
| citations entrantes (relation `cites`) | 10 | 5 | 2 |
| P-A-P, P-S-P, P-T-P | 20 | 5 | 2 |
| autres relations du graphe hétérogène | 10 | 5 | 2 |

Pour les deux extrémités d'une arête à classer, **toutes les références sortantes sont gardées** au premier saut : un article évalué voit sa liste de références entière, injections comprises. Seules les citations entrantes sont échantillonnées. Un modèle à *n* sauts utilise les *n* premières colonnes et une couche par saut.

## Mémoire et temps d'un mini-lot

Essai sur `cuda` (NVIDIA RTX A4500), plafond de **16 Gio** de mémoire GPU (19,4 Gio libres au démarrage). Avant de commencer, l'essai vérifie que le plafond est réellement libre et s'arrête avec un message clair sinon ; ensuite il s'interdit de le dépasser. Modèles d'essai de taille cachée 64, une couche par saut, non entraînés : quelques passes avant-arrière sur la vue train.

### Plus grande taille de lot qui passe, par profondeur

| Modèle d'essai | Plus grand lot | Nœuds par lot | Part des articles de la vue train | Pic alloué | Pic réservé | Lots par époque | Époque estimée |
|---|---|---|---|---|---|---|---|
| GAT, 1 saut | ≥ 16 384 | 263 594 | 66,6 % | 3,22 Gio | 6,00 Gio | 26 | 9 s |
| GAT, 2 sauts | ≥ 16 384 | 350 814 | 88,6 % | 11,32 Gio | 15,09 Gio | 26 | 21 s |
| GAT, 3 sauts | 8 192 | 344 844 | 87,1 % | 13,68 Gio | 14,60 Gio | 51 | 46 s |
| HAN, 1 saut | ≥ 16 384 | 368 400 | 93,0 % | 4,33 Gio | 5,04 Gio | 26 | 12 s |
| HAN, 2 sauts | ≥ 16 384 | 394 402 | 99,6 % | 10,59 Gio | 12,94 Gio | 26 | 44 s |
| HAN, 3 sauts | 8 192 | 394 199 | 99,6 % | 13,97 Gio | 15,14 Gio | 51 | 1,5 min |

- Tailles essayées, en doublant : 128, 256, 512, 1 024, 2 048, 4 096, 8 192, 16 384 ; la recherche s'arrête à la première qui dépasse le plafond. « ≥ » : la plus grande taille essayée passe encore.
- Époque estimée = lots par époque × (échantillonnage + passe avant-arrière), sur les 416 351 arêtes du train ; l'évaluation sur la validation n'est pas comptée.
- Les attributs restent en mémoire vive ; seul le mini-lot est copié sur le GPU. Les temps sont des moyennes sur quelques mini-lots, le premier exclu.
- La vue train contient 395 921 articles (publiés jusqu'à la fin du train, ou extrémité d'une citation visible au train). À deux sauts et plus, un mini-lot en couvre l'essentiel.

### Coût par profondeur à la taille de lot par défaut (2 048 arêtes)

| Modèle d'essai | Pic alloué | Nœuds par lot | Part des articles de la vue train | Époque estimée | Coût relatif à 1 saut |
|---|---|---|---|---|---|
| GAT, 1 saut | 0,95 Gio | 97 726 | 24,7 % | 28 s | × 1,0 |
| GAT, 2 sauts | 5,04 Gio | 248 771 | 62,8 % | 88 s | × 3,2 |
| GAT, 3 sauts | 9,17 Gio | 298 021 | 75,3 % | 2,3 min | × 5,1 |
| HAN, 1 saut | 2,12 Gio | 194 952 | 49,2 % | 53 s | × 1,0 |
| HAN, 2 sauts | 8,04 Gio | 387 759 | 97,9 % | 3,8 min | × 4,3 |
| HAN, 3 sauts | 12,21 Gio | 392 954 | 99,3 % | 5,5 min | × 6,3 |

- La taille de lot par défaut passe à toutes les profondeurs. La plus grande taille qui passe n'est pas la meilleure pour apprendre : elle ne laisse que quelques dizaines de mises à jour par époque.
- La profondeur se choisit sur la validation uniquement (règle des phases 7 et 8) ; ce tableau ne donne que le coût de chaque profondeur.

### Détail par taille de lot

| Modèle d'essai | Nœuds par lot | Pic alloué | Échantillonnage | Passe avant-arrière | Époque estimée |
|---|---|---|---|---|---|
| GAT, 1 saut, lot de 128 | 9 485 | 0,11 Gio | 15 ms | 9 ms | 79 s |
| GAT, 1 saut, lot de 256 | 18 045 | 0,19 Gio | 15 ms | 16 ms | 51 s |
| GAT, 1 saut, lot de 512 | 33 029 | 0,32 Gio | 28 ms | 27 ms | 45 s |
| GAT, 1 saut, lot de 1 024 | 58 798 | 0,56 Gio | 46 ms | 42 ms | 36 s |
| GAT, 1 saut, lot de 2 048 | 97 726 | 0,95 Gio | 72 ms | 64 ms | 28 s |
| GAT, 1 saut, lot de 4 096 | 149 977 | 1,53 Gio | 89 ms | 97 ms | 19 s |
| GAT, 1 saut, lot de 8 192 | 209 422 | 2,30 Gio | 129 ms | 147 ms | 14 s |
| GAT, 1 saut, lot de 16 384 | 263 594 | 3,22 Gio | 158 ms | 185 ms | 9 s |
| GAT, 2 sauts, lot de 128 | 52 341 | 0,79 Gio | 47 ms | 43 ms | 4,9 min |
| GAT, 2 sauts, lot de 256 | 87 785 | 1,33 Gio | 71 ms | 71 ms | 3,8 min |
| GAT, 2 sauts, lot de 512 | 135 319 | 2,14 Gio | 124 ms | 117 ms | 3,3 min |
| GAT, 2 sauts, lot de 1 024 | 192 548 | 3,38 Gio | 161 ms | 158 ms | 2,2 min |
| GAT, 2 sauts, lot de 2 048 | 248 771 | 5,04 Gio | 221 ms | 211 ms | 88 s |
| GAT, 2 sauts, lot de 4 096 | 295 497 | 7,07 Gio | 291 ms | 270 ms | 57 s |
| GAT, 2 sauts, lot de 8 192 | 329 147 | 9,27 Gio | 370 ms | 327 ms | 36 s |
| GAT, 2 sauts, lot de 16 384 | 350 814 | 11,32 Gio | 411 ms | 389 ms | 21 s |
| GAT, 3 sauts, lot de 128 | 117 670 | 2,39 Gio | 106 ms | 110 ms | 11,7 min |
| GAT, 3 sauts, lot de 256 | 167 832 | 3,58 Gio | 162 ms | 154 ms | 8,6 min |
| GAT, 3 sauts, lot de 512 | 217 557 | 5,10 Gio | 220 ms | 210 ms | 5,8 min |
| GAT, 3 sauts, lot de 1 024 | 262 500 | 7,03 Gio | 281 ms | 266 ms | 3,7 min |
| GAT, 3 sauts, lot de 2 048 | 298 021 | 9,17 Gio | 358 ms | 330 ms | 2,3 min |
| GAT, 3 sauts, lot de 4 096 | 324 890 | 11,45 Gio | 392 ms | 403 ms | 81 s |
| GAT, 3 sauts, lot de 8 192 | 344 844 | 13,68 Gio | 439 ms | 473 ms | 46 s |
| GAT, 3 sauts, lot de 16 384 | **dépasse le plafond** | – | – | – | – |
| HAN, 1 saut, lot de 128 | 20 804 | 0,25 Gio | 10 ms | 18 ms | 1,5 min |
| HAN, 1 saut, lot de 256 | 39 474 | 0,45 Gio | 33 ms | 33 ms | 1,8 min |
| HAN, 1 saut, lot de 512 | 72 160 | 0,80 Gio | 46 ms | 53 ms | 81 s |
| HAN, 1 saut, lot de 1 024 | 124 376 | 1,35 Gio | 72 ms | 105 ms | 72 s |
| HAN, 1 saut, lot de 2 048 | 194 952 | 2,12 Gio | 117 ms | 141 ms | 53 s |
| HAN, 1 saut, lot de 4 096 | 270 920 | 2,99 Gio | 137 ms | 187 ms | 33 s |
| HAN, 1 saut, lot de 8 192 | 332 221 | 3,75 Gio | 177 ms | 242 ms | 21 s |
| HAN, 1 saut, lot de 16 384 | 368 400 | 4,33 Gio | 211 ms | 266 ms | 12 s |
| HAN, 2 sauts, lot de 128 | 222 729 | 3,62 Gio | 186 ms | 203 ms | 21,1 min |
| HAN, 2 sauts, lot de 256 | 298 948 | 4,87 Gio | 264 ms | 270 ms | 14,5 min |
| HAN, 2 sauts, lot de 512 | 350 206 | 5,98 Gio | 383 ms | 321 ms | 9,6 min |
| HAN, 2 sauts, lot de 1 024 | 376 866 | 7,00 Gio | 546 ms | 368 ms | 6,2 min |
| HAN, 2 sauts, lot de 2 048 | 387 759 | 8,04 Gio | 714 ms | 408 ms | 3,8 min |
| HAN, 2 sauts, lot de 4 096 | 392 039 | 9,07 Gio | 915 ms | 449 ms | 2,3 min |
| HAN, 2 sauts, lot de 8 192 | 393 696 | 9,93 Gio | 1071 ms | 524 ms | 81 s |
| HAN, 2 sauts, lot de 16 384 | 394 402 | 10,59 Gio | 1142 ms | 539 ms | 44 s |
| HAN, 3 sauts, lot de 128 | 371 987 | 8,90 Gio | 616 ms | 457 ms | 58,2 min |
| HAN, 3 sauts, lot de 256 | 384 607 | 9,79 Gio | 766 ms | 497 ms | 34,2 min |
| HAN, 3 sauts, lot de 512 | 389 447 | 10,57 Gio | 877 ms | 529 ms | 19,1 min |
| HAN, 3 sauts, lot de 1 024 | 391 805 | 11,35 Gio | 937 ms | 550 ms | 10,1 min |
| HAN, 3 sauts, lot de 2 048 | 392 954 | 12,21 Gio | 1044 ms | 577 ms | 5,5 min |
| HAN, 3 sauts, lot de 4 096 | 393 678 | 13,13 Gio | 1242 ms | 632 ms | 3,2 min |
| HAN, 3 sauts, lot de 8 192 | 394 199 | 13,97 Gio | 1160 ms | 648 ms | 1,5 min |
| HAN, 3 sauts, lot de 16 384 | **dépasse le plafond** | – | – | – | – |

| Mémoire | Taille |
|---|---|
| Embeddings des articles en mémoire vive | 1,31 Gio |
| Structure du graphe en mémoire vive (`graph.pt`) | 0,24 Gio |
| Disque : `graph.pt` | 248 Mio |
| Disque : `graph_summary.json` | 0 Mio |
| Disque : `metapaths_test.pt` | 331 Mio |
| Disque : `metapaths_train.pt` | 281 Mio |
| Disque : `metapaths_val.pt` | 301 Mio |
| Disque : `node_ids.npz` | 54 Mio |
| Disque : `trial.json` | 0 Mio |
| Disque : embeddings (cache de la phase 4) | 1346 Mio |
