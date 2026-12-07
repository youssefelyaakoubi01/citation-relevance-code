# Phase 7 — GAT

Rapport généré par `citation_relevance.eval.report_gat` le 2026-11-29 19:05:25 UTC, à partir des scores de `data/processed/pilot_scores/`. Aucun modèle n'est réentraîné pour produire ce rapport.

## Alertes

- Aucune.

## Modèle et protocole

- **Encodeur** : embeddings SPECTER2 normalisés, projetés à la taille cachée ; une couche `GATConv` par saut sur le graphe homogène des citations, le sens de la citation en attribut d'arête (`edge_dim=2`), têtes concaténées, connexion résiduelle.
- **Classifieur d'arête** : MLP sur [h_citant, h_cité, |différence|, produit, onze caractéristiques].
- **Profondeur 0** : même code, même projection, même classifieur, aucune couche de passage de messages.
- **Visibilité** : passage de messages sur la vue du split (train, val, test). **Mini-lots** : toutes les références sortantes des deux extrémités, citations entrantes échantillonnées.
- **Ensemble principal** : supervision sur le train de l'ensemble principal, arrêt anticipé et sélection sur sa validation, métriques sur son test ; chaque modèle attribue un score à toutes les arêtes de val et de test.
- **Évaluation** : classe à détecter = référence non pertinente ; métrique principale = moyenne des trois AUC-PR ; bootstrap apparié sur les articles citants, 1000 tirages, intervalles à 95 %. Niveau du hasard : 0,148 (`facile` 0,147, `dur` 0,150, `tres_dur` 0,148).

## Résultats sur le test, ensemble principal

GAT retenu : **`gat_3`** (GAT, 3 sauts), 5 graines.

| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| **GAT, 3 sauts** | 5 | **0,749 ± 0,003** | [0,744 ; 0,755] | 0,870 ± 0,004 [0,865 ; 0,876] | 0,725 ± 0,005 [0,710 ; 0,738] | 0,654 ± 0,003 [0,644 ; 0,663] |
| MLP embeddings + 11 car. | 5 | **0,717 ± 0,002** | [0,711 ; 0,724] | 0,839 ± 0,001 [0,833 ; 0,846] | 0,696 ± 0,004 [0,682 ; 0,712] | 0,617 ± 0,001 [0,605 ; 0,627] |
| Gradient boosting, 11 car. (référence) | 5 | **0,666 ± 0,000** | [0,659 ; 0,674] | 0,812 ± 0,000 [0,804 ; 0,820] | 0,649 ± 0,001 [0,633 ; 0,666] | 0,538 ± 0,000 [0,526 ; 0,549] |
| MLP cité seul (plancher) | 5 | **0,171 ± 0,001** | [0,169 ; 0,175] | 0,180 ± 0,005 [0,175 ; 0,185] | 0,170 ± 0,003 [0,164 ; 0,177] | 0,164 ± 0,002 [0,161 ; 0,167] |
| Hasard |  | 0,148 |  | 0,147 | 0,150 | 0,148 |

![GAT et modèles sans graphe](figures/07_main_metric.png)

### AUC-ROC

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| GAT, 3 sauts | 0,963 ± 0,002 | 0,907 ± 0,002 | 0,876 ± 0,001 | 0,915 ± 0,001 |
| MLP embeddings + 11 car. | 0,956 ± 0,001 | 0,898 ± 0,002 | 0,871 ± 0,001 | 0,908 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,949 ± 0,000 | 0,882 ± 0,000 | 0,852 ± 0,000 | 0,895 ± 0,000 |
| MLP cité seul (plancher) | 0,558 ± 0,003 | 0,542 ± 0,004 | 0,534 ± 0,002 | 0,545 ± 0,002 |

### F1 au seuil choisi sur la validation

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| GAT, 3 sauts | 0,785 ± 0,005 | 0,659 ± 0,006 | 0,595 ± 0,003 | 0,680 ± 0,003 |
| MLP embeddings + 11 car. | 0,762 ± 0,001 | 0,639 ± 0,004 | 0,574 ± 0,003 | 0,658 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,745 ± 0,000 | 0,600 ± 0,002 | 0,533 ± 0,001 | 0,626 ± 0,001 |
| MLP cité seul (plancher) | 0,260 ± 0,002 | 0,263 ± 0,004 | 0,261 ± 0,001 | 0,261 ± 0,002 |

### Précision parmi les k références les plus suspectes de chaque article

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| GAT, 3 sauts | 0,839 ± 0,005 | 0,781 ± 0,005 | 0,662 ± 0,002 | 0,761 ± 0,003 |
| MLP embeddings + 11 car. | 0,823 ± 0,002 | 0,765 ± 0,002 | 0,656 ± 0,001 | 0,748 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,807 ± 0,001 | 0,750 ± 0,001 | 0,628 ± 0,001 | 0,728 ± 0,000 |
| MLP cité seul (plancher) | 0,298 ± 0,005 | 0,330 ± 0,009 | 0,240 ± 0,004 | 0,289 ± 0,006 |

## Écarts du GAT, bootstrap apparié

Écart = GAT retenu − modèle comparé, sur les mêmes tirages ; « n.s. » : l'intervalle contient zéro.

| GAT retenu moins | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Gradient boosting, 11 car. (référence) | +0,083 [+0,079 ; +0,087] | +0,058 [+0,054 ; +0,063] | +0,075 [+0,066 ; +0,084] | +0,116 [+0,107 ; +0,123] |
| MLP embeddings + 11 car. | +0,032 [+0,029 ; +0,035] | +0,031 [+0,027 ; +0,034] | +0,028 [+0,021 ; +0,034] | +0,037 [+0,032 ; +0,043] |
| MLP cité seul (plancher) | +0,578 [+0,572 ; +0,584] | +0,690 [+0,682 ; +0,698] | +0,554 [+0,541 ; +0,567] | +0,490 [+0,481 ; +0,499] |

## Ablation des profondeurs

Configuration retenue par la recherche, graines [0, 1, 2] pour chaque profondeur. Le choix se fait sur la validation seule, parmi les profondeurs avec passage de messages : meilleure moyenne ; à écart inférieur à l'écart-type entre graines, la plus faible. **Profondeur retenue : 3** (meilleure moyenne en validation : profondeur 3 ; tolérance 0,0031).

| Profondeur | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| 0 | 0,7202 ± 0,0033 | **0,708 ± 0,003** | [0,701 ; 0,715] | 0,832 ± 0,004 | 0,692 ± 0,003 | 0,601 ± 0,002 |
| 1 | 0,7506 ± 0,0035 | **0,741 ± 0,002** | [0,734 ; 0,747] | 0,865 ± 0,001 | 0,719 ± 0,004 | 0,639 ± 0,003 |
| 2 | 0,7551 ± 0,0009 | **0,746 ± 0,002** | [0,740 ; 0,752] | 0,863 ± 0,002 | 0,726 ± 0,004 | 0,650 ± 0,003 |
| 3 (retenue) | 0,7587 ± 0,0031 | **0,750 ± 0,004** | [0,745 ; 0,756] | 0,870 ± 0,005 | 0,727 ± 0,006 | 0,655 ± 0,003 |
| `mlp_embeddings_11`, mêmes graines | 0,7302 ± 0,0023 | 0,717 ± 0,002 | [0,710 ; 0,723] | 0,839 ± 0,000 | 0,695 ± 0,004 | 0,617 ± 0,001 |

**Apport du graphe** : profondeur retenue − profondeur 0, mêmes graines, bootstrap apparié.

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Profondeur 3 − profondeur 0 | +0,042 [+0,039 ; +0,045] | +0,038 [+0,035 ; +0,042] | +0,035 [+0,028 ; +0,041] | +0,054 [+0,049 ; +0,059] |
| Profondeur 0 − `mlp_embeddings_11` | −0,009 [−0,011 ; −0,006] | −0,007 [−0,010 ; −0,004] | −0,003 [−0,009 ; +0,002] (n.s.) | −0,016 [−0,020 ; −0,012] |

La profondeur 0 doit retrouver à peu près `mlp_embeddings_11` (seuil d'alerte : 0,01 sur la métrique principale). Elle en diffère par construction : les embeddings passent par une projection à la taille cachée avant le classifieur.

Coût par profondeur (moyenne des graines) :

| Profondeur | Lot | Nœuds par mini-lot | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue | Durée d'un entraînement | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|
| 0 | 2048 | 3789 | 0 | 0 s | 8,7 | 0,1 min | 1,4 Gio |
| 1 | 2048 | 97541 | 145640 | 4 s | 11,7 | 1,2 min | 2,0 Gio |
| 2 | 2048 | 247634 | 902559 | 30 s | 9,0 | 7,2 min | 4,8 Gio |
| 3 | 2048 | 296386 | 1420559 | 56 s | 18,7 | 23,3 min | 7,4 Gio |

## Variante des mini-lots

Sur la profondeur retenue (3), mêmes graines [0, 1, 2], même lot. Version ciblée : on ajoute au mini-lot les citations de la vue entre les références d'un même article citant (dont le cité). Elle est gardée si elle fait mieux sur la validation.

| Mini-lots | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|---|---|
| arêtes tirées seulement | 0,7587 ± 0,0031 | **0,750 ± 0,004** | [0,745 ; 0,756] | 0,870 ± 0,005 | 0,727 ± 0,006 | 0,655 ± 0,003 | 1420559 | 56 s | 7,4 Gio |
| + liens entre références d'un même article | 0,7569 ± 0,0030 | **0,748 ± 0,003** | [0,742 ; 0,754] | 0,868 ± 0,005 | 0,725 ± 0,006 | 0,651 ± 0,002 | 1663607 | 85 s | 8,1 Gio |

Écart sur le test, + liens entre références d'un même article − modèle de base (bootstrap apparié) : métrique principale −0,002 [−0,003 ; −0,001] ; AUC-PR facile −0,002 [−0,003 ; −0,000] ; AUC-PR dur −0,001 [−0,004 ; +0,001] (n.s.) ; AUC-PR tres_dur −0,003 [−0,005 ; −0,001].

**Mini-lots retenus sur la validation : arêtes tirées seulement** (moyennes en validation : arêtes tirées seulement 0,7587, + liens entre références d'un même article 0,7569).

Sous-graphe induit complet : non tenté (la version ciblée ne fait pas mieux que le modèle de base sur la validation).

## Attention

Modèle retenu (`gat_3`), dernière couche, moyenne des têtes, 5 graines. Le poids enregistré est celui que **l'article citant accorde à chaque référence** (message cité → citant). Le citant voit toutes ses références dans le mini-lot, donc ce poids existe pour chaque arête ; l'autre sens (le cité regardant ses citants) n'est qu'échantillonné. « Attention relative » : part de cette référence parmi les messages reçus des références, multipliée par le nombre de références (1 = attention uniforme sur la liste).

Distribution sur le test de l'ensemble principal (1er quartile / médiane / 3e quartile, moyenne des graines) :

| | facile | dur | tres_dur |
|---|---|---|---|
| Attention brute, vraies références | 0,013 / 0,019 / 0,028 | 0,013 / 0,019 / 0,028 | 0,015 / 0,021 / 0,029 |
| Attention brute, négatifs | 0,014 / 0,021 / 0,031 | 0,014 / 0,020 / 0,029 | 0,015 / 0,021 / 0,030 |
| Attention relative, vraies références | 0,948 / 0,987 / 1,029 | 0,940 / 0,976 / 1,014 | 0,956 / 0,982 / 1,010 |
| Attention relative, négatifs | 0,986 / 1,060 / 1,152 | 0,972 / 1,025 / 1,090 | 0,963 / 0,996 / 1,037 |

![Attention du citant sur chaque référence](figures/07_attention.png)

Les queues extrêmes des distributions (moins de 1 % des arêtes) ne sont pas tracées.

Le poids seul comme détecteur, dans les deux sens, à côté du score du modèle ; « ± » : écart-type entre les graines. La précision parmi les k est la même pour le poids brut et le poids relatif : à l'intérieur d'un article, ils classent les références dans le même ordre.

| Détecteur | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | Précision parmi les k (moyenne) |
|---|---|---|---|---|---|---|---|---|
| Score du modèle | 0,749 | 0,870 | 0,725 | 0,654 | 0,963 | 0,907 | 0,876 | 0,761 |
| Attention brute faible ⇒ non pertinente | 0,142 ± 0,003 | 0,138 ± 0,005 | 0,143 ± 0,004 | 0,143 ± 0,001 | 0,467 ± 0,016 | 0,476 ± 0,010 | 0,487 ± 0,004 | 0,221 ± 0,030 |
| Attention brute élevée ⇒ non pertinente | 0,163 ± 0,006 | 0,169 ± 0,009 | 0,164 ± 0,005 | 0,155 ± 0,003 | 0,533 ± 0,016 | 0,524 ± 0,010 | 0,513 ± 0,004 | 0,379 ± 0,042 |
| Attention relative faible ⇒ non pertinente | 0,143 ± 0,019 | 0,138 ± 0,026 | 0,137 ± 0,020 | 0,155 ± 0,015 | 0,377 ± 0,066 | 0,396 ± 0,052 | 0,454 ± 0,024 | 0,221 ± 0,030 |
| Attention relative élevée ⇒ non pertinente | 0,297 ± 0,052 | 0,357 ± 0,081 | 0,303 ± 0,057 | 0,230 ± 0,023 | 0,623 ± 0,066 | 0,604 ± 0,052 | 0,546 ± 0,024 | 0,379 ± 0,042 |
| Hasard | 0,148 | 0,147 | 0,150 | 0,148 | 0,500 | 0,500 | 0,500 |  |

**Limite de l'attention du GAT d'origine.** Brody, Alon et Yahav (2022, « How Attentive are Graph Attention Networks? », ICLR) montrent que l'attention de `GATConv` est *statique* : le score d'un voisin est la somme d'un terme qui ne dépend que du nœud qui regarde et d'un terme qui ne dépend que du voisin, si bien que le classement des voisins est le même quel que soit le nœud qui regarde. Ici, le poids qu'un article accorde à une référence dépend donc de cette référence (et du sens de l'arête), pas de la paire citant-cité : il ne peut pas exprimer « cette référence n'a rien à voir avec moi ». C'est le classifieur d'arête, et non l'attention, qui porte la décision. GATv2 (`GATv2Conv`) calcule une attention *dynamique*, qui dépend de la paire ; la section suivante compare les deux.

## GAT et GATv2 côte à côte

`GATv2Conv` à la place de `GATConv`, même configuration issue de la recherche, même projection, même classifieur, mêmes mini-lots, graines [0, 1, 2].

| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Durée d'une époque | Pic de mémoire GPU | Lot |
|---|---|---|---|---|---|---|---|---|---|
| GAT, 1 saut | 0,7506 ± 0,0035 | **0,741 ± 0,002** | [0,734 ; 0,747] | 0,865 ± 0,001 | 0,719 ± 0,004 | 0,639 ± 0,003 | 4 s | 2,0 Gio | 2048 |
| GATv2, 1 saut | 0,7536 ± 0,0033 | **0,744 ± 0,003** | [0,737 ; 0,750] | 0,865 ± 0,004 | 0,722 ± 0,005 | 0,645 ± 0,002 | 4 s | 2,1 Gio | 2048 |
| GAT, 3 sauts | 0,7587 ± 0,0031 | **0,750 ± 0,004** | [0,745 ; 0,756] | 0,870 ± 0,005 | 0,727 ± 0,006 | 0,655 ± 0,003 | 56 s | 7,4 Gio | 2048 |
| GATv2, 3 sauts | 0,7590 ± 0,0033 | **0,749 ± 0,003** | [0,743 ; 0,755] | 0,867 ± 0,004 | 0,726 ± 0,002 | 0,655 ± 0,005 | 60 s | 8,3 Gio | 2048 |

Écart GATv2 − GAT sur le test, mêmes graines, bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| GATv2, 1 saut − GAT, 1 saut | +0,003 [+0,002 ; +0,004] | −0,000 [−0,002 ; +0,001] (n.s.) | +0,003 [−0,000 ; +0,006] (n.s.) | +0,006 [+0,004 ; +0,008] |
| GATv2, 3 sauts − GAT, 3 sauts | −0,001 [−0,003 ; +0,000] (n.s.) | −0,003 [−0,004 ; −0,001] | −0,000 [−0,004 ; +0,003] (n.s.) | −0,000 [−0,003 ; +0,003] (n.s.) |

L'attention relative du citant sur chaque référence comme détecteur, dans les deux sens, par catégorie (ensemble principal ; moyenne ± écart-type entre graines) :

| Modèle | Split | Attention | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|---|
| GAT, 1 saut | validation | élevée ⇒ non pertinente | 0,580 ± 0,028 | 0,563 ± 0,021 | 0,519 ± 0,010 | 0,273 ± 0,051 | 0,251 ± 0,035 | 0,187 ± 0,006 |
| GAT, 1 saut | validation | faible ⇒ non pertinente | 0,420 ± 0,028 | 0,437 ± 0,021 | 0,481 ± 0,010 | 0,144 ± 0,015 | 0,153 ± 0,009 | 0,158 ± 0,005 |
| GAT, 1 saut | test | élevée ⇒ non pertinente | 0,561 ± 0,024 | 0,541 ± 0,014 | 0,510 ± 0,010 | 0,268 ± 0,042 | 0,225 ± 0,024 | 0,187 ± 0,008 |
| GAT, 1 saut | test | faible ⇒ non pertinente | 0,439 ± 0,024 | 0,459 ± 0,014 | 0,490 ± 0,010 | 0,162 ± 0,009 | 0,157 ± 0,005 | 0,168 ± 0,007 |
| GATv2, 1 saut | validation | élevée ⇒ non pertinente | 0,587 ± 0,035 | 0,567 ± 0,045 | 0,523 ± 0,015 | 0,294 ± 0,023 | 0,242 ± 0,030 | 0,190 ± 0,010 |
| GATv2, 1 saut | validation | faible ⇒ non pertinente | 0,413 ± 0,035 | 0,433 ± 0,045 | 0,477 ± 0,015 | 0,157 ± 0,030 | 0,156 ± 0,023 | 0,161 ± 0,007 |
| GATv2, 1 saut | test | élevée ⇒ non pertinente | 0,561 ± 0,042 | 0,540 ± 0,039 | 0,515 ± 0,016 | 0,286 ± 0,030 | 0,224 ± 0,026 | 0,192 ± 0,011 |
| GATv2, 1 saut | test | faible ⇒ non pertinente | 0,439 ± 0,042 | 0,460 ± 0,039 | 0,485 ± 0,016 | 0,181 ± 0,038 | 0,164 ± 0,025 | 0,169 ± 0,010 |
| GAT, 3 sauts | test | élevée ⇒ non pertinente | 0,666 ± 0,046 | 0,634 ± 0,042 | 0,560 ± 0,020 | 0,405 ± 0,061 | 0,336 ± 0,041 | 0,240 ± 0,025 |
| GAT, 3 sauts | test | faible ⇒ non pertinente | 0,334 ± 0,046 | 0,366 ± 0,042 | 0,440 ± 0,020 | 0,119 ± 0,014 | 0,125 ± 0,015 | 0,145 ± 0,007 |
| GATv2, 3 sauts | validation | élevée ⇒ non pertinente | 0,688 ± 0,013 | 0,666 ± 0,020 | 0,579 ± 0,013 | 0,392 ± 0,005 | 0,367 ± 0,018 | 0,240 ± 0,016 |
| GATv2, 3 sauts | validation | faible ⇒ non pertinente | 0,312 ± 0,013 | 0,334 ± 0,020 | 0,421 ± 0,013 | 0,104 ± 0,004 | 0,117 ± 0,005 | 0,134 ± 0,004 |
| GATv2, 3 sauts | test | élevée ⇒ non pertinente | 0,676 ± 0,017 | 0,650 ± 0,020 | 0,578 ± 0,012 | 0,389 ± 0,010 | 0,338 ± 0,016 | 0,253 ± 0,014 |
| GATv2, 3 sauts | test | faible ⇒ non pertinente | 0,324 ± 0,017 | 0,350 ± 0,020 | 0,422 ± 0,012 | 0,112 ± 0,006 | 0,118 ± 0,006 | 0,139 ± 0,005 |

Pas de ligne « validation » pour `gat_3` : ce modèle a été entraîné avant que l'attention soit enregistrée sur la validation.

**Règle de décision, sur la validation seule, à 1 saut.** GATv2 est entraîné à la profondeur retenue si sa métrique principale moyenne dépasse celle du GAT, ou si son attention sépare nettement mieux les négatifs (AUC-ROC de l'attention relative dans son meilleur sens, moyenne des trois catégories : au moins 0,05 de plus). Métrique principale en validation : GATv2 0,7536 contre GAT 0,7506. Séparation par l'attention : GATv2 0,559 contre GAT 0,554. **Décision : entraîner GATv2 à la profondeur retenue** (métrique meilleure, attention pas nettement meilleure).

À la profondeur retenue, sur la validation et les mêmes graines, **GATv2 et le GAT sont à égalité (écart inférieur à l'écart-type entre graines)** (0,7590 ± 0,0033 contre 0,7587 ± 0,0031). Le modèle retenu de la phase reste `gat_3` : le choix entre les deux pour les phases suivantes revient à l'utilisateur.

## Recherche d'hyperparamètres

- 2 sauts, validation seule (le test n'est pas chargé), une graine, entraînement raccourci : 50 % du train de l'ensemble principal, 6 époques au plus, patience 2, abandon des essais sous la médiane.
- **Budget annoncé : 20 essais, au plus 52 minutes d'après la mesure préalable (26 s par époque pour la plus grande configuration). Consommé : 20 essais en 27,9 minutes** (14 menés au bout, 6 abandonnés, 0 hors mémoire).
- Configuration retenue : hidden=64, heads=8, dropout=0, lr=0.00262, weight_decay=0.0001, classifier_width=256 ; métrique principale en validation 0,7340.

## Durées et mémoire

| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |
|---|---|---|---|---|---|
| GAT sans passage de messages (0 saut) | 3 | 0,4 min | 0 s | 1,4 Gio | 2048 |
| GAT, 1 saut | 3 | 3,6 min | 4 s | 2,0 Gio | 2048 |
| GAT, 2 sauts | 3 | 21,7 min | 30 s | 4,8 Gio | 2048 |
| GAT, 3 sauts | 5 | 112,1 min | 57 s | 7,4 Gio | 2048 |
| GAT, 3 sauts, + liens entre références d'un même article | 3 | 81,0 min | 85 s | 8,1 Gio | 2048 |
| GATv2, 1 saut | 3 | 3,3 min | 4 s | 2,1 Gio | 2048 |
| GATv2, 3 sauts | 3 | 63,6 min | 60 s | 8,3 Gio | 2048 |

Plafond de mémoire GPU : 16 Gio, vérifiés libres avant chaque étape. Les embeddings de tous les articles restent sur le GPU (1,3 Gio) et sont compris dans les pics.
