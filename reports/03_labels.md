# Phase 3 — arêtes étiquetées

Rapport généré par `citation_relevance.data.labels_report` le 2026-11-29 01:58:42 UTC, à partir de `data/processed/pilot_labels/` (graine 0).

## Alertes

- **Contrôle conjoint (gradient boosting) : AUC 0,550 pour « global », au-dessus de 0,55.**

## Construction

- Positifs (label 1) : citations réelles faites par un article du corpus vers un travail daté et non postérieur à lui.
- Négatifs (label 0) : 15 % des références de chaque article sont retirées et remplacées chacune par un article non cité. Les références retirées n'apparaissent ni dans les arêtes étiquetées ni dans le graphe.
- Chaque négatif hérite de la **catégorie thématique** de la référence qu'il remplace, et son type en découle : `facile` (cité dans un autre sous-domaine que le citant), `dur` (même sous-domaine, autre topic principal), `tres_dur` (même topic principal). La catégorie n'est jamais relâchée.
- Il est aussi apparié sur la classe du rang centile de citations dans l'année (26 classes, fines au-dessus de 0,95), l'année de publication (± 2 ans) et la présence d'un résumé. Il n'est jamais postérieur au citant, jamais un travail réellement cité ni une autre version d'un tel travail.
- Il partage un auteur avec le citant, ou est dans sa revue, quand la référence remplacée le faisait (dans la limite des candidats), et jamais sinon.
- Découpage selon l'année du citant : train 2017-2022, val 2023-2023, test 2024-2026.
- **Lecture des métriques par type** : un type de négatif est toujours comparé aux seuls positifs de la même catégorie thématique.

## Effectifs

| Split | Articles | Positifs | facile | dur | tres_dur | Négatifs | Part de négatifs |
|---|---|---|---|---|---|---|---|
| train | 11 867 | 353 398 | 29 484 | 8 788 | 24 681 | 62 953 | 15,1 % |
| val | 1 984 | 68 023 | 5 347 | 1 866 | 4 850 | 12 063 | 15,1 % |
| test | 5 956 | 197 106 | 16 390 | 5 228 | 13 422 | 35 040 | 15,1 % |
| **Total** | 19 807 | 618 527 | 51 221 | 15 882 | 42 953 | 110 056 | 15,1 % |

| Split | Positifs, autre sous-domaine | Positifs, même sous-domaine et autre topic | Positifs, même topic |
|---|---|---|---|
| train | 165 051 (46,7 %) | 49 818 (14,1 %) | 138 130 (39,1 %) |
| val | 30 322 (44,6 %) | 9 998 (14,7 %) | 27 603 (40,6 %) |
| test | 92 417 (46,9 %) | 29 030 (14,7 %) | 75 492 (38,3 %) |

- Répartition des négatifs par type : `facile` 46,5 %, `dur` 14,4 %, `tres_dur` 39,0 %. Elle suit celle des vraies références, puisque la catégorie est héritée.
- Citations faites par le corpus : 734 216 ; éligibles : 728 583.
- Retirées de la classification et gardées comme contexte : 2 624 dont le cité est postérieur au citant, 3 009 dont le cité n'a pas d'année.
- Références éligibles sans catégorie (cité sans topic) : 666 ; elles restent des positifs, ne sont jamais retirées, et ne comptent dans aucune métrique par type.
- Références mises de côté : 110 056. Graphe observé : 728 583 arêtes supervisées, 6 245 154 arêtes de contexte.

## Niveau de relâchement de l'appariement

| Type | exact | classes_voisines | annees_4 | annee_libre | classe_libre | année libre ou au-delà |
|---|---|---|---|---|---|---|
| facile | 97,9 % (50 143) | 1,5 % (768) | 0,6 % (299) | 0,0 % (11) | 0,0 % (0) | 0,0 % |
| dur | 96,3 % (15 295) | 2,5 % (398) | 0,5 % (78) | 0,7 % (111) | 0,0 % (0) | 0,7 % |
| tres_dur | 92,2 % (39 583) | 4,9 % (2 115) | 1,5 % (635) | 1,1 % (476) | 0,3 % (144) | 1,4 % |

- `exact` : même classe, ± 2 ans. `classes_voisines` : ± 1 classe. `annees_4` : ± 4 ans. `annee_libre` : année libre, toujours ≤ citant. `classe_libre` : filet de sécurité. La catégorie thématique et la présence de résumé ne sont jamais relâchées.

## Auteur commun et même revue

| | facile | dur | tres_dur |
|---|---|---|---|
| Références remplacées partageant un auteur avec le citant | 7,3 % | 5,0 % | 7,7 % |
| Négatifs partageant un auteur avec le citant | 2,4 % | 2,2 % | 3,1 % |
| Références remplacées dans la revue du citant | 3,28 % | 2,19 % | 3,23 % |
| Négatifs dans la revue du citant | 2,63 % | 1,81 % | 2,35 % |

Par split, positifs de la catégorie contre négatifs du type :

| Split | Variable | facile : positifs / négatifs | dur : positifs / négatifs | tres_dur : positifs / négatifs |
|---|---|---|---|---|
| train | auteur commun | 8,00 % / 2,77 % | 6,47 % / 2,72 % | 9,37 % / 3,80 % |
| train | même revue | 3,51 % / 2,77 % | 2,23 % / 1,79 % | 3,41 % / 2,34 % |
| val | auteur commun | 6,73 % / 2,28 % | 4,88 % / 1,82 % | 6,31 % / 2,93 % |
| val | même revue | 3,15 % / 2,52 % | 1,89 % / 1,29 % | 3,14 % / 2,31 % |
| test | auteur commun | 5,49 % / 1,73 % | 3,73 % / 1,32 % | 5,60 % / 1,87 % |
| test | même revue | 3,02 % / 2,40 % | 2,02 % / 2,03 % | 3,14 % / 2,38 % |

## Diagnostic variable par variable (tous splits, à l'intérieur de chaque catégorie)

| | Positifs, autre sous-domaine | `facile` | Positifs, même sous-domaine, autre topic | `dur` | Positifs, même topic | `tres_dur` |
|---|---|---|---|---|---|---|
| Effectif | 287 790 | 51 221 | 88 846 | 15 882 | 241 225 | 42 953 |
| Rang centile de citations, médiane | 0,678 | 0,670 | 0,844 | 0,851 | 0,723 | 0,715 |
| Rang centile de citations, moyenne | 0,623 | 0,620 | 0,718 | 0,721 | 0,652 | 0,646 |
| Rang centile au-dessus de 0,99 | 8,5 % | 8,4 % | 20,7 % | 20,9 % | 8,5 % | 7,7 % |
| Écart d'années citant − cité, médiane | 6 | 6 | 5 | 5 | 4 | 4 |
| Écart d'années, moyenne | 9,73 | 9,70 | 8,32 | 8,22 | 6,85 | 6,53 |
| Même année que le citant | 3,2 % | 3,3 % | 2,9 % | 3,0 % | 3,0 % | 3,6 % |
| Sans résumé | 27,4 % | 27,7 % | 22,9 % | 22,5 % | 24,3 % | 23,9 % |
| Type « article » | 66,5 % | 68,3 % | 44,5 % | 47,7 % | 51,9 % | 52,3 % |
| Même revue | 3,31 % | 2,63 % | 2,12 % | 1,81 % | 3,30 % | 2,35 % |
| Auteur commun | 7,06 % | 2,38 % | 5,39 % | 2,15 % | 7,84 % | 3,10 % |
| Cité par une autre référence visible | 42,1 % | 1,8 % | 49,6 % | 7,6 % | 56,5 % | 17,0 % |
| Cité rétracté | 0,10 % | 0,09 % | 0,05 % | 0,06 % | 0,08 % | 0,06 % |
| Cité non anglais | 1,9 % | 2,0 % | 0,9 % | 1,1 % | 1,4 % | 1,3 % |
| Type de document : article | 66,5 % | 68,3 % | 44,5 % | 47,7 % | 51,9 % | 52,3 % |
| Type de document : conference-paper | 18,0 % | 15,8 % | 36,4 % | 34,6 % | 35,8 % | 34,6 % |
| Type de document : preprint | 2,6 % | 1,9 % | 10,3 % | 9,6 % | 6,0 % | 6,4 % |
| Type de document : book | 4,4 % | 4,8 % | 3,1 % | 3,1 % | 1,6 % | 1,9 % |
| Type de document : review | 3,8 % | 4,5 % | 1,8 % | 1,4 % | 1,4 % | 1,5 % |
| Type de document : book-chapter | 2,5 % | 2,4 % | 2,2 % | 2,2 % | 2,0 % | 2,1 % |

- Écart de distribution entre les négatifs d'un type et les positifs de sa catégorie (statistique de Kolmogorov-Smirnov, 0 = identiques) — rang centile : facile 0,008, dur 0,014, tres_dur 0,015 ; écart d'années : facile 0,005, dur 0,010, tres_dur 0,012.

## Contrôle de l'appariement

Modèles entraînés sur le train avec **seulement** le rang centile, l'écart d'années, la présence de résumé et le type de document, évalués sur le test. Attendu : AUC à 0,5 ± 0,05.

| AUC sur le test | Global | facile | dur | tres_dur |
|---|---|---|---|---|
| Régression logistique | 0,515 | 0,509 | 0,523 | 0,519 |
| Gradient boosting (contrôle non linéaire, ajouté) | 0,525 | 0,516 | 0,546 | 0,528 |

## Contrôle conjoint

Modèles entraînés sur le train avec les variables précédentes plus même topic, même sous-domaine, même revue et auteur commun. Seuils d'alerte : 0,55 en global, 0,65 par type.

| AUC sur le test | Global | facile | dur | tres_dur |
|---|---|---|---|---|
| Régression logistique | 0,538 | 0,536 | 0,533 | 0,542 |
| Gradient boosting (contrôle non linéaire, ajouté) | 0,550 | 0,547 | 0,561 | 0,550 |

| Variable (standardisée) | Coefficient de la régression logistique |
|---|---|
| auteur commun | 0,280 |
| rang centile de citations | 0,051 |
| écart d'années | 0,051 |
| même revue | 0,050 |
| type de document : conference-paper | 0,037 |
| type de document : review | -0,029 |
| type de document : book | -0,022 |
| résumé présent | -0,021 |
| type de document : article | -0,012 |
| type de document : preprint | 0,010 |
| même topic | -0,009 |
| type de document : book-chapter | -0,008 |
| même sous-domaine | -0,005 |

Un coefficient positif pousse vers « citation réelle ».

## Règles triviales sur le test

Pour chaque règle « … ⇒ positif » : part des positifs de la catégorie acceptés, part des négatifs du type acceptés, exactitude équilibrée.

| Règle | facile | dur | tres_dur |
|---|---|---|---|
| cité par une autre référence visible ⇒ positif | 37,5 % / 1,9 % / 67,8 % | 46,8 % / 8,5 % / 69,2 % | 52,8 % / 17,3 % / 67,7 % |
| auteur commun ⇒ positif | 5,5 % / 1,7 % / 51,9 % | 3,7 % / 1,3 % / 51,2 % | 5,6 % / 1,9 % / 51,9 % |
| même revue ⇒ positif | 3,0 % / 2,4 % / 50,3 % | 2,0 % / 2,0 % / 50,0 % | 3,1 % / 2,4 % / 50,4 % |

Baseline « même topic ⇒ positif » sur tout le test, avant et après l'ajout du type `tres_dur` :

| Négatifs considérés | Précision | Rappel | Spécificité | Exactitude équilibrée |
|---|---|---|---|---|
| facile + dur (avant) | 100,0 % | 38,3 % | 100,0 % | 69,2 % |
| facile + dur + tres_dur (après) | 84,9 % | 38,3 % | 61,7 % | 50,0 % |

## Limites connues

- Un négatif `tres_dur` (même topic) peut être réellement pertinent : c'est un bruit d'étiquette, à mesurer par les contrôles cachés de l'annotation (fin de phase 4).
- « Cité par une autre référence visible » sépare fortement positifs et négatifs. C'est un signal de structure légitime, pas une fuite : la colonne sert à l'analyse.
- Le rang centile est calculé parmi les articles des tables (travaux cités par le corpus et corpus), pas parmi tout OpenAlex.
- `cited_non_english`, `citing_non_english` et `cited_retracted` sont des colonnes de signalement pour les analyses séparées de la phase 10 ; elles ne servent jamais de label.
