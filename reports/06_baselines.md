# Phase 6 — cadre d'évaluation et modèles sans graphe

Rapport généré par `citation_relevance.eval.report_baselines` le 2026-11-29 06:14:19 UTC, à partir des scores de `data/processed/pilot_scores/` (modèles entraînés sur l'ensemble principal) et de `data/processed/pilot_scores_all_edges/` (première passe, entraînée sur toutes les arêtes). Aucun de ces modèles n'est réentraîné pour produire ce rapport.

## Alertes

- Aucune.

## Cadre d'évaluation

- **Classe à détecter : la référence non pertinente** (label 0). Un score est une probabilité de non-pertinence.
- **Par catégorie thématique** : les négatifs d'un type contre les seuls positifs de la même catégorie ; « Moyenne » est la moyenne des trois catégories.
- **Métrique principale : moyenne des trois AUC-PR.** Elle guide l'arrêt anticipé et toute sélection.
- F1 : au seuil qui maximise le F1 sur la validation, un par catégorie. Précision parmi les k plus suspectes : par article, k = son nombre de négatifs dans la catégorie.
- **Intervalles** : bootstrap apparié sur les articles citants, 1000 tirages (graine 0), les mêmes pour tous les modèles ; intervalle à 95 % par percentiles. Pour un modèle à plusieurs graines, la métrique est moyennée sur les graines à chaque tirage.
- « ± » : écart-type entre les graines (absent pour un modèle déterministe). Le gradient boosting est lancé sur 5 graines mais ne dépend pas de la graine avec ces réglages, d'où un écart-type nul.

## Ensemble principal

**Règle (`in_main_set`).** Une arête n'est supervisée et évaluée que si elle est dans l'ensemble principal :

- un **positif** y est quand son cité a au moins un autre citant visible à la vue du split de l'article (`cited_in_degree` > 0) ;
- un **négatif** y est quand son cité a au moins un autre citant visible **et** que le cité de la référence qu'il remplace (`held_out_references`) en avait au moins un, dans la même vue.

Un négatif et la référence qu'il remplace forment une paire appariée : quand le filtre écarte l'une, il écarte l'autre. La règle n'est donc pas la même pour les deux labels ; elle doit seulement ne créer aucun indice de label, ce que vérifient les contrôles plus bas. La colonne n'est jamais une caractéristique. Les arêtes écartées restent dans le graphe, sans label, et chaque modèle leur attribue quand même un score (les fichiers de scores couvrent toutes les arêtes de la validation et du test).

**Pourquoi.** Un travail cité n'est dans les tables que parce qu'un article du corpus le cite. Pour une vraie référence, cet article peut être le seul ; un négatif injecté, lui, a forcément été apporté par un autre article. « Aucun autre citant » désignait donc presque toujours une vraie référence (voir la dernière section). Une première définition, identique pour les deux labels, écartait surtout des positifs peu cités et défaisait l'appariement de la phase 3 ; la règle par paires le rétablit. Le jeu de la phase 3 n'est pas modifié.

| Split | Arêtes étiquetées | Dans l'ensemble principal | Part gardée | Usage |
|---|---|---|---|---|
| train | 416351 | 371103 | 89,1 % | entraînement |
| val | 80086 | 68018 | 84,9 % | arrêt anticipé, sélection, seuils de F1 |
| test | 232146 | 191468 | 82,5 % | évaluation |

Les métriques par catégorie laissent de côté les arêtes sans catégorie thématique (105 dans l'ensemble principal du test).

Ce que le filtre écarte sur le test, par catégorie :

| Test | facile | dur | tres_dur |
|---|---|---|---|
| Positifs gardés | 69930 sur 92417 (75,7 %) | 26076 sur 29030 (89,8 %) | 67044 sur 75492 (88,8 %) |
| Négatifs gardés | 12096 sur 16390 (73,8 %) | 4611 sur 5228 (88,2 %) | 11606 sur 13422 (86,5 %) |
| Négatifs écartés : leur cité n'a aucun autre citant | 626 | 215 | 602 |
| Négatifs écartés : le cité de la référence remplacée n'en avait aucun | 3668 | 402 | 1214 |

Part de négatifs par catégorie (c'est aussi le niveau du hasard pour l'AUC-PR) :

| Split | Ensemble | facile | dur | tres_dur |
|---|---|---|---|---|
| train | principal | 14,4 % | 14,9 % | 14,9 % |
| train | toutes les arêtes | 15,2 % | 15,0 % | 15,2 % |
| val | principal | 14,1 % | 15,4 % | 14,4 % |
| val | toutes les arêtes | 15,0 % | 15,7 % | 14,9 % |
| test | principal | 14,7 % | 15,0 % | 14,8 % |
| test | toutes les arêtes | 15,1 % | 15,3 % | 15,1 % |

Effectifs du test dans l'ensemble principal (négatifs / positifs) : `facile` 12096 / 69930, `dur` 4611 / 26076, `tres_dur` 11606 / 67044 ; 5956 articles citants. Niveau du hasard de la métrique principale : 0,148 (0,151 sur toutes les arêtes).

## Résultats sur le test, ensemble principal

Modèles entraînés, sélectionnés et évalués sur l'ensemble principal.

### Métrique principale et AUC-PR par catégorie

| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| Seuil sur la similarité cosinus | 1 | **0,534** | [0,525 ; 0,542] | 0,668 | 0,544 | 0,392 |
| Régression logistique, 10 car. | 1 | **0,615** | [0,606 ; 0,623] | 0,750 | 0,615 | 0,479 |
| Régression logistique, 11 car. | 1 | **0,626** | [0,618 ; 0,634] | 0,765 | 0,624 | 0,490 |
| Gradient boosting, 10 car. | 5 | **0,647 ± 0,000** | [0,638 ; 0,654] | 0,785 ± 0,000 | 0,626 ± 0,001 | 0,529 ± 0,000 |
| Gradient boosting, 11 car. | 5 | **0,666 ± 0,000** | [0,659 ; 0,674] | 0,812 ± 0,000 | 0,649 ± 0,001 | 0,538 ± 0,000 |
| MLP caractéristiques, 10 car. | 5 | **0,650 ± 0,002** | [0,643 ; 0,658] | 0,787 ± 0,002 | 0,637 ± 0,005 | 0,527 ± 0,002 |
| MLP caractéristiques, 11 car. | 5 | **0,672 ± 0,001** | [0,665 ; 0,679] | 0,813 ± 0,001 | 0,658 ± 0,004 | 0,545 ± 0,003 |
| MLP embeddings + 10 car. | 5 | **0,700 ± 0,003** | [0,693 ; 0,707] | 0,825 ± 0,002 | 0,679 ± 0,004 | 0,596 ± 0,004 |
| MLP embeddings + 11 car. | 5 | **0,717 ± 0,002** | [0,711 ; 0,724] | 0,839 ± 0,001 | 0,696 ± 0,004 | 0,617 ± 0,001 |
| MLP cité seul (plancher) | 5 | **0,171 ± 0,001** | [0,169 ; 0,175] | 0,180 ± 0,005 | 0,170 ± 0,003 | 0,164 ± 0,002 |
| MLP citant seul | 5 | **0,148 ± 0,000** | [0,147 ; 0,150] | 0,148 ± 0,001 | 0,151 ± 0,001 | 0,147 ± 0,001 |
| Hasard |  | 0,148 |  | 0,147 | 0,150 | 0,148 |

![Métrique principale des modèles sans graphe](figures/06_main_metric.png)

### Intervalles bootstrap des AUC-PR par catégorie

| Modèle | facile | dur | tres_dur |
|---|---|---|---|
| Seuil sur la similarité cosinus | [0,653 ; 0,681] | [0,525 ; 0,561] | [0,381 ; 0,403] |
| Régression logistique, 10 car. | [0,740 ; 0,760] | [0,598 ; 0,631] | [0,466 ; 0,491] |
| Régression logistique, 11 car. | [0,756 ; 0,774] | [0,609 ; 0,642] | [0,478 ; 0,501] |
| Gradient boosting, 10 car. | [0,776 ; 0,793] | [0,610 ; 0,643] | [0,517 ; 0,540] |
| Gradient boosting, 11 car. | [0,804 ; 0,820] | [0,633 ; 0,666] | [0,526 ; 0,549] |
| MLP caractéristiques, 10 car. | [0,778 ; 0,795] | [0,621 ; 0,654] | [0,516 ; 0,539] |
| MLP caractéristiques, 11 car. | [0,805 ; 0,821] | [0,642 ; 0,675] | [0,533 ; 0,556] |
| MLP embeddings + 10 car. | [0,818 ; 0,832] | [0,664 ; 0,694] | [0,585 ; 0,607] |
| MLP embeddings + 11 car. | [0,833 ; 0,846] | [0,682 ; 0,712] | [0,605 ; 0,627] |
| MLP cité seul (plancher) | [0,175 ; 0,185] | [0,164 ; 0,177] | [0,161 ; 0,167] |
| MLP citant seul | [0,146 ; 0,150] | [0,146 ; 0,155] | [0,145 ; 0,150] |

### AUC-ROC

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| Seuil sur la similarité cosinus | 0,908 | 0,851 | 0,779 | 0,846 |
| Régression logistique, 10 car. | 0,936 | 0,879 | 0,817 | 0,877 |
| Régression logistique, 11 car. | 0,942 | 0,887 | 0,819 | 0,883 |
| Gradient boosting, 10 car. | 0,941 ± 0,000 | 0,873 ± 0,000 | 0,849 ± 0,000 | 0,888 ± 0,000 |
| Gradient boosting, 11 car. | 0,949 ± 0,000 | 0,882 ± 0,000 | 0,852 ± 0,000 | 0,895 ± 0,000 |
| MLP caractéristiques, 10 car. | 0,942 ± 0,001 | 0,880 ± 0,003 | 0,849 ± 0,002 | 0,890 ± 0,002 |
| MLP caractéristiques, 11 car. | 0,951 ± 0,000 | 0,887 ± 0,003 | 0,852 ± 0,003 | 0,897 ± 0,001 |
| MLP embeddings + 10 car. | 0,951 ± 0,001 | 0,892 ± 0,002 | 0,864 ± 0,002 | 0,902 ± 0,001 |
| MLP embeddings + 11 car. | 0,956 ± 0,001 | 0,898 ± 0,002 | 0,871 ± 0,001 | 0,908 ± 0,001 |
| MLP cité seul (plancher) | 0,558 ± 0,003 | 0,542 ± 0,004 | 0,534 ± 0,002 | 0,545 ± 0,002 |
| MLP citant seul | 0,499 ± 0,001 | 0,500 ± 0,002 | 0,498 ± 0,002 | 0,499 ± 0,000 |

### F1 au seuil choisi sur la validation

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| Seuil sur la similarité cosinus | 0,639 | 0,530 | 0,429 | 0,533 |
| Régression logistique, 10 car. | 0,700 | 0,593 | 0,505 | 0,599 |
| Régression logistique, 11 car. | 0,712 | 0,606 | 0,504 | 0,608 |
| Gradient boosting, 10 car. | 0,725 ± 0,001 | 0,581 ± 0,001 | 0,532 ± 0,000 | 0,613 ± 0,000 |
| Gradient boosting, 11 car. | 0,745 ± 0,000 | 0,600 ± 0,002 | 0,533 ± 0,001 | 0,626 ± 0,001 |
| MLP caractéristiques, 10 car. | 0,725 ± 0,002 | 0,589 ± 0,007 | 0,529 ± 0,003 | 0,614 ± 0,003 |
| MLP caractéristiques, 11 car. | 0,746 ± 0,001 | 0,608 ± 0,005 | 0,534 ± 0,004 | 0,629 ± 0,001 |
| MLP embeddings + 10 car. | 0,747 ± 0,004 | 0,623 ± 0,004 | 0,560 ± 0,004 | 0,643 ± 0,004 |
| MLP embeddings + 11 car. | 0,762 ± 0,001 | 0,639 ± 0,004 | 0,574 ± 0,003 | 0,658 ± 0,001 |
| MLP cité seul (plancher) | 0,260 ± 0,002 | 0,263 ± 0,004 | 0,261 ± 0,001 | 0,261 ± 0,002 |
| MLP citant seul | 0,257 ± 0,000 | 0,261 ± 0,000 | 0,257 ± 0,000 | 0,258 ± 0,000 |

### Précision parmi les k références les plus suspectes de chaque article

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| Seuil sur la similarité cosinus | 0,727 | 0,686 | 0,534 | 0,649 |
| Régression logistique, 10 car. | 0,772 | 0,739 | 0,594 | 0,701 |
| Régression logistique, 11 car. | 0,784 | 0,762 | 0,616 | 0,720 |
| Gradient boosting, 10 car. | 0,782 ± 0,001 | 0,727 ± 0,000 | 0,620 ± 0,001 | 0,710 ± 0,001 |
| Gradient boosting, 11 car. | 0,807 ± 0,001 | 0,750 ± 0,001 | 0,628 ± 0,001 | 0,728 ± 0,000 |
| MLP caractéristiques, 10 car. | 0,786 ± 0,001 | 0,738 ± 0,002 | 0,617 ± 0,003 | 0,714 ± 0,001 |
| MLP caractéristiques, 11 car. | 0,810 ± 0,003 | 0,758 ± 0,004 | 0,633 ± 0,005 | 0,734 ± 0,002 |
| MLP embeddings + 10 car. | 0,813 ± 0,002 | 0,752 ± 0,002 | 0,638 ± 0,003 | 0,734 ± 0,001 |
| MLP embeddings + 11 car. | 0,823 ± 0,002 | 0,765 ± 0,002 | 0,656 ± 0,001 | 0,748 ± 0,001 |
| MLP cité seul (plancher) | 0,298 ± 0,005 | 0,330 ± 0,009 | 0,240 ± 0,004 | 0,289 ± 0,006 |
| MLP citant seul | 0,186 ± 0,000 | 0,282 ± 0,000 | 0,187 ± 0,000 | 0,219 ± 0,000 |

## Écart de chaque modèle à la référence (Gradient boosting, 11 car.)

Écart = modèle − référence, sur les mêmes tirages ; entre crochets, l'intervalle à 95 %. « n.s. » : l'intervalle contient zéro.

| Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Seuil sur la similarité cosinus | −0,132 [−0,139 ; −0,125] | −0,144 [−0,155 ; −0,134] | −0,106 [−0,118 ; −0,094] | −0,146 [−0,156 ; −0,137] |
| Régression logistique, 10 car. | −0,052 [−0,056 ; −0,047] | −0,061 [−0,067 ; −0,056] | −0,035 [−0,044 ; −0,025] | −0,059 [−0,067 ; −0,051] |
| Régression logistique, 11 car. | −0,040 [−0,044 ; −0,036] | −0,046 [−0,051 ; −0,042] | −0,025 [−0,035 ; −0,015] | −0,048 [−0,056 ; −0,042] |
| Gradient boosting, 10 car. | −0,020 [−0,022 ; −0,017] | −0,027 [−0,029 ; −0,024] | −0,023 [−0,028 ; −0,019] | −0,009 [−0,014 ; −0,004] |
| MLP caractéristiques, 10 car. | −0,016 [−0,019 ; −0,014] | −0,025 [−0,028 ; −0,022] | −0,013 [−0,017 ; −0,008] | −0,011 [−0,016 ; −0,005] |
| MLP caractéristiques, 11 car. | +0,006 [+0,005 ; +0,007] | +0,002 [+0,000 ; +0,003] | +0,009 [+0,006 ; +0,011] | +0,007 [+0,005 ; +0,009] |
| MLP embeddings + 10 car. | +0,033 [+0,029 ; +0,038] | +0,013 [+0,008 ; +0,017] | +0,029 [+0,020 ; +0,038] | +0,058 [+0,049 ; +0,066] |
| MLP embeddings + 11 car. | +0,051 [+0,047 ; +0,055] | +0,028 [+0,023 ; +0,032] | +0,047 [+0,039 ; +0,055] | +0,079 [+0,071 ; +0,086] |
| MLP cité seul (plancher) | −0,495 [−0,502 ; −0,487] | −0,632 [−0,641 ; −0,621] | −0,479 [−0,495 ; −0,464] | −0,374 [−0,385 ; −0,363] |
| MLP citant seul | −0,518 [−0,525 ; −0,510] | −0,664 [−0,672 ; −0,656] | −0,499 [−0,515 ; −0,483] | −0,391 [−0,402 ; −0,380] |

## Onzième caractéristique : `cited_in_degree`

Nombre d'autres travaux qui citent le cité, sur les arêtes visibles au split de l'article. Gain qu'elle apporte sur l'ensemble principal (onze − dix, bootstrap apparié) :

| Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Régression logistique | +0,012 [+0,008 ; +0,015] | +0,015 [+0,010 ; +0,020] | +0,010 [+0,002 ; +0,018] | +0,011 [+0,006 ; +0,015] |
| Gradient boosting | +0,020 [+0,017 ; +0,022] | +0,027 [+0,024 ; +0,029] | +0,023 [+0,019 ; +0,028] | +0,009 [+0,004 ; +0,014] |
| MLP caractéristiques | +0,022 [+0,019 ; +0,024] | +0,027 [+0,024 ; +0,029] | +0,021 [+0,017 ; +0,025] | +0,017 [+0,013 ; +0,022] |
| MLP embeddings | +0,018 [+0,016 ; +0,020] | +0,015 [+0,012 ; +0,017] | +0,018 [+0,014 ; +0,022] | +0,021 [+0,017 ; +0,024] |

**Signal résiduel, accepté comme limite.** Seule, par un gradient boosting à une variable (il capte un effet non linéaire), entraîné et évalué sur l'ensemble indiqué :

| `cited_in_degree` seule | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| ensemble principal | 0,542 | 0,516 | 0,527 | 0,160 | 0,155 | 0,157 |
| toutes les arêtes | 0,647 | 0,547 | 0,561 | 0,208 | 0,170 | 0,173 |
| hasard, ensemble principal | 0,500 | 0,500 | 0,500 | 0,147 | 0,150 | 0,148 |

Sur l'ensemble principal, la règle « aucun autre citant » ne peut plus servir, mais le nombre de citants peut garder un signal (tableau ci-dessus). Les candidats négatifs restent tirés parmi les travaux déjà cités par le corpus, ce qui peut suffire à l'expliquer ; ce rapport ne permet pas de dire quelle part est un vrai signal. Ce reste est accepté et documenté comme limite du pilote. Au passage à l'échelle, les candidats négatifs seront tirés au-delà des seuls travaux déjà cités par le corpus. Les modèles à graphe voient ce signal dans le degré entrant du cité : ils sont comparés aux références à onze caractéristiques, qui le voient aussi.

## Modèles « un seul côté »

Sur le modèle des contrôles de la phase 3 : que peut-on prédire sans regarder la paire ? Le cité seul sert de plancher pour tous les tableaux à venir ; le citant seul doit rester proche du hasard.

| Modèle | Métrique principale | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|
| MLP cité seul (plancher) | 0,171 ± 0,001 [0,169 ; 0,175] | 0,558 ± 0,003 | 0,542 ± 0,004 | 0,534 ± 0,002 | 0,180 ± 0,005 | 0,170 ± 0,003 | 0,164 ± 0,002 |
| MLP citant seul | 0,148 ± 0,000 [0,147 ; 0,150] | 0,499 ± 0,001 | 0,500 ± 0,002 | 0,498 ± 0,002 | 0,148 ± 0,001 | 0,151 ± 0,001 | 0,147 ± 0,001 |
| Hasard | 0,148 | 0,500 | 0,500 | 0,500 | 0,147 | 0,150 | 0,148 |

## Appariement dans l'ensemble principal

Rang centile de citations et écart d'années du cité : médianes des positifs et des négatifs sur le test, par catégorie. La phase 3 apparie chaque négatif à la référence qu'il remplace sur ces deux variables.

| Ensemble | Rang centile médian, facile (pos. / nég.) | dur | tres_dur | Écart d'années médian, facile (pos. / nég.) | dur | tres_dur |
|---|---|---|---|---|---|---|
| principal (règle par paires) | 0,806 / 0,807 | 0,916 / 0,922 | 0,806 / 0,812 | 6 / 6 | 5 / 5 | 4 / 5 |
| première définition (même règle pour les deux labels) | 0,806 / 0,711 | 0,916 / 0,899 | 0,806 / 0,772 | 6 / 5 | 5 / 5 | 4 / 4 |
| toutes les arêtes | 0,701 / 0,696 | 0,880 / 0,885 | 0,757 / 0,752 | 5 / 5 | 5 / 5 | 4 / 4 |

## Contrôles de la phase 3 recalculés sur l'ensemble principal

Mêmes variables et mêmes modèles que dans `reports/03_labels.md`, entraînés sur le train et évalués sur le test : rang centile, écart d'années, résumé présent et type de document (variables d'appariement), puis, pour le contrôle conjoint, même topic, même sous-domaine, même revue et auteur commun en plus. AUC globale, puis par type à l'intérieur de sa catégorie. Seuils d'alerte : 0,5 ± 0,05 pour l'appariement ; 0,55 en global et 0,65 par type pour le contrôle conjoint.

| AUC sur le test | Ensemble | Global | facile | dur | tres_dur |
|---|---|---|---|---|---|
| Variables d'appariement seules, régression logistique | principal (règle par paires) | 0,518 | 0,522 | 0,524 | 0,513 |
| Variables d'appariement seules, régression logistique | première définition (même règle pour les deux labels) | 0,556 | 0,577 | 0,531 | 0,536 |
| Variables d'appariement seules, régression logistique | toutes les arêtes | 0,515 | 0,509 | 0,523 | 0,519 |
| Variables d'appariement seules, gradient boosting | principal (règle par paires) | 0,529 | 0,525 | 0,547 | 0,527 |
| Variables d'appariement seules, gradient boosting | première définition (même règle pour les deux labels) | 0,556 | 0,566 | 0,556 | 0,539 |
| Variables d'appariement seules, gradient boosting | toutes les arêtes | 0,525 | 0,516 | 0,546 | 0,528 |
| Contrôle conjoint, régression logistique | principal (règle par paires) | 0,535 | 0,542 | 0,529 | 0,530 |
| Contrôle conjoint, régression logistique | première définition (même règle pour les deux labels) | 0,578 | 0,601 | 0,547 | 0,558 |
| Contrôle conjoint, régression logistique | toutes les arêtes | 0,538 | 0,536 | 0,533 | 0,542 |
| Contrôle conjoint, gradient boosting | principal (règle par paires) | 0,548 | 0,548 | 0,562 | 0,545 |
| Contrôle conjoint, gradient boosting | première définition (même règle pour les deux labels) | 0,586 | 0,600 | 0,575 | 0,568 |
| Contrôle conjoint, gradient boosting | toutes les arêtes | 0,550 | 0,547 | 0,561 | 0,550 |

Les lignes « toutes les arêtes » refont les contrôles de la phase 3 avec le même code. Les lignes « première définition » montrent ce que donnait le filtre appliqué de la même façon aux deux labels ; elles sont gardées pour documenter le choix de la règle par paires. Les alertes ne portent que sur l'ensemble principal.

## Tableau secondaire : toutes les arêtes (première passe)

Modèles de la première passe, entraînés et évalués sur **toutes** les arêtes. Ils sont conservés pour documenter l'artefact d'échantillonnage ; ils ne servent plus de référence.

| Sur le test, toutes les arêtes | facile | dur | tres_dur |
|---|---|---|---|
| Positifs dont le cité n'a aucun autre citant visible | 24,3 % | 10,2 % | 11,2 % |
| Négatifs dont le cité n'a aucun autre citant visible | 3,8 % | 4,1 % | 4,5 % |
| AUC-ROC de la règle « au moins un autre citant ⇒ non pertinente » | 0,603 | 0,530 | 0,534 |
| AUC-PR du hasard | 0,151 | 0,153 | 0,151 |

| Modèle | Métrique principale, toutes les arêtes | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Mêmes modèles, évalués sur l'ensemble principal | Modèles réentraînés, ensemble principal |
|---|---|---|---|---|---|---|---|
| Seuil sur la similarité cosinus | **0,538** | [0,529 ; 0,546] | 0,652 | 0,558 | 0,405 | 0,534 | 0,534 |
| Régression logistique, 10 car. | **0,599** | [0,591 ; 0,607] | 0,709 | 0,613 | 0,475 | 0,610 | 0,615 |
| Régression logistique, 11 car. | **0,630** | [0,622 ; 0,637] | 0,761 | 0,626 | 0,501 | 0,622 | 0,626 |
| Gradient boosting, 10 car. | **0,633 ± 0,000** | [0,625 ; 0,641] | 0,740 ± 0,000 | 0,630 ± 0,000 | 0,529 ± 0,000 | 0,646 ± 0,000 | 0,647 ± 0,000 |
| Gradient boosting, 11 car. | **0,682 ± 0,000** | [0,675 ; 0,688] | 0,823 ± 0,000 | 0,667 ± 0,001 | 0,556 ± 0,000 | 0,665 ± 0,000 | 0,666 ± 0,000 |
| MLP caractéristiques, 10 car. | **0,635 ± 0,002** | [0,627 ; 0,643] | 0,739 ± 0,002 | 0,636 ± 0,002 | 0,531 ± 0,003 | 0,648 ± 0,001 | 0,650 ± 0,002 |
| MLP caractéristiques, 11 car. | **0,687 ± 0,000** | [0,680 ; 0,694] | 0,821 ± 0,002 | 0,674 ± 0,002 | 0,566 ± 0,002 | 0,671 ± 0,001 | 0,672 ± 0,001 |
| MLP embeddings + 10 car. | **0,692 ± 0,003** | [0,685 ; 0,698] | 0,803 ± 0,004 | 0,681 ± 0,004 | 0,591 ± 0,001 | 0,701 ± 0,003 | 0,700 ± 0,003 |
| MLP embeddings + 11 car. | **0,728 ± 0,003** | [0,722 ; 0,734] | 0,848 ± 0,004 | 0,710 ± 0,008 | 0,625 ± 0,004 | 0,716 ± 0,003 | 0,717 ± 0,002 |
| MLP cité seul (plancher) | **0,195 ± 0,001** | [0,192 ; 0,199] | 0,218 ± 0,003 | 0,184 ± 0,002 | 0,184 ± 0,001 | 0,168 ± 0,001 | 0,171 ± 0,001 |
| MLP citant seul | **0,152 ± 0,000** | [0,151 ; 0,153] | 0,151 ± 0,000 | 0,153 ± 0,001 | 0,151 ± 0,001 | 0,148 ± 0,000 | 0,148 ± 0,000 |
| Hasard | 0,151 |  | 0,151 | 0,153 | 0,151 | 0,148 | 0,148 |

Gain de la onzième caractéristique sur la métrique principale (onze − dix, bootstrap apparié) :

| Modèle | Première passe, toutes les arêtes | Modèles réentraînés, ensemble principal |
|---|---|---|
| Régression logistique | +0,031 [+0,027 ; +0,035] | +0,012 [+0,008 ; +0,015] |
| Gradient boosting | +0,049 [+0,046 ; +0,052] | +0,020 [+0,017 ; +0,022] |
| MLP caractéristiques | +0,052 [+0,048 ; +0,055] | +0,022 [+0,019 ; +0,024] |
| MLP embeddings | +0,036 [+0,034 ; +0,039] | +0,018 [+0,016 ; +0,020] |

## Réglages retenus et budget consommé

La recherche a été refaite sur l'ensemble principal avec le même budget que la première passe. Budget annoncé : 64 configurations et au plus une heure. **Consommé : 64 configurations**, 3,8 min de recherche pour les MLP et 1,6 min pour les grilles des références. Toute sélection est faite sur la validation ; le test n'est pas chargé pendant la recherche.

| Modèle | Hyperparamètres retenus | Configurations essayées | Métrique principale en validation | Durée de l'entraînement final |
|---|---|---|---|---|
| Seuil sur la similarité cosinus | – | 0 | 0,535 | 0 s |
| Régression logistique, 10 car. | C=0.01 | 4 | 0,623 | 7 s |
| Régression logistique, 11 car. | C=0.01 | 4 | 0,632 | 8 s |
| Gradient boosting, 10 car. | learning_rate=0.05, max_leaf_nodes=63, max_iter=200 | 8 | 0,661 | 65 s |
| Gradient boosting, 11 car. | learning_rate=0.05, max_leaf_nodes=63, max_iter=200 | 8 | 0,679 | 69 s |
| MLP caractéristiques, 10 car. | layers=2, width=512, dropout=0, lr=0.00205, weight_decay=0, batch_size=2048 | 20 | 0,663 | 30 s |
| MLP caractéristiques, 11 car. | layers=2, width=512, dropout=0, lr=0.00205, weight_decay=0, batch_size=2048 (repris de `mlp_features_10`) | 0 | 0,682 | 31 s |
| MLP embeddings + 10 car. | layers=2, width=512, dropout=0.2, lr=0.000344, weight_decay=1e-05, batch_size=4096 | 20 | 0,716 | 56 s |
| MLP embeddings + 11 car. | layers=2, width=512, dropout=0.2, lr=0.000344, weight_decay=1e-05, batch_size=4096 (repris de `mlp_embeddings_10`) | 0 | 0,731 | 55 s |
| MLP cité seul (plancher) | layers=2, width=512, dropout=0.2, lr=0.000344, weight_decay=1e-05, batch_size=4096 (repris de `mlp_embeddings_10`) | 0 | 0,188 | 30 s |
| MLP citant seul | layers=2, width=512, dropout=0.2, lr=0.000344, weight_decay=1e-05, batch_size=4096 (repris de `mlp_embeddings_10`) | 0 | 0,146 | 16 s |

Seuils de F1 choisis sur la validation (première graine) :

| Modèle | facile | dur | tres_dur |
|---|---|---|---|
| Seuil sur la similarité cosinus | 0,166 | 0,161 | 0,100 |
| Régression logistique, 10 car. | 0,422 | 0,412 | 0,128 |
| Régression logistique, 11 car. | 0,411 | 0,426 | 0,110 |
| Gradient boosting, 10 car. | 0,493 | 0,376 | 0,152 |
| Gradient boosting, 11 car. | 0,436 | 0,402 | 0,126 |
| MLP caractéristiques, 10 car. | 0,518 | 0,421 | 0,137 |
| MLP caractéristiques, 11 car. | 0,427 | 0,410 | 0,136 |
| MLP embeddings + 10 car. | 0,648 | 0,622 | 0,241 |
| MLP embeddings + 11 car. | 0,539 | 0,579 | 0,183 |
| MLP cité seul (plancher) | 0,150 | 0,140 | 0,120 |
| MLP citant seul | 0,128 | 0,132 | 0,132 |
