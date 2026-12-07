# Phase 11 : expériences de contrôle

Rapport généré le 2026-12-04 17:17:00 UTC par `citation_relevance.eval.report_controls`, à partir de `pilot_scores/controls/summary.json` seul. Aucun chiffre n'est saisi à la main.

**Ces contrôles viennent après lecture du test.** Ils ont été demandés par la relecture à froid de l'article (`paper/PLAN.md`, section 14, points M1, M2 et M4) et, pour le contrôle 6, par sa relecture de cohérence (section 16, point 5), alors que les résultats du test de tous les modèles étaient connus. Ils ne servent à aucune sélection : mêmes données, mêmes graines, hyperparamètres et profondeur des modèles retenus, aucune recherche. Ils sont rapportés quels que soient leurs résultats.

Tout est mesuré sur le test de l'ensemble principal, par catégorie thématique. Intervalles : bootstrap apparié sur les articles citants (1 000 tirages, niveau 95 %), les graines étant moyennées dans chaque tirage ; un écart entre deux modèles est la moyenne de ses tirages, sur les mêmes graines des deux côtés ; « (ns) » : l'intervalle contient zéro. Les écarts « par graine » sont calculés sur le test entier, graine par graine : leur moyenne peut différer de celle du bootstrap à la quatrième décimale.

## Ce que disent les contrôles

1. **Apport du graphe, en deux parts** (5 graines) : `gat_3` dépasse `mlp_embeddings_6`, qui ne lit ni comptage ni message, de +0,145 [+0,140 ; +0,151]. Dans l'ordre « comptages d'abord, puis passage de messages : comptages, sans passage de messages +0,113 (78 % du total) ; passage de messages, comptages lus +0,032 (22 % du total) ». Dans l'ordre « passage de messages d'abord, puis comptages : passage de messages, sans comptages +0,083 (57 % du total) ; comptages, avec passage de messages +0,062 (43 % du total) ». Les deux ordres ne donnent pas les mêmes parts : les deux apports se recouvrent.
2. **Travail cité seul, voisinage compris** (3 graines) : métrique principale 0,462 pour `gat_3_cited`, 0,223 pour `gat_3_cited_noedge`, contre 0,172 pour `mlp_cited_only` et un hasard de 0,148 ; côté citant, 0,148 pour `gat_3_citing` contre 0,148 pour `mlp_citing_only`. Écarts appariés : `gat_3_cited` − `mlp_cited_only` = +0,290 [+0,283 ; +0,296] ; `gat_3_cited_noedge` − `mlp_cited_only` = +0,051 [+0,047 ; +0,055].
3. **Contrôle 5, voisinage du cité sans l'article citant** (3 graines) : métrique principale 0,199 pour `gat_3_cited_nociting` ; écart apparié avec le plancher `mlp_cited_only` : +0,028 [+0,025 ; +0,031]. Règle fixée avant le lancement : **indice résiduel venant du voisinage du cité (intervalle hors de zéro et écart d'au moins 0,01)**.
4. **Contrôle 6, décomposition à architecture égale** (5 graines) : avec `gat_0` et `gat_0_nocounts` à la place du perceptron, le total est +0,161 [+0,156 ; +0,167] ; seuls, les comptages apportent +0,120 et le passage de messages +0,099 ; en second, +0,062 et +0,041 ; dans les deux cas l'écart est `gat_0` − `gat_3_nocounts` = +0,021 [+0,016 ; +0,025]. Règle fixée avant le lancement : **à architecture égale aussi, les comptages apportent plus que le passage de messages à position égale**.
5. **Comptages de paires, degré entrant, texte** (sans entraînement) : quatre comptages de paires, sans le degré entrant (`mlp_embeddings_10` − `mlp_embeddings_6`) : +0,095 [+0,090 ; +0,101] ; degré entrant du cité, seul (`mlp_embeddings_11` − `mlp_embeddings_10`) : +0,018 [+0,016 ; +0,020] ; comptages sans texte contre texte sans comptages (`gradient_boosting_11` − `mlp_embeddings_6`) : +0,062 [+0,056 ; +0,069].
6. **Variation entre graines** : 19 des 34 écarts de l'article sont sous 0,01 en valeur absolue ; 6 d'entre eux ne dépassent pas le plus grand des deux écarts-types entre graines des modèles comparés (`gatv2_3` − `gat_3`, `han_0` − `gat_0`, `han_2` − `han_2_pp`, `han_1` − `han_1_pp`, `han_1_nearest` − `han_1`, `han_2_pp_gathp` − `han_2_pp`) ; 5 changent de signe d'une graine à l'autre (`gatv2_1` − `gat_1`, `gatv2_3` − `gat_3`, `han_0` − `gat_0`, `han_2` − `han_2_pp`, `han_2_pp_gathp` − `han_2_pp`) ; 2 ont un intervalle du bootstrap qui contient zéro (`gatv2_3` − `gat_3`, `han_2` − `han_2_pp`).

## 1. Modèles de contrôle

| Contrôle | Identifiant | Ce qui change | Graines | Hyperparamètres de |
|---|---|---|---|---|
| 1 | `mlp_embeddings_6` | Embedding MLP sans les cinq comptages de structure (six caractéristiques d'arête : texte et métadonnées) | 5 sur 5 prévues | `mlp_embeddings_10` |
| 2 | `gat_3_nocounts` | GAT retenu, classifieur sans les cinq comptages de structure | 5 sur 5 prévues | `gat_search` |
| 3 | `gat_3_cited` | GAT retenu, classifieur lisant la seule représentation du travail cité, sans caractéristique d'arête | 3 sur 3 prévues | `gat_search` |
| 3 | `gat_3_cited_noedge` | même contrôle, les deux messages entre le citant et le cité de chaque arête à classer retirés du mini-lot | 3 sur 3 prévues | `gat_search` |
| 3 | `gat_3_citing` | GAT retenu, classifieur lisant la seule représentation de l'article citant, sans caractéristique d'arête | 3 sur 3 prévues | `gat_search` |
| 5 | `gat_3_cited_nociting` | « cité seul », un sous-graphe échantillonné par arête à classer, semé depuis le travail cité, d'où l'article citant est retiré à tous les sauts | 3 sur 3 prévues | `gat_search` |
| 6 | `gat_0_nocounts` | réseau à zéro saut (le code du GAT sans passage de messages), classifieur sans les cinq comptages de structure ; le modèle à zéro saut qui les lit est complété aux mêmes graines | 5 sur 5 prévues | `gat_search` |

Les cinq comptages de structure sont les caractéristiques calculées sur les citations visibles : couplage bibliographique, co-citation, références de l'article citant qui citent aussi le cité, co-citation avec les autres références, nombre d'autres citants du cité. Un modèle « sans les comptages » garde la similarité cosinus et les cinq caractéristiques de métadonnées. Le contrôle 4 n'entraîne rien.

## 2. Contrôles 1 et 2 : comptages de structure et passage de messages

Les quatre modèles sur les mêmes graines (0 / 1 / 2 / 3 / 4) :

| Rôle | Modèle | Graines | Validation | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Écart-type entre graines |
|---|---|---|---|---|---|---|---|---|
| GAT retenu | `gat_3` | 5 | 0,7576 | 0,749 [0,744 ; 0,755] | 0,870 [0,865 ; 0,876] | 0,725 [0,710 ; 0,738] | 0,654 [0,644 ; 0,663] | 0,0031 |
| GAT sans les comptages | `gat_3_nocounts` | 5 | 0,7018 | 0,687 [0,680 ; 0,694] | 0,823 [0,817 ; 0,830] | 0,660 [0,645 ; 0,673] | 0,579 [0,568 ; 0,589] | 0,0034 |
| Embedding MLP | `mlp_embeddings_11` | 5 | 0,7307 | 0,717 [0,711 ; 0,724] | 0,839 [0,833 ; 0,846] | 0,696 [0,682 ; 0,712] | 0,617 [0,605 ; 0,627] | 0,0016 |
| Embedding MLP sans les comptages | `mlp_embeddings_6` | 5 | 0,6189 | 0,604 [0,596 ; 0,612] | 0,749 [0,739 ; 0,758] | 0,595 [0,580 ; 0,609] | 0,469 [0,457 ; 0,480] | 0,0017 |
| Hasard (prévalence) |  |  |  | 0,148 | 0,147 | 0,150 | 0,148 |  |

Écarts appariés :

| Écart | Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|---|
| Total : comptages et passage de messages | `gat_3` − `mlp_embeddings_6` | +0,145 [+0,140 ; +0,151] | +0,121 [+0,114 ; +0,128] | +0,129 [+0,118 ; +0,140] | +0,185 [+0,177 ; +0,194] | +0,1408 / +0,1494 / +0,1507 / +0,1412 / +0,1436 |
| Comptages, sans passage de messages | `mlp_embeddings_11` − `mlp_embeddings_6` | +0,113 [+0,108 ; +0,118] | +0,090 [+0,084 ; +0,097] | +0,101 [+0,091 ; +0,111] | +0,148 [+0,140 ; +0,157] | +0,1134 / +0,1128 / +0,1134 / +0,1121 / +0,1141 |
| Passage de messages, comptages lus | `gat_3` − `mlp_embeddings_11` | +0,032 [+0,029 ; +0,035] | +0,031 [+0,027 ; +0,034] | +0,028 [+0,021 ; +0,034] | +0,037 [+0,032 ; +0,043] | +0,0274 / +0,0366 / +0,0373 / +0,0291 / +0,0295 |
| Passage de messages, sans comptages | `gat_3_nocounts` − `mlp_embeddings_6` | +0,083 [+0,078 ; +0,088] | +0,075 [+0,068 ; +0,082] | +0,065 [+0,055 ; +0,074] | +0,110 [+0,102 ; +0,117] | +0,0848 / +0,0792 / +0,0858 / +0,0824 / +0,0829 |
| Comptages, avec passage de messages | `gat_3` − `gat_3_nocounts` | +0,062 [+0,059 ; +0,065] | +0,046 [+0,043 ; +0,050] | +0,065 [+0,059 ; +0,072] | +0,075 [+0,070 ; +0,081] | +0,0560 / +0,0702 / +0,0648 / +0,0588 / +0,0607 |

Le total se décompose de deux façons, selon ce qui est ajouté en premier au modèle qui ne lit ni comptage ni message (parts de la métrique principale : rapports de deux écarts moyens, sans intervalle) :

- comptages d'abord, puis passage de messages : comptages, sans passage de messages +0,113 (78 % du total) ; passage de messages, comptages lus +0,032 (22 % du total) ;
- passage de messages d'abord, puis comptages : passage de messages, sans comptages +0,083 (57 % du total) ; comptages, avec passage de messages +0,062 (43 % du total).

Dans chaque ordre, les deux parts redonnent le total par construction. Le rapport ne préfère aucun des deux ordres.

À position égale : seuls, les comptages apportent +0,113 et le passage de messages +0,083 ; en second, +0,062 et +0,032 ; dans les deux cas l'écart est `mlp_embeddings_11` − `gat_3_nocounts` = +0,030 [+0,025 ; +0,035].

### Contrôle 6 : la même décomposition à architecture égale

Demandé après la relecture de cohérence de l'article (phase R8), donc après lecture des contrôles 1 à 5 et du test. Dans la décomposition ci-dessus, le modèle sans passage de messages est un perceptron (`mlp_embeddings_11`, `mlp_embeddings_6`) : les écarts « passage de messages » y comparent un GAT à un perceptron, donc deux architectures et deux jeux d'hyperparamètres. Ici le modèle sans passage de messages est le réseau à zéro saut : le code du GAT sans aucune couche de messages, avec les hyperparamètres du GAT retenu. `gat_0_nocounts` est ce réseau sans les cinq comptages ; `gat_0`, qui les lit, existait sur 3 graines et a été complété aux graines 3 / 4 (12 s d'entraînement), ses graines antérieures étant gardées telles quelles. Aucune recherche, aucune sélection.

Les quatre modèles sur les mêmes graines (0 / 1 / 2 / 3 / 4) :

| Rôle | Modèle | Graines | Validation | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Écart-type entre graines |
|---|---|---|---|---|---|---|---|---|
| GAT retenu | `gat_3` | 5 | 0,7576 | 0,749 [0,744 ; 0,755] | 0,870 [0,865 ; 0,876] | 0,725 [0,710 ; 0,738] | 0,654 [0,644 ; 0,663] | 0,0031 |
| GAT sans les comptages | `gat_3_nocounts` | 5 | 0,7018 | 0,687 [0,680 ; 0,694] | 0,823 [0,817 ; 0,830] | 0,660 [0,645 ; 0,673] | 0,579 [0,568 ; 0,589] | 0,0034 |
| Zéro saut | `gat_0` | 5 | 0,7193 | 0,708 [0,701 ; 0,715] | 0,831 [0,824 ; 0,838] | 0,691 [0,676 ; 0,706] | 0,601 [0,590 ; 0,611] | 0,0023 |
| Zéro saut sans les comptages | `gat_0_nocounts` | 5 | 0,6006 | 0,588 [0,580 ; 0,595] | 0,734 [0,723 ; 0,744] | 0,580 [0,564 ; 0,596] | 0,450 [0,439 ; 0,461] | 0,0024 |
| Hasard (prévalence) |  |  |  | 0,148 | 0,147 | 0,150 | 0,148 |  |

Écarts appariés :

| Écart | Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|---|
| Total : comptages et passage de messages | `gat_3` − `gat_0_nocounts` | +0,161 [+0,156 ; +0,167] | +0,136 [+0,129 ; +0,144] | +0,144 [+0,134 ; +0,155] | +0,204 [+0,195 ; +0,212] | +0,1570 / +0,1611 / +0,1689 / +0,1628 / +0,1563 |
| Comptages, sans passage de messages (zéro saut avec − sans) | `gat_0` − `gat_0_nocounts` | +0,120 [+0,115 ; +0,125] | +0,097 [+0,091 ; +0,104] | +0,111 [+0,100 ; +0,121] | +0,151 [+0,143 ; +0,160] | +0,1152 / +0,1208 / +0,1239 / +0,1233 / +0,1158 |
| Passage de messages, comptages lus (GAT − zéro saut) | `gat_3` − `gat_0` | +0,041 [+0,038 ; +0,044] | +0,038 [+0,035 ; +0,042] | +0,033 [+0,027 ; +0,040] | +0,053 [+0,047 ; +0,057] | +0,0418 / +0,0403 / +0,0450 / +0,0394 / +0,0405 |
| Passage de messages, sans comptages (GAT sans comptages − zéro saut sans comptages) | `gat_3_nocounts` − `gat_0_nocounts` | +0,099 [+0,095 ; +0,104] | +0,089 [+0,083 ; +0,097] | +0,080 [+0,070 ; +0,089] | +0,128 [+0,121 ; +0,136] | +0,1011 / +0,0909 / +0,1041 / +0,1040 / +0,0955 |
| Comptages, avec passage de messages | `gat_3` − `gat_3_nocounts` | +0,062 [+0,059 ; +0,065] | +0,046 [+0,043 ; +0,050] | +0,065 [+0,059 ; +0,072] | +0,075 [+0,070 ; +0,081] | +0,0560 / +0,0702 / +0,0648 / +0,0588 / +0,0607 |
| Position égale : zéro saut avec les comptages − GAT sans les comptages | `gat_0` − `gat_3_nocounts` | +0,021 [+0,016 ; +0,025] | +0,008 [+0,003 ; +0,013] | +0,031 [+0,022 ; +0,041] | +0,023 [+0,015 ; +0,031] | +0,0142 / +0,0300 / +0,0198 / +0,0194 / +0,0202 |

**Règle fixée avant le lancement** (`controls.architecture_rule`) : Les chiffres de l'article restent ceux mesurés contre le perceptron ; la décomposition à architecture égale va dans la section S12 du supplément, avec une phrase dans l'article. Elle confirme « à position égale, les comptages apportent plus » si les comptages seuls dépassent le passage de messages seul, si les comptages ajoutés en second dépassent le passage de messages ajouté en second, et si l'intervalle de l'écart à position égale exclut zéro du bon côté. Sinon : arrêt, les chiffres sont montrés avant toute modification du texte. Rapporté quel que soit le résultat. **Résultat : seuls, les comptages apportent +0,120 et le passage de messages +0,099 ; en second, +0,062 et +0,041 ; dans les deux cas l'écart est `gat_0` − `gat_3_nocounts` = +0,021 [+0,016 ; +0,025] ; à architecture égale aussi, les comptages apportent plus que le passage de messages à position égale.**

Les deux décompositions côte à côte, métrique principale :

| Écart | Contre le perceptron (contrôles 1 et 2) | À architecture égale (contrôle 6) |
|---|---|---|
| Total : comptages et passage de messages | +0,145 [+0,140 ; +0,151] | +0,161 [+0,156 ; +0,167] |
| Comptages, sans passage de messages | +0,113 [+0,108 ; +0,118] | +0,120 [+0,115 ; +0,125] |
| Passage de messages, comptages lus | +0,032 [+0,029 ; +0,035] | +0,041 [+0,038 ; +0,044] |
| Passage de messages, sans comptages | +0,083 [+0,078 ; +0,088] | +0,099 [+0,095 ; +0,104] |
| Comptages, avec passage de messages | +0,062 [+0,059 ; +0,065] | +0,062 [+0,059 ; +0,065] |
| Position égale | +0,030 [+0,025 ; +0,035] | +0,021 [+0,016 ; +0,025] |

Les chiffres de l'article restent ceux mesurés contre le perceptron. Dans chaque ordre, les deux parts redonnent le total par construction.

## 3. Contrôle 3 : un seul côté de l'arête

Graines 0 / 1 / 2. Le classifieur ne reçoit ni l'autre extrémité ni aucune caractéristique d'arête. Les deux MLP sont ceux de la phase 6 : « cité seul » lit l'embedding du cité, son rang centile, son nombre d'autres citants et son année ; « citant seul » lit l'embedding du citant.

| Rôle | Modèle | Graines | Validation | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Écart-type entre graines | AUC-ROC facile / dur / tres_dur |
|---|---|---|---|---|---|---|---|---|---|
| GAT, cité seul | `gat_3_cited` | 3 | 0,4662 | 0,462 [0,455 ; 0,468] | 0,639 [0,631 ; 0,647] | 0,397 [0,382 ; 0,411] | 0,349 [0,341 ; 0,357] | 0,0094 | 0,855 / 0,717 / 0,700 |
| GAT, cité seul, sans l'arête à classer | `gat_3_cited_noedge` | 3 | 0,2360 | 0,223 [0,219 ; 0,227] | 0,258 [0,249 ; 0,266] | 0,216 [0,208 ; 0,225] | 0,194 [0,190 ; 0,198] | 0,0116 | 0,665 / 0,608 / 0,589 |
| GAT, citant seul | `gat_3_citing` | 3 | 0,1468 | 0,148 [0,147 ; 0,150] | 0,147 [0,145 ; 0,150] | 0,150 [0,146 ; 0,154] | 0,148 [0,146 ; 0,150] | 0,0004 | 0,500 / 0,500 / 0,500 |
| MLP cité seul (plancher) | `mlp_cited_only` | 3 | 0,1885 | 0,172 [0,169 ; 0,175] | 0,180 [0,175 ; 0,186] | 0,170 [0,164 ; 0,178] | 0,164 [0,161 ; 0,168] | 0,0008 | 0,557 / 0,542 / 0,536 |
| MLP citant seul | `mlp_citing_only` | 3 | 0,1465 | 0,148 [0,147 ; 0,150] | 0,148 [0,145 ; 0,150] | 0,151 [0,147 ; 0,156] | 0,147 [0,145 ; 0,150] | 0,0002 | 0,499 / 0,501 / 0,498 |
| Hasard (prévalence) |  |  |  | 0,148 | 0,147 | 0,150 | 0,148 |  | 0,500 / 0,500 / 0,500 |

Écarts appariés :

| Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|
| `gat_3_cited` − `mlp_cited_only` | +0,290 [+0,283 ; +0,296] | +0,459 [+0,449 ; +0,468] | +0,227 [+0,213 ; +0,240] | +0,184 [+0,176 ; +0,192] | +0,3034 / +0,2831 / +0,2836 |
| `gat_3_cited_noedge` − `mlp_cited_only` | +0,051 [+0,047 ; +0,055] | +0,077 [+0,071 ; +0,084] | +0,046 [+0,038 ; +0,053] | +0,030 [+0,026 ; +0,034] | +0,0353 / +0,0637 / +0,0540 |
| `gat_3_cited` − `gat_3_cited_noedge` | +0,239 [+0,232 ; +0,245] | +0,382 [+0,372 ; +0,392] | +0,181 [+0,168 ; +0,193] | +0,155 [+0,147 ; +0,162] | +0,2681 / +0,2194 / +0,2297 |
| `gat_3_citing` − `mlp_citing_only` | −0,000 [−0,001 ; +0,001] (ns) | −0,000 [−0,002 ; +0,002] (ns) | −0,001 [−0,004 ; +0,002] (ns) | +0,001 [−0,001 ; +0,002] (ns) | −0,0003 / −0,0002 / +0,0002 |

**Ce que chaque variante contrôle.** L'arête à classer est aussi une arête de messages : dans `gat_3_cited`, la représentation du cité reçoit le message de son citant quand celui-ci est tiré parmi les citants échantillonnés. Ce modèle ne sépare donc pas un indice porté par le voisinage du cité de l'information que le citant apporte comme voisin. `gat_3_cited_noedge` retire les deux messages entre le citant et le cité de chaque arête à classer du mini-lot, à l'entraînement comme à l'évaluation ; le citant peut encore atteindre le cité en deux sauts, par une de ses autres références qui cite ce travail. Côté citant, toutes les arêtes d'un même article reçoivent la même représentation : le contrôle ne peut ordonner les références d'un article entre elles.

Part des arêtes du test de l'ensemble principal dont le cité reçoit le message de son citant (passage des mini-lots d'évaluation retiré avec les mêmes réglages, graines 0 / 1 / 2 ; ce n'est pas le passage qui a produit les scores enregistrés) :

| Catégorie | Vraies références | Négatifs |
|---|---|---|
| facile | 70,8 % de 69 930 | 73,7 % de 12 096 |
| dur | 45,4 % de 26 076 | 44,0 % de 4 611 |
| tres_dur | 55,6 % de 67 044 | 55,9 % de 11 606 |
| Trois catégories | 60,5 % de 163 050 | 61,6 % de 28 313 |

**Scores côté citant.** Sur les arêtes du test de l'ensemble principal, moyenne des graines : `gat_3_citing` : écart-type 0,0021, du 5ᵉ au 95ᵉ centile de 0,141 à 0,148, 100,0 % de la variance entre articles citants ; `mlp_citing_only` : écart-type 0,0042, du 5ᵉ au 95ᵉ centile de 0,137 à 0,151, 100,0 % de la variance entre articles citants ; pour comparaison, `gat_3` : écart-type 0,2641, du 5ᵉ au 95ᵉ centile de 0,000 à 0,898, 3,6 % de la variance entre articles citants. Un modèle qui ne lit que l'article citant donne presque le même score à toutes les références d'un même article ; ses scores varient peu d'un article à l'autre au regard de ceux du modèle retenu.

### Contrôle 5 : le travail cité seul, l'article citant retiré de son sous-graphe

Demandé après lecture des contrôles 1 à 4. `gat_3_cited_nociting` : le classifieur lit la seule représentation du travail cité, sans caractéristique d'arête, comme au contrôle 3 ; mais chaque arête à classer a son propre sous-graphe échantillonné, semé depuis le seul travail cité, et tout message qui entre dans l'article citant ou en sort y est supprimé. L'article citant ne peut donc atteindre le cité à aucun saut, à l'entraînement comme à l'évaluation. Mêmes nombres de voisins par saut, mêmes hyperparamètres et même profondeur que le GAT retenu. Le retrait se fait après le tirage : une place que l'article citant occupait parmi les citants échantillonnés n'est pas tirée de nouveau, pour les vraies références comme pour les négatifs. Les sous-graphes d'un mini-lot n'ont aucun nœud commun : le mini-lot est coupé en 2 sous-lots dont les gradients s'accumulent en un seul pas d'optimiseur, celui du mini-lot entier.

| Rôle | Modèle | Graines | Validation | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Écart-type entre graines | AUC-ROC facile / dur / tres_dur |
|---|---|---|---|---|---|---|---|---|---|
| GAT, cité seul, citant retiré de son sous-graphe (contrôle 5) | `gat_3_cited_nociting` | 3 | 0,2010 | 0,199 [0,196 ; 0,203] | 0,243 [0,236 ; 0,251] | 0,183 [0,177 ; 0,191] | 0,171 [0,167 ; 0,175] | 0,0026 | 0,626 / 0,565 / 0,542 |
| GAT, cité seul, sans l'arête à classer | `gat_3_cited_noedge` | 3 | 0,2360 | 0,223 [0,219 ; 0,227] | 0,258 [0,249 ; 0,266] | 0,216 [0,208 ; 0,225] | 0,194 [0,190 ; 0,198] | 0,0116 | 0,665 / 0,608 / 0,589 |
| GAT, cité seul | `gat_3_cited` | 3 | 0,4662 | 0,462 [0,455 ; 0,468] | 0,639 [0,631 ; 0,647] | 0,397 [0,382 ; 0,411] | 0,349 [0,341 ; 0,357] | 0,0094 | 0,855 / 0,717 / 0,700 |
| MLP cité seul (plancher) | `mlp_cited_only` | 3 | 0,1885 | 0,172 [0,169 ; 0,175] | 0,180 [0,175 ; 0,186] | 0,170 [0,164 ; 0,178] | 0,164 [0,161 ; 0,168] | 0,0008 | 0,557 / 0,542 / 0,536 |
| Hasard (prévalence) |  |  |  | 0,148 | 0,147 | 0,150 | 0,148 |  | 0,500 / 0,500 / 0,500 |

| Écart | Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|---|
| Voisinage du cité sans le citant, au-dessus du plancher (règle) | `gat_3_cited_nociting` − `mlp_cited_only` | +0,028 [+0,025 ; +0,031] | +0,063 [+0,058 ; +0,068] | +0,013 [+0,007 ; +0,020] | +0,007 [+0,003 ; +0,010] | +0,0274 / +0,0321 / +0,0237 |
| Chemins indirects venant du citant (messages directs seuls retirés − citant retiré) | `gat_3_cited_noedge` − `gat_3_cited_nociting` | +0,023 [+0,020 ; +0,026] | +0,014 [+0,008 ; +0,019] | +0,033 [+0,027 ; +0,038] | +0,023 [+0,020 ; +0,026] | +0,0079 / +0,0316 / +0,0303 |

**Règle fixée avant le lancement** (`controls.neighbourhood_rule`) : écart apparié avec `mlp_cited_only` sur les mêmes graines, métrique principale ; un intervalle qui contient zéro ou un écart sous 0,01 : aucun indice venant du voisinage du cité n'est détecté au-delà du plancher ; sinon : indice résiduel, rapporté avec sa valeur. **Résultat : +0,028 [+0,025 ; +0,031] ; indice résiduel venant du voisinage du cité (intervalle hors de zéro et écart d'au moins 0,01).**

**Les deux modèles n'ont pas les mêmes entrées.** Le plancher `mlp_cited_only` lit l'embedding du cité, son rang centile, son nombre d'autres citants et son année de publication. `gat_3_cited_nociting` lit les embeddings du cité et de ses voisins échantillonnés, et aucune de ces trois caractéristiques. L'écart compare donc deux jeux d'entrées ; il n'isole pas ce que le voisinage ajouterait à un jeu d'entrées fixe. La règle fixée avant le lancement et son verdict ne changent pas. Une vraie référence perd ici un vrai citant (l'article citant) ; un négatif perd le citant injecté.

Part des arêtes du test de l'ensemble principal dont l'article citant avait été échantillonné dans le sous-graphe du cité, à n'importe quel saut, avant son retrait (passage retiré avec les mêmes réglages, graines 0 / 1 / 2) :

| Catégorie | Vraies références | Négatifs |
|---|---|---|
| facile | 80,3 % de 69 930 | 74,1 % de 12 096 |
| dur | 57,9 % de 26 076 | 45,2 % de 4 611 |
| tres_dur | 76,3 % de 67 044 | 64,0 % de 11 606 |
| Trois catégories | 75,1 % de 163 050 | 65,3 % de 28 313 |

## 4. Comptages de paires, degré entrant et texte (sans entraînement)

Écarts appariés entre modèles déjà entraînés, sur leurs graines communes. Les quatre comptages de paires portent sur le citant et le cité ensemble (couplage bibliographique, co-citation, références du citant qui citent le cité, co-citation avec les autres références) ; le degré entrant (`cited_in_degree`, nombre d'autres citants) est une propriété du seul travail cité. `mlp_embeddings_10` et `mlp_embeddings_6` ont les mêmes hyperparamètres ; `mlp_embeddings_11` a ceux de sa propre recherche.

| Écart | Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|---|
| Quatre comptages de paires, sans le degré entrant | `mlp_embeddings_10` − `mlp_embeddings_6` | +0,095 [+0,090 ; +0,101] | +0,076 [+0,070 ; +0,082] | +0,084 [+0,074 ; +0,093] | +0,127 [+0,120 ; +0,135] | +0,0951 / +0,0948 / +0,0933 / +0,0967 / +0,0971 |
| Degré entrant du cité, seul | `mlp_embeddings_11` − `mlp_embeddings_10` | +0,018 [+0,016 ; +0,020] | +0,015 [+0,012 ; +0,017] | +0,018 [+0,014 ; +0,022] | +0,021 [+0,017 ; +0,024] | +0,0183 / +0,0180 / +0,0201 / +0,0154 / +0,0170 |
| Comptages sans texte contre texte sans comptages | `gradient_boosting_11` − `mlp_embeddings_6` | +0,062 [+0,056 ; +0,069] | +0,063 [+0,055 ; +0,071] | +0,054 [+0,041 ; +0,067] | +0,069 [+0,059 ; +0,080] | +0,0612 / +0,0653 / +0,0622 / +0,0597 / +0,0620 |

Le même modèle avec et sans le nombre d'autres citants du cité (`cited_in_degree`), pour les quatre familles de la phase 6 :

| Modèles | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Par graine (métrique principale) |
|---|---|---|---|---|---|
| `logistic_regression_11` − `logistic_regression_10` | +0,012 [+0,008 ; +0,015] | +0,015 [+0,010 ; +0,020] | +0,010 [+0,002 ; +0,018] | +0,011 [+0,006 ; +0,015] | +0,0117 |
| `gradient_boosting_11` − `gradient_boosting_10` | +0,020 [+0,017 ; +0,022] | +0,027 [+0,024 ; +0,029] | +0,023 [+0,019 ; +0,028] | +0,009 [+0,004 ; +0,014] | +0,0200 / +0,0203 / +0,0198 / +0,0198 / +0,0193 |
| `mlp_features_11` − `mlp_features_10` | +0,022 [+0,019 ; +0,024] | +0,027 [+0,024 ; +0,029] | +0,021 [+0,017 ; +0,025] | +0,017 [+0,013 ; +0,022] | +0,0180 / +0,0218 / +0,0223 / +0,0233 / +0,0232 |
| `mlp_embeddings_11` − `mlp_embeddings_10` | +0,018 [+0,016 ; +0,020] | +0,015 [+0,012 ; +0,017] | +0,018 [+0,014 ; +0,022] | +0,021 [+0,017 ; +0,024] | +0,0183 / +0,0180 / +0,0201 / +0,0154 / +0,0170 |

## 5. Contrôle 4 : variation entre graines sur le test

Métrique principale du test de l'ensemble principal, graine par graine, pour tous les modèles de l'article. Écart-type : convention du projet (`np.std`, division par n), et écart-type d'échantillon (n − 1) à côté. Un modèle à une graine n'a pas d'aléa d'entraînement.

| Modèle | Graines | Métrique principale par graine | Moyenne | Écart-type | Écart-type (n − 1) | Minimum | Maximum | Écart-type AUC-PR facile / dur / tres_dur |
|---|---|---|---|---|---|---|---|---|
| `cosine_threshold` | 1 | 0,5345 | 0,5345 | — | — | 0,5345 | 0,5345 | — / — / — |
| `gat_0` | 5 | 0,7040 / 0,7108 / 0,7096 / 0,7086 / 0,7073 | 0,7080 | 0,0023 | 0,0026 | 0,7040 | 0,7108 | 0,0037 / 0,0023 / 0,0020 |
| `gat_1` | 3 | 0,7386 / 0,7416 / 0,7421 | 0,7407 | 0,0015 | 0,0019 | 0,7386 | 0,7421 | 0,0013 / 0,0038 / 0,0028 |
| `gat_2` | 3 | 0,7443 / 0,7467 / 0,7482 | 0,7464 | 0,0016 | 0,0019 | 0,7443 | 0,7482 | 0,0020 / 0,0042 / 0,0032 |
| `gat_3` | 5 | 0,7458 / 0,7511 / 0,7546 / 0,7480 / 0,7478 | 0,7494 | 0,0031 | 0,0034 | 0,7458 | 0,7546 | 0,0039 / 0,0051 / 0,0027 |
| `gat_3_references` | 3 | 0,7470 / 0,7528 / 0,7454 | 0,7484 | 0,0032 | 0,0039 | 0,7454 | 0,7528 | 0,0047 / 0,0061 / 0,0024 |
| `gatv2_1` | 3 | 0,7457 / 0,7399 / 0,7457 | 0,7437 | 0,0027 | 0,0033 | 0,7399 | 0,7457 | 0,0040 / 0,0047 / 0,0021 |
| `gatv2_3` | 3 | 0,7538 / 0,7456 / 0,7486 | 0,7493 | 0,0034 | 0,0042 | 0,7456 | 0,7538 | 0,0040 / 0,0023 / 0,0053 |
| `gradient_boosting_10` | 5 | 0,6462 / 0,6467 / 0,6463 / 0,6467 / 0,6468 | 0,6465 | 0,0002 | 0,0003 | 0,6462 | 0,6468 | 0,0002 / 0,0006 / 0,0003 |
| `gradient_boosting_11` | 5 | 0,6662 / 0,6670 / 0,6661 / 0,6665 / 0,6662 | 0,6664 | 0,0003 | 0,0004 | 0,6661 | 0,6670 | 0,0001 / 0,0008 / 0,0002 |
| `han_0` | 3 | 0,7078 / 0,7062 / 0,7067 | 0,7069 | 0,0006 | 0,0008 | 0,7062 | 0,7078 | 0,0013 / 0,0013 / 0,0008 |
| `han_1` | 3 | 0,7157 / 0,7202 / 0,7241 | 0,7200 | 0,0034 | 0,0042 | 0,7157 | 0,7241 | 0,0039 / 0,0033 / 0,0056 |
| `han_1_nearest` | 3 | 0,7223 / 0,7214 / 0,7262 | 0,7233 | 0,0021 | 0,0026 | 0,7214 | 0,7262 | 0,0016 / 0,0059 / 0,0037 |
| `han_1_pp` | 3 | 0,7131 / 0,7197 / 0,7189 | 0,7172 | 0,0030 | 0,0036 | 0,7131 | 0,7197 | 0,0031 / 0,0043 / 0,0021 |
| `han_2` | 5 | 0,7249 / 0,7242 / 0,7266 / 0,7263 / 0,7319 | 0,7268 | 0,0027 | 0,0030 | 0,7242 | 0,7319 | 0,0043 / 0,0028 / 0,0028 |
| `han_2_ga` | 3 | 0,7310 / 0,7284 / 0,7348 | 0,7314 | 0,0026 | 0,0032 | 0,7284 | 0,7348 | 0,0017 / 0,0061 / 0,0039 |
| `han_2_loops` | 3 | 0,7303 / 0,7247 / 0,7338 | 0,7296 | 0,0037 | 0,0046 | 0,7247 | 0,7338 | 0,0023 / 0,0088 / 0,0008 |
| `han_2_pp` | 3 | 0,7266 / 0,7216 / 0,7271 | 0,7251 | 0,0025 | 0,0030 | 0,7216 | 0,7271 | 0,0019 / 0,0047 / 0,0011 |
| `han_2_pp_gathp` | 3 | 0,7264 / 0,7240 / 0,7296 | 0,7267 | 0,0023 | 0,0028 | 0,7240 | 0,7296 | 0,0027 / 0,0044 / 0,0012 |
| `han_2_pp_joint` | 3 | 0,7432 / 0,7385 / 0,7377 | 0,7398 | 0,0024 | 0,0029 | 0,7377 | 0,7432 | 0,0008 / 0,0047 / 0,0042 |
| `han_2_pp_loops` | 5 | 0,7314 / 0,7364 / 0,7368 / 0,7361 / 0,7356 | 0,7353 | 0,0020 | 0,0022 | 0,7314 | 0,7368 | 0,0031 / 0,0046 / 0,0034 |
| `han_3` | 3 | 0,7209 / 0,7284 / 0,7265 | 0,7253 | 0,0032 | 0,0039 | 0,7209 | 0,7284 | 0,0039 / 0,0015 / 0,0049 |
| `logistic_regression_10` | 1 | 0,6146 | 0,6146 | — | — | 0,6146 | 0,6146 | — / — / — |
| `logistic_regression_11` | 1 | 0,6264 | 0,6264 | — | — | 0,6264 | 0,6264 | — / — / — |
| `mlp_cited_only` | 5 | 0,1715 / 0,1706 / 0,1727 / 0,1692 / 0,1724 | 0,1713 | 0,0013 | 0,0014 | 0,1692 | 0,1727 | 0,0046 / 0,0034 / 0,0020 |
| `mlp_citing_only` | 5 | 0,1482 / 0,1486 / 0,1486 / 0,1487 / 0,1480 | 0,1484 | 0,0003 | 0,0003 | 0,1480 | 0,1487 | 0,0005 / 0,0008 / 0,0006 |
| `mlp_embeddings_10` | 5 | 0,7001 / 0,6965 / 0,6972 / 0,7035 / 0,7012 | 0,6997 | 0,0026 | 0,0029 | 0,6965 | 0,7035 | 0,0021 / 0,0038 / 0,0035 |
| `mlp_embeddings_11` | 5 | 0,7184 / 0,7145 / 0,7173 / 0,7189 / 0,7183 | 0,7175 | 0,0016 | 0,0018 | 0,7145 | 0,7189 | 0,0006 / 0,0038 / 0,0011 |
| `mlp_features_10` | 5 | 0,6537 / 0,6505 / 0,6496 / 0,6480 / 0,6502 | 0,6504 | 0,0019 | 0,0021 | 0,6480 | 0,6537 | 0,0016 / 0,0047 / 0,0020 |
| `mlp_features_11` | 5 | 0,6717 / 0,6723 / 0,6719 / 0,6713 / 0,6734 | 0,6721 | 0,0007 | 0,0008 | 0,6713 | 0,6734 | 0,0006 / 0,0036 / 0,0030 |

**Écarts de l'article sous 0,01 en valeur absolue** (19 sur 34). « Sous la tolérance » : la valeur absolue de l'écart ne dépasse pas le plus grand des deux écarts-types entre graines, la règle des choix faits sur la validation appliquée ici au test, pour décrire et non pour décider. Les graines de deux modèles ne sont appariées que par leur numéro.

| Écart | Graines | Bootstrap apparié | Écart par graine | Minimum | Maximum | Graines du signe de la moyenne | Écart-type du premier | Écart-type du second | Sous la tolérance entre graines |
|---|---|---|---|---|---|---|---|---|---|
| `han_2_pp_loops` − `han_2` | 5 | +0,008 [+0,007 ; +0,010] | +0,0065 / +0,0122 / +0,0102 / +0,0098 / +0,0037 | +0,0037 | +0,0122 | 5 sur 5 | 0,0020 | 0,0027 | non |
| `han_2` − `mlp_embeddings_11` | 5 | +0,009 [+0,007 ; +0,012] | +0,0065 / +0,0097 / +0,0093 / +0,0074 / +0,0137 | +0,0065 | +0,0137 | 5 sur 5 | 0,0027 | 0,0016 | non |
| `gat_2` − `gat_1` | 3 | +0,006 [+0,004 ; +0,007] | +0,0057 / +0,0052 / +0,0061 | +0,0052 | +0,0061 | 3 sur 3 | 0,0016 | 0,0015 | non |
| `gat_3` − `gat_2` | 3 | +0,004 [+0,002 ; +0,006] | +0,0014 / +0,0043 / +0,0064 | +0,0014 | +0,0064 | 3 sur 3 | 0,0036 | 0,0016 | non |
| `gat_0` − `mlp_embeddings_11` | 3 | −0,009 [−0,011 ; −0,006] | −0,0144 / −0,0037 / −0,0077 | −0,0144 | −0,0037 | 3 sur 3 | 0,0030 | 0,0016 | non |
| `gatv2_1` − `gat_1` | 3 | +0,003 [+0,002 ; +0,004] | +0,0070 / −0,0017 / +0,0036 | −0,0017 | +0,0070 | 2 sur 3 | 0,0027 | 0,0015 | non |
| `gatv2_3` − `gat_3` | 3 | −0,001 [−0,003 ; +0,000] (ns) | +0,0081 / −0,0054 / −0,0060 | −0,0060 | +0,0081 | 2 sur 3 | 0,0034 | 0,0036 | oui |
| `han_0` − `gat_0` | 3 | −0,001 [−0,003 ; −0,000] | +0,0038 / −0,0045 / −0,0029 | −0,0045 | +0,0038 | 2 sur 3 | 0,0006 | 0,0030 | oui |
| `han_2` − `han_2_pp` | 3 | +0,000 [−0,002 ; +0,002] (ns) | −0,0017 / +0,0026 / −0,0005 | −0,0017 | +0,0026 | 1 sur 3 | 0,0010 | 0,0025 | oui |
| `han_1` − `han_1_pp` | 3 | +0,003 [+0,001 ; +0,005] | +0,0027 / +0,0005 / +0,0052 | +0,0005 | +0,0052 | 3 sur 3 | 0,0034 | 0,0030 | oui |
| `han_1_nearest` − `han_1` | 3 | +0,003 [+0,002 ; +0,005] | +0,0066 / +0,0011 / +0,0021 | +0,0011 | +0,0066 | 3 sur 3 | 0,0021 | 0,0034 | oui |
| `han_2_loops` − `han_2` | 3 | +0,004 [+0,002 ; +0,006] | +0,0053 / +0,0005 / +0,0072 | +0,0005 | +0,0072 | 3 sur 3 | 0,0037 | 0,0010 | non |
| `han_2_loops` − `han_2_pp_loops` | 3 | −0,005 [−0,007 ; −0,004] | −0,0012 / −0,0117 / −0,0030 | −0,0117 | −0,0012 | 3 sur 3 | 0,0037 | 0,0024 | non |
| `han_2_pp_loops` − `han_2_pp` | 3 | +0,010 [+0,008 ; +0,012] | +0,0048 / +0,0148 / +0,0097 | +0,0048 | +0,0148 | 3 sur 3 | 0,0024 | 0,0025 | non |
| `han_2_pp_gathp` − `han_2_pp` | 3 | +0,002 [+0,000 ; +0,003] | −0,0002 / +0,0024 / +0,0025 | −0,0002 | +0,0025 | 2 sur 3 | 0,0023 | 0,0025 | oui |
| `han_2_pp_joint` − `gat_2` | 3 | −0,007 [−0,008 ; −0,005] | −0,0012 / −0,0082 / −0,0104 | −0,0104 | −0,0012 | 3 sur 3 | 0,0024 | 0,0016 | non |
| `han_2_ga` − `han_2` | 3 | +0,006 [+0,004 ; +0,008] | +0,0061 / +0,0042 / +0,0082 | +0,0042 | +0,0082 | 3 sur 3 | 0,0026 | 0,0010 | non |
| `han_2_ga` − `han_2_pp` | 3 | +0,006 [+0,004 ; +0,008] | +0,0043 / +0,0068 / +0,0077 | +0,0043 | +0,0077 | 3 sur 3 | 0,0026 | 0,0025 | non |
| `han_2_ga` − `han_2_pp_loops` | 3 | −0,004 [−0,005 ; −0,002] | −0,0004 / −0,0079 / −0,0020 | −0,0079 | −0,0004 | 3 sur 3 | 0,0026 | 0,0024 | non |

Les autres écarts de l'article (15) :

| Écart | Graines | Bootstrap apparié | Écart par graine | Minimum | Maximum | Graines du signe de la moyenne | Écart-type du premier | Écart-type du second | Sous la tolérance entre graines |
|---|---|---|---|---|---|---|---|---|---|
| `gat_3` − `mlp_embeddings_11` | 5 | +0,032 [+0,029 ; +0,035] | +0,0274 / +0,0366 / +0,0373 / +0,0291 / +0,0295 | +0,0274 | +0,0373 | 5 sur 5 | 0,0031 | 0,0016 | non |
| `gat_3` − `gradient_boosting_11` | 5 | +0,083 [+0,079 ; +0,087] | +0,0796 / +0,0841 / +0,0885 / +0,0815 / +0,0816 | +0,0796 | +0,0885 | 5 sur 5 | 0,0031 | 0,0003 | non |
| `han_2_pp_loops` − `gat_3` | 5 | −0,014 [−0,016 ; −0,012] | −0,0143 / −0,0147 / −0,0178 / −0,0119 / −0,0122 | −0,0178 | −0,0119 | 5 sur 5 | 0,0020 | 0,0031 | non |
| `han_2_pp_loops` − `mlp_embeddings_11` | 5 | +0,018 [+0,015 ; +0,021] | +0,0131 / +0,0219 / +0,0195 / +0,0172 / +0,0173 | +0,0131 | +0,0219 | 5 sur 5 | 0,0020 | 0,0016 | non |
| `gat_1` − `gat_0` | 3 | +0,033 [+0,030 ; +0,036] | +0,0346 / +0,0308 / +0,0325 | +0,0308 | +0,0346 | 3 sur 3 | 0,0015 | 0,0030 | non |
| `gat_3` − `gat_0` | 3 | +0,042 [+0,039 ; +0,045] | +0,0418 / +0,0403 / +0,0450 | +0,0403 | +0,0450 | 3 sur 3 | 0,0036 | 0,0030 | non |
| `han_1` − `gat_1` | 3 | −0,021 [−0,023 ; −0,018] | −0,0229 / −0,0213 / −0,0179 | −0,0229 | −0,0179 | 3 sur 3 | 0,0034 | 0,0015 | non |
| `han_2` − `gat_2` | 3 | −0,021 [−0,024 ; −0,019] | −0,0194 / −0,0225 / −0,0216 | −0,0225 | −0,0194 | 3 sur 3 | 0,0010 | 0,0016 | non |
| `han_3` − `gat_3` | 3 | −0,025 [−0,028 ; −0,023] | −0,0248 / −0,0227 / −0,0281 | −0,0281 | −0,0227 | 3 sur 3 | 0,0032 | 0,0036 | non |
| `han_2` − `han_0` | 3 | +0,018 [+0,016 ; +0,021] | +0,0171 / +0,0180 / +0,0199 | +0,0171 | +0,0199 | 3 sur 3 | 0,0010 | 0,0006 | non |
| `han_2_pp` − `gat_2` | 3 | −0,021 [−0,024 ; −0,019] | −0,0177 / −0,0251 / −0,0211 | −0,0251 | −0,0177 | 3 sur 3 | 0,0025 | 0,0016 | non |
| `han_2_pp_joint` − `han_2_pp` | 3 | +0,015 [+0,013 ; +0,017] | +0,0165 / +0,0169 / +0,0106 | +0,0106 | +0,0169 | 3 sur 3 | 0,0024 | 0,0025 | non |
| `han_2_pp_loops` − `gat_2` | 3 | −0,012 [−0,013 ; −0,010] | −0,0129 / −0,0104 / −0,0114 | −0,0129 | −0,0104 | 3 sur 3 | 0,0024 | 0,0016 | non |
| `han_2_pp_gathp` − `gat_2` | 3 | −0,020 [−0,022 ; −0,018] | −0,0179 / −0,0227 / −0,0186 | −0,0227 | −0,0179 | 3 sur 3 | 0,0023 | 0,0016 | non |
| `han_2_ga` − `gat_3` | 3 | −0,019 [−0,021 ; −0,017] | −0,0148 / −0,0226 / −0,0198 | −0,0226 | −0,0148 | 3 sur 3 | 0,0026 | 0,0036 | non |

Hors de ces tableaux : les écarts de fitness de la recherche de configuration (validation, deux graines, sans intervalle) et les écarts par sous-groupe de la phase 10.

## 6. Coût des contrôles

| Modèle | Graines | Durée totale (min) | Par entraînement (min) | Époques | Époque retenue | Époque (s) | Pic de mémoire (Gio) |
|---|---|---|---|---|---|---|---|
| `mlp_embeddings_6` | 5 | 0,9 | 0,2 | 29,0 | 25,6 | — | — |
| `gat_3_nocounts` | 5 | 100,4 | 20,1 | 17,0 | 13,0 | 61,6 | 7,4 |
| `gat_3_cited` | 3 | 80,5 | 26,8 | 25,0 | 24,0 | 57,0 | 7,4 |
| `gat_3_citing` | 3 | 25,1 | 8,4 | 7,7 | 3,7 | 55,6 | 7,4 |
| `gat_3_cited_noedge` | 3 | 93,2 | 31,1 | 20,7 | 16,7 | 79,9 | 7,4 |
| `gat_3_cited_nociting` | 3 | 201,8 | 67,3 | 22,0 | 18,0 | 142,2 | 10,4 |
| `gat_0_nocounts` | 5 | 0,6 | 0,1 | 11,4 | 7,4 | 0,5 | 1,4 |

Durée annoncée avant le lancement : 5,2 heures attendues, 6,7 au pire pour les contrôles 1 à 3 ; 3,4 attendues, 4,2 au pire pour le contrôle 5. Durée d'entraînement mesurée : 8,38 heures. Contrôle 6, annoncé avant son lancement : 15 minutes attendues, 30 au pire, rapport compris ; entraînement mesuré : 0,8 minutes.
