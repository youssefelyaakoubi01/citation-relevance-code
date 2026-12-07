# Phase 8b — diagnostics du HAN

Rapport généré par `citation_relevance.eval.report_han_diagnostics` le 2026-11-30 12:59:40 UTC, à partir des scores de `data/processed/pilot_scores/` et de `han/diagnostics.json`. Aucun modèle n'est réentraîné pour produire ce rapport.

Objet : expliquer l'écart entre le HAN « P-P seul » et le GAT à 2 sauts, mesuré en phase 8 sur les mêmes citations. Graines [0, 1, 2] pour tous les modèles ; lot de 2048 ; ensemble principal ; écarts par bootstrap apparié sur les articles citants du test (1000 tirages, intervalles à 95 %, « n.s. » : l'intervalle contient zéro). **Toutes les décisions ont été prises sur la validation**, avec des règles fixées avant le lancement.

## Conclusions

- Écart entre « P-P seul » et le GAT à 2 sauts : −0,021 [−0,024 ; −0,019] sur le test ; −0,0233 en validation (0,7318 contre 0,7551). Seuil de la moitié de l'écart, en validation : 0,7434.
- **A, auto-boucles** : validation 0,7425, seuil non atteint (manqué de 0,0009, pour un écart-type entre graines de 0,0039 ; la règle fixée d'avance est appliquée telle quelle) ; 46 % de l'écart comblé en validation, 46 % sur le test [39 % ; 53 %] ; A − « P-P seul » : +0,010 [+0,008 ; +0,012].
- **H, hyperparamètres du GAT** : validation 0,7345, seuil non atteint ; **part de l'écart due aux hyperparamètres : 7 % sur le test [1 % ; 14 %], 12 % en validation** ; H − « P-P seul » : +0,002 [+0,000 ; +0,003] ; H − GAT : −0,020 [−0,022 ; −0,018].
- **B, softmax commun** : lancé, ni A ni H n'ayant atteint le seuil ; validation 0,7472, seuil atteint ; 66 % de l'écart comblé en validation, 69 % sur le test [63 % ; 75 %] ; B − GAT : −0,007 [−0,008 ; −0,005]. Aucun autre test d'architecture n'a été fait ensuite.
- **Profondeur 0** : `han_0` − `gat_0` = −0,001 [−0,003 ; −0,000] ; apport du graphe du HAN retenu recalculé sur `han_0` : +0,018 [+0,016 ; +0,021] (contre +0,017 [+0,015 ; +0,019] sur `gat_0`).
- **Voisins les plus proches, 1 saut** : validation 0,7297 contre 0,7278 pour `han_1` (écart +0,0019, tolérance entre graines 0,0022) : pas de suite à 2 sauts. Sur le test : +0,003 [+0,002 ; +0,005].
- `han_2` reste le HAN de référence : aucune de ces variantes ne le remplace.

## Différences entre le GAT et le HAN « P-P seul » dans le code

Identique des deux côtés : les mini-lots (même échantillonnage, mêmes graines), la projection des embeddings, le classifieur d'arête, la boucle d'entraînement, 8 têtes concaténées, pas de dropout, attention statique, connexion résiduelle externe, même transformation du message dans les deux sens de citation.

| # | Différence | GAT | HAN « P-P seul » |
|---|---|---|---|
| 1 | **Auto-boucles** | `GATConv(add_self_loops=True)` : le nœud est l'un de ses propres voisins | aucune : le vecteur du nœud n'entre pas dans l'agrégation (son terme d'attention est le même pour tous ses voisins et s'annule presque dans le softmax) ; il n'est gardé que par la connexion résiduelle externe |
| 2 | **Sens des citations** | un seul softmax sur références, citants et le nœud lui-même ; le sens est un attribut d'arête qui ne modifie que le logit (un décalage par tête et par sens) | deux relations, chacune avec ses vecteurs d'attention et son propre softmax |
| 3 | **Agrégation entre relations** | aucune | attention sémantique : un poids par relation pour tout le mini-lot, le même pour tous les nœuds et toutes les têtes (comme dans l'article, éq. 7) |
| 4 | **Résiduelle et activation** | `h + ELU(sortie)` : mise à jour de signe quelconque | ReLU dans `HANConv`, par relation, avant le mélange : mise à jour toujours positive ou nulle |
| 5 | **Normalisation** | aucune couche de normalisation ; biais après l'agrégation | aucune couche de normalisation ; biais dans la projection seulement |
| 6 | **Hyperparamètres** | pas 0,00262, régularisation 0.0001, classifieur 256 (recherche à 2 sauts) | pas 0,00287, régularisation 1e-05, classifieur 128 (recherche à 1 saut, sur le HAN complet) |

Taille cachée, nombre de têtes et dropout sont les mêmes dans les deux recherches. La ligne 6 n'est pas une différence d'architecture : l'écart mesuré en phase 8 la contient, et le contrôle H la mesure.

**Voisins par méta-chemin dans l'article d'origine.** Wang et al. (2019) incluent le nœud dans ses propres voisins : « Note that the node's neighbors includes itself » (définition 3.3), et l'attention entre voisins est calculée sur « the meta-path based neighbors of node i (include itself) » (section 4.1). `HANConv` de PyG n'ajoute pas d'auto-boucle : notre HAN s'écartait de l'article sur ce point, que la variante A corrige.

## Relations vides : décalage entre l'entraînement et la validation

Sans auto-boucle, une relation qui n'apporte aucun message à un nœud rend un vecteur nul, et le poids de cette relation, fixé pour tout le mini-lot, est perdu pour ce nœud. Extrémités des arêtes de l'ensemble principal, dans la vue de leur split (structure du graphe seulement, aucun label) :

| | Entraînement | Validation | Écart |
|---|---|---|---|
| Arêtes de l'ensemble principal | 371103 | 68018 |  |
| Citants sans aucun citant visible (relation « cité par » vide) | 46,6 % | 80,4 % | +33,8 points |
| Citants avec un seul citant visible | 15,9 % | 8,8 % | −7,2 points |
| Citants sans aucune référence visible | 0,0 % | 0,0 % | +0,0 points |
| Cités sans aucune référence visible (relation « références » vide) | 10,5 % | 8,1 % | −2,4 points |
| Cités sans aucun citant visible | 0,0 % | 0,0 % | +0,0 points |
| Références visibles du citant, médiane | 43 | 49 |  |
| Citants visibles du cité, médiane | 18 | 16 |  |

Un article citant de la validation est plus récent que ceux de l'entraînement : il a rarement déjà un citant dans la vue. Le HAN voit donc en validation beaucoup plus de citants dont la relation « cité par » est vide qu'à l'entraînement ; le GAT renormalise son attention sur les voisins présents et sur le nœud lui-même.

## Profondeur 0 avec les hyperparamètres du HAN

`han_0` est le même code que `gat_0` (projection et classifieur, aucun passage de messages) avec les hyperparamètres du HAN : leur écart ne vient que des hyperparamètres.

| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| Profondeur 0, hyperparamètres du GAT (`gat_0`) | 0,7202 ± 0,0033 | **0,708 ± 0,003** | [0,701 ; 0,715] | 0,832 ± 0,004 | 0,692 ± 0,003 | 0,601 ± 0,002 |
| Profondeur 0, hyperparamètres du HAN (`han_0`) | 0,7179 ± 0,0014 | **0,707 ± 0,001** | [0,700 ; 0,714] | 0,829 ± 0,001 | 0,692 ± 0,001 | 0,599 ± 0,001 |

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| `han_0` − `gat_0` | −0,001 [−0,003 ; −0,000] | −0,003 [−0,004 ; −0,002] | +0,001 [−0,002 ; +0,003] (n.s.) | −0,001 [−0,004 ; +0,001] (n.s.) |

**Apport du graphe du HAN**, recalculé sur `han_0` (mêmes hyperparamètres des deux côtés), à côté de l'ancien calcul sur `gat_0` :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| HAN complet, 1 saut − `han_0` | +0,013 [+0,011 ; +0,015] | +0,015 [+0,012 ; +0,017] | +0,009 [+0,005 ; +0,014] | +0,015 [+0,012 ; +0,018] |
| HAN complet, 1 saut − `gat_0` (ancien calcul) | +0,012 [+0,010 ; +0,014] | +0,012 [+0,009 ; +0,014] | +0,010 [+0,006 ; +0,014] | +0,014 [+0,011 ; +0,017] |
| HAN complet, 2 sauts − `han_0` | +0,018 [+0,016 ; +0,021] | +0,018 [+0,016 ; +0,021] | +0,014 [+0,009 ; +0,019] | +0,023 [+0,019 ; +0,027] |
| HAN complet, 2 sauts − `gat_0` (ancien calcul) | +0,017 [+0,015 ; +0,019] | +0,015 [+0,013 ; +0,018] | +0,015 [+0,010 ; +0,019] | +0,022 [+0,018 ; +0,025] |
| HAN « P-P seul » − `han_0` | +0,018 [+0,016 ; +0,021] | +0,017 [+0,014 ; +0,019] | +0,015 [+0,010 ; +0,020] | +0,023 [+0,019 ; +0,027] |
| HAN « P-P seul » − `gat_0` (ancien calcul) | +0,017 [+0,014 ; +0,019] | +0,014 [+0,011 ; +0,016] | +0,016 [+0,011 ; +0,020] | +0,021 [+0,017 ; +0,025] |
| Pour comparaison : GAT, 2 sauts − `gat_0` | +0,038 [+0,035 ; +0,041] | +0,031 [+0,028 ; +0,034] | +0,034 [+0,028 ; +0,041] | +0,049 [+0,045 ; +0,054] |

## Écart entre « P-P seul » et le GAT, 2 sauts

Règle : une variante comble la moitié de l'écart si sa métrique principale en validation atteint 0,7434 = 0,7318 + 0,5 × (0,7551 − 0,7318). A et H sont lancés sans condition ; B seulement si ni A ni H n'atteignent ce seuil, et rien d'autre ensuite.

- **A** : une auto-boucle dans chaque relation de citation, ajoutée dans le modèle ; mêmes mini-lots que « P-P seul ».
- **H** : « P-P seul » sans aucun changement d'architecture, avec les hyperparamètres du GAT ; contrôle de la ligne 6.
- **B** : A, avec un seul softmax par nœud sur les arêtes des deux relations à la place d'un softmax par relation suivi de l'attention sémantique (lignes 2 et 3).

| Modèle | Hyperparamètres | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue | Durée des entraînements | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HAN « P-P seul » | HAN | 0,7318 ± 0,0025 | **0,725 ± 0,002** | [0,719 ; 0,731] | 0,846 ± 0,002 | 0,707 ± 0,005 | 0,622 ± 0,001 | 902559 | 25,0 s | 10,3 | 20,1 min | 4,1 Gio |
| A. « P-P seul » + auto-boucles | HAN | 0,7425 ± 0,0039 | **0,735 ± 0,002** | [0,728 ; 0,741] | 0,855 ± 0,004 | 0,718 ± 0,005 | 0,632 ± 0,004 | 902559 | 25,1 s | 12,7 | 23,4 min | 4,5 Gio |
| H. « P-P seul », hyperparamètres du GAT | GAT | 0,7345 ± 0,0031 | **0,727 ± 0,002** | [0,720 ; 0,733] | 0,847 ± 0,003 | 0,709 ± 0,004 | 0,624 ± 0,001 | 902559 | 25,0 s | 10,3 | 20,0 min | 4,1 Gio |
| B. « P-P seul » + auto-boucles + softmax commun | HAN | 0,7472 ± 0,0021 | **0,740 ± 0,002** | [0,734 ; 0,746] | 0,859 ± 0,001 | 0,716 ± 0,005 | 0,644 ± 0,004 | 902559 | 24,8 s | 11,3 | 21,2 min | 4,9 Gio |
| GAT, 2 sauts | GAT | 0,7551 ± 0,0009 | **0,746 ± 0,002** | [0,740 ; 0,752] | 0,863 ± 0,002 | 0,726 ± 0,004 | 0,650 ± 0,003 | 902559 | 29,9 s | 9,0 | 21,7 min | 4,8 Gio |

| Variante | Validation | Seuil | Atteint | Part de l'écart comblée, validation | Part de l'écart comblée, test | Intervalle à 95 % |
|---|---|---|---|---|---|---|
| A. « P-P seul » + auto-boucles | 0,7425 | 0,7434 | non | 46 % | 46 % | [39 % ; 53 %] |
| H. « P-P seul », hyperparamètres du GAT | 0,7345 | 0,7434 | non | 12 % | 7 % | [1 % ; 14 %] |
| B. « P-P seul » + auto-boucles + softmax commun | 0,7472 | 0,7434 | oui | 66 % | 69 % | [63 % ; 75 %] |

Part comblée = (variante − « P-P seul ») / (GAT − « P-P seul ») ; sur le test, l'intervalle est celui du rapport calculé sur chaque tirage du bootstrap. **La part de H est celle des hyperparamètres dans l'écart de la phase 8.**

Écarts sur le test, mêmes graines, bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| « P-P seul » − GAT (écart à expliquer) | −0,021 [−0,024 ; −0,019] | −0,017 [−0,020 ; −0,015] | −0,019 [−0,024 ; −0,014] | −0,028 [−0,032 ; −0,024] |
| A − « P-P seul » | +0,010 [+0,008 ; +0,012] | +0,009 [+0,007 ; +0,011] | +0,011 [+0,007 ; +0,015] | +0,010 [+0,007 ; +0,013] |
| A − GAT | −0,012 [−0,013 ; −0,010] | −0,008 [−0,010 ; −0,006] | −0,008 [−0,012 ; −0,004] | −0,018 [−0,022 ; −0,015] |
| H − « P-P seul » | +0,002 [+0,000 ; +0,003] | +0,001 [−0,000 ; +0,003] (n.s.) | +0,002 [−0,001 ; +0,005] (n.s.) | +0,002 [−0,001 ; +0,004] (n.s.) |
| H − GAT | −0,020 [−0,022 ; −0,018] | −0,016 [−0,019 ; −0,014] | −0,017 [−0,022 ; −0,012] | −0,026 [−0,031 ; −0,022] |
| B − « P-P seul » | +0,015 [+0,013 ; +0,017] | +0,014 [+0,012 ; +0,016] | +0,009 [+0,004 ; +0,013] | +0,022 [+0,018 ; +0,026] |
| B − GAT | −0,007 [−0,008 ; −0,005] | −0,003 [−0,005 ; −0,002] | −0,010 [−0,013 ; −0,007] | −0,006 [−0,009 ; −0,004] |
| B − A | +0,005 [+0,003 ; +0,007] | +0,005 [+0,003 ; +0,006] | −0,002 [−0,005 ; +0,002] (n.s.) | +0,012 [+0,009 ; +0,015] |

## Un saut : « P-P seul » et voisins les plus proches

`han_1_nearest` est le HAN complet où les 20 voisins de P-S-P et P-T-P sont les plus proches par similarité cosinus des embeddings SPECTER2, parmi les articles visibles à la vue, au lieu d'être tirés au hasard ; P-A-P est inchangé. Les embeddings et les liens article-revue ou article-topic ne dépendent d'aucun label.

| Vue | Méta-chemin | Arêtes, tirage au hasard | Arêtes, plus proches | Cosinus moyen, hasard | Cosinus moyen, plus proches |
|---|---|---|---|---|---|
| train | P-S-P | 6472196 | 6472196 | 0,850 | 0,899 |
| train | P-T-P | 7837230 | 7837230 | 0,866 | 0,938 |
| val | P-S-P | 6917896 | 6917896 | 0,850 | 0,899 |
| val | P-T-P | 8340704 | 8340704 | 0,867 | 0,938 |
| test | P-S-P | 7603714 | 7603714 | 0,850 | 0,900 |
| test | P-T-P | 9174378 | 9174378 | 0,867 | 0,939 |

| Modèle | Hyperparamètres | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue | Durée des entraînements | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HAN complet, 1 saut | HAN | 0,7278 ± 0,0022 | **0,720 ± 0,003** | [0,713 ; 0,726] | 0,843 ± 0,004 | 0,702 ± 0,003 | 0,615 ± 0,006 | 335840 | 9,1 s | 9,0 | 6,6 min | 3,6 Gio |
| HAN « P-P seul », 1 saut | HAN | 0,7264 ± 0,0035 | **0,717 ± 0,003** | [0,711 ; 0,724] | 0,839 ± 0,003 | 0,700 ± 0,004 | 0,612 ± 0,002 | 145640 | 3,8 s | 14,3 | 3,8 min | 2,0 Gio |
| HAN complet, voisins les plus proches, 1 saut | HAN | 0,7297 ± 0,0017 | **0,723 ± 0,002** | [0,717 ; 0,729] | 0,845 ± 0,002 | 0,705 ± 0,006 | 0,620 ± 0,004 | 335840 | 8,4 s | 9,7 | 6,4 min | 3,4 Gio |
| GAT, 1 saut | GAT | 0,7506 ± 0,0035 | **0,741 ± 0,002** | [0,734 ; 0,747] | 0,865 ± 0,001 | 0,719 ± 0,004 | 0,639 ± 0,003 | 145640 | 4,2 s | 11,7 | 3,6 min | 2,0 Gio |

Règle : la variante passe à 2 sauts si elle dépasse `han_1` en validation de plus que la tolérance entre graines (le plus grand des deux écarts-types). Écart +0,0019, tolérance 0,0022 : **pas de suite à 2 sauts**.

Écarts sur le test, mêmes graines, bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Apport des métadonnées à 1 saut : HAN complet − « P-P seul » | +0,003 [+0,001 ; +0,005] | +0,004 [+0,002 ; +0,006] | +0,001 [−0,002 ; +0,005] (n.s.) | +0,003 [−0,000 ; +0,006] (n.s.) |
| Voisins les plus proches − HAN complet | +0,003 [+0,002 ; +0,005] | +0,002 [+0,000 ; +0,003] | +0,003 [−0,000 ; +0,006] (n.s.) | +0,005 [+0,003 ; +0,007] |
| Voisins les plus proches − « P-P seul » | +0,006 [+0,004 ; +0,008] | +0,006 [+0,004 ; +0,008] | +0,005 [+0,001 ; +0,008] | +0,008 [+0,005 ; +0,011] |
| « P-P seul » − GAT, 1 saut | −0,024 [−0,026 ; −0,021] | −0,025 [−0,028 ; −0,023] | −0,018 [−0,023 ; −0,013] | −0,027 [−0,031 ; −0,023] |

Poids de l'attention sémantique appliqués à la dernière couche, sur la validation (moyenne des mini-lots ; moyenne ± écart-type entre graines) :

| Modèle | références (P-P) | cité par (P-P) | P-A-P | P-S-P | P-T-P |
|---|---|---|---|---|---|
| HAN complet, 1 saut | 0,377 ± 0,040 | 0,164 ± 0,007 | 0,191 ± 0,012 | 0,161 ± 0,019 | 0,106 ± 0,018 |
| HAN complet, voisins les plus proches, 1 saut | 0,356 ± 0,009 | 0,139 ± 0,009 | 0,152 ± 0,014 | 0,131 ± 0,009 | 0,223 ± 0,018 |

## Durées et mémoire

Durée annoncée avant le lancement : 1,8 heure attendue, 3,7 au pire. **Consommé : 1,28 heure** de calcul sur le GPU (entraînements et construction des voisins les plus proches, 1,3 min).

| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |
|---|---|---|---|---|---|
| Profondeur 0, hyperparamètres du HAN (`han_0`) | 3 | 0,4 min | 0,5 s | 1,4 Gio | 2048 |
| `han_2_pp_loops` : A. « P-P seul » + auto-boucles | 3 | 23,4 min | 25,1 s | 4,5 Gio | 2048 |
| `han_2_pp_gathp` : H. « P-P seul », hyperparamètres du GAT | 3 | 20,0 min | 25,0 s | 4,1 Gio | 2048 |
| `han_2_pp_joint` : B. « P-P seul » + auto-boucles + softmax commun | 3 | 21,2 min | 24,8 s | 4,9 Gio | 2048 |
| `han_1_pp` : HAN « P-P seul », 1 saut | 3 | 3,8 min | 3,8 s | 2,0 Gio | 2048 |
| `han_1_nearest` : HAN complet, voisins les plus proches, 1 saut | 3 | 6,4 min | 8,4 s | 3,4 Gio | 2048 |

Plafond de mémoire GPU : 19 Gio, vérifiés libres avant chaque étape. Les embeddings de tous les articles restent sur le GPU et sont compris dans les pics.

## Référence

Wang, X. et al. (2019). *Heterogeneous Graph Attention Network*. The World Wide Web Conference (WWW '19). arXiv:1903.07293.
