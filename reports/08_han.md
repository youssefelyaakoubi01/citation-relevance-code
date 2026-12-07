# Phase 8 — HAN

Rapport généré par `citation_relevance.eval.report_han` le 2026-11-30 13:00:06 UTC, à partir des scores de `data/processed/pilot_scores/`. Aucun modèle n'est réentraîné pour produire ce rapport.

## Alertes

- **Le HAN retenu est sous le GAT retenu `gat_3` : −0,023 [−0,025 ; −0,020].**
- **L'apport des métadonnées n'est pas significatif sur la métrique principale : +0,000 [−0,002 ; +0,002] (n.s.).**

## Modèle et protocole

- **Encodeur** : embeddings SPECTER2 normalisés, projetés à la taille cachée (comme le GAT) ; une couche `HANConv` par saut, avec connexion résiduelle, sur les articles reliés par cinq relations : P-P en deux relations (« références » : un article reçoit de ses références ; « cité par » : il reçoit des articles qui le citent), P-A-P, P-S-P et P-T-P (plafonnés à 20 voisins en phase 5).
- **Classifieur d'arête** : le même que le GAT, sur [h_citant, h_cité, |différence|, produit, onze caractéristiques].
- **Profondeur 0** : `gat_0` de la phase 7 (même projection, même classifieur, aucun passage de messages), réutilisé comme point de comparaison ; il a les hyperparamètres du GAT.
- **« P-P seul »** : le même HAN privé de P-A-P, P-S-P et P-T-P. Apport des métadonnées = HAN complet − « P-P seul ».
- **Visibilité** : passage de messages sur la vue du split, méta-chemins compris. **Mini-lots** : toutes les références sortantes des deux extrémités ; citations entrantes et méta-chemins échantillonnés.
- **Ensemble principal** : supervision sur le train de l'ensemble principal, arrêt anticipé et sélection sur sa validation, métriques sur son test ; chaque modèle attribue un score à toutes les arêtes de val et de test.
- **Évaluation** : classe à détecter = référence non pertinente ; métrique principale = moyenne des trois AUC-PR ; bootstrap apparié sur les articles citants, 1000 tirages, intervalles à 95 %. Niveau du hasard : 0,148 (`facile` 0,147, `dur` 0,150, `tres_dur` 0,148).

## Résultats sur le test, ensemble principal

HAN retenu : **`han_2`** (HAN, 2 sauts), 5 graines.

| Modèle | Graines | Métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|
| **HAN, 2 sauts** | 5 | **0,727 ± 0,003** | [0,720 ; 0,733] | 0,849 ± 0,004 [0,843 ; 0,855] | 0,707 ± 0,003 [0,692 ; 0,721] | 0,624 ± 0,003 [0,614 ; 0,634] |
| GAT, 3 sauts | 5 | **0,749 ± 0,003** | [0,744 ; 0,755] | 0,870 ± 0,004 [0,865 ; 0,876] | 0,725 ± 0,005 [0,710 ; 0,738] | 0,654 ± 0,003 [0,644 ; 0,663] |
| MLP embeddings + 11 car. | 5 | **0,717 ± 0,002** | [0,711 ; 0,724] | 0,839 ± 0,001 [0,833 ; 0,846] | 0,696 ± 0,004 [0,682 ; 0,712] | 0,617 ± 0,001 [0,605 ; 0,627] |
| Gradient boosting, 11 car. (référence) | 5 | **0,666 ± 0,000** | [0,659 ; 0,674] | 0,812 ± 0,000 [0,804 ; 0,820] | 0,649 ± 0,001 [0,633 ; 0,666] | 0,538 ± 0,000 [0,526 ; 0,549] |
| MLP cité seul (plancher) | 5 | **0,171 ± 0,001** | [0,169 ; 0,175] | 0,180 ± 0,005 [0,175 ; 0,185] | 0,170 ± 0,003 [0,164 ; 0,177] | 0,164 ± 0,002 [0,161 ; 0,167] |
| Hasard |  | 0,148 |  | 0,147 | 0,150 | 0,148 |

![HAN, GAT et modèles sans graphe](figures/08_main_metric.png)

### AUC-ROC

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| HAN, 2 sauts | 0,957 ± 0,001 | 0,901 ± 0,002 | 0,869 ± 0,001 | 0,909 ± 0,001 |
| GAT, 3 sauts | 0,963 ± 0,002 | 0,907 ± 0,002 | 0,876 ± 0,001 | 0,915 ± 0,001 |
| MLP embeddings + 11 car. | 0,956 ± 0,001 | 0,898 ± 0,002 | 0,871 ± 0,001 | 0,908 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,949 ± 0,000 | 0,882 ± 0,000 | 0,852 ± 0,000 | 0,895 ± 0,000 |
| MLP cité seul (plancher) | 0,558 ± 0,003 | 0,542 ± 0,004 | 0,534 ± 0,002 | 0,545 ± 0,002 |

### F1 au seuil choisi sur la validation

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| HAN, 2 sauts | 0,766 ± 0,005 | 0,642 ± 0,005 | 0,574 ± 0,003 | 0,661 ± 0,003 |
| GAT, 3 sauts | 0,785 ± 0,005 | 0,659 ± 0,006 | 0,595 ± 0,003 | 0,680 ± 0,003 |
| MLP embeddings + 11 car. | 0,762 ± 0,001 | 0,639 ± 0,004 | 0,574 ± 0,003 | 0,658 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,745 ± 0,000 | 0,600 ± 0,002 | 0,533 ± 0,001 | 0,626 ± 0,001 |
| MLP cité seul (plancher) | 0,260 ± 0,002 | 0,263 ± 0,004 | 0,261 ± 0,001 | 0,261 ± 0,002 |

### Précision parmi les k références les plus suspectes de chaque article

| Modèle | facile | dur | tres_dur | Moyenne |
|---|---|---|---|---|
| HAN, 2 sauts | 0,821 ± 0,005 | 0,765 ± 0,009 | 0,653 ± 0,004 | 0,746 ± 0,004 |
| GAT, 3 sauts | 0,839 ± 0,005 | 0,781 ± 0,005 | 0,662 ± 0,002 | 0,761 ± 0,003 |
| MLP embeddings + 11 car. | 0,823 ± 0,002 | 0,765 ± 0,002 | 0,656 ± 0,001 | 0,748 ± 0,001 |
| Gradient boosting, 11 car. (référence) | 0,807 ± 0,001 | 0,750 ± 0,001 | 0,628 ± 0,001 | 0,728 ± 0,000 |
| MLP cité seul (plancher) | 0,298 ± 0,005 | 0,330 ± 0,009 | 0,240 ± 0,004 | 0,289 ± 0,006 |

## Écarts du HAN, bootstrap apparié

Écart = HAN retenu − modèle comparé, sur les mêmes tirages ; « n.s. » : l'intervalle contient zéro.

| HAN retenu moins | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| GAT, 3 sauts | −0,023 [−0,025 ; −0,020] | −0,021 [−0,024 ; −0,019] | −0,017 [−0,023 ; −0,013] | −0,030 [−0,034 ; −0,025] |
| MLP embeddings + 11 car. | +0,009 [+0,007 ; +0,012] | +0,010 [+0,007 ; +0,013] | +0,011 [+0,005 ; +0,017] | +0,008 [+0,003 ; +0,012] |
| Gradient boosting, 11 car. (référence) | +0,060 [+0,056 ; +0,064] | +0,037 [+0,033 ; +0,041] | +0,058 [+0,049 ; +0,065] | +0,086 [+0,079 ; +0,093] |
| MLP cité seul (plancher) | +0,555 [+0,549 ; +0,562] | +0,669 [+0,660 ; +0,677] | +0,537 [+0,523 ; +0,551] | +0,460 [+0,450 ; +0,471] |

## Ablation des profondeurs

Configuration retenue par la recherche, graines [0, 1, 2] pour chaque profondeur. Même règle que pour le GAT, sur la validation seule : meilleure moyenne ; à écart inférieur à l'écart-type entre graines, la plus faible. **Profondeur retenue : 2** (meilleure moyenne en validation : profondeur 2 ; tolérance 0,0024).

| Profondeur | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | GAT à la même profondeur, test | HAN − GAT à la même profondeur |
|---|---|---|---|---|---|---|---|---|
| 0 (`gat_0`) | 0,7202 ± 0,0033 | **0,708 ± 0,003** | [0,701 ; 0,715] | 0,832 ± 0,004 | 0,692 ± 0,003 | 0,601 ± 0,002 |  |  |
| 1 | 0,7278 ± 0,0022 | **0,720 ± 0,003** | [0,713 ; 0,726] | 0,843 ± 0,004 | 0,702 ± 0,003 | 0,615 ± 0,006 | 0,741 ± 0,002 | −0,021 [−0,023 ; −0,018] |
| 2 (retenue) | 0,7336 ± 0,0024 | **0,725 ± 0,001** | [0,718 ; 0,731] | 0,847 ± 0,003 | 0,706 ± 0,002 | 0,623 ± 0,002 | 0,746 ± 0,002 | −0,021 [−0,024 ; −0,019] |
| 3 | 0,7332 ± 0,0015 | **0,725 ± 0,003** | [0,719 ; 0,732] | 0,845 ± 0,004 | 0,709 ± 0,002 | 0,622 ± 0,005 | 0,750 ± 0,004 | −0,025 [−0,028 ; −0,023] |

**Apport du graphe** : profondeur retenue − profondeur 0, mêmes graines, bootstrap apparié.

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| HAN, profondeur 2 − profondeur 0 | +0,017 [+0,015 ; +0,019] | +0,015 [+0,013 ; +0,018] | +0,015 [+0,010 ; +0,019] | +0,022 [+0,018 ; +0,025] |

Coût par profondeur (moyenne des graines) :

| Profondeur | Lot | Nœuds par mini-lot | Arêtes de messages par mini-lot | Durée d'une époque | Époque retenue | Durée d'un entraînement | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | 193872 | 335840 | 9 s | 9,0 | 2,2 min | 3,6 Gio |
| 2 | 2048 | 386706 | 4390385 | 117 s | 10,7 | 33,2 min | 10,3 Gio |
| 3 | 2048 | 392790 | 5998037 | 174 s | 9,3 | 48,2 min | 15,3 Gio |

## Variante « P-P seul » : apport des métadonnées et écart entre « P-P seul » et le GAT

À la profondeur retenue (2), mêmes graines [0, 1, 2], même lot, même configuration.

| Modèle | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | Arêtes de messages par mini-lot | Durée d'une époque | Pic de mémoire GPU |
|---|---|---|---|---|---|---|---|---|---|
| HAN complet | 0,7336 ± 0,0024 | **0,725 ± 0,001** | [0,718 ; 0,731] | 0,847 ± 0,003 | 0,706 ± 0,002 | 0,623 ± 0,002 | 4390385 | 117 s | 10,3 Gio |
| HAN « P-P seul » | 0,7318 ± 0,0025 | **0,725 ± 0,002** | [0,719 ; 0,731] | 0,846 ± 0,002 | 0,707 ± 0,005 | 0,622 ± 0,001 | 902559 | 25 s | 4,1 Gio |
| GAT, 2 sauts | 0,7551 ± 0,0009 | **0,746 ± 0,002** | [0,740 ; 0,752] | 0,863 ± 0,002 | 0,726 ± 0,004 | 0,650 ± 0,003 | 902559 | 30 s | 4,8 Gio |

Écarts sur le test, mêmes graines, bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| **Apport des métadonnées** : HAN complet − « P-P seul » | +0,000 [−0,002 ; +0,002] (n.s.) | +0,001 [−0,001 ; +0,003] (n.s.) | −0,001 [−0,005 ; +0,003] (n.s.) | +0,000 [−0,003 ; +0,003] (n.s.) |
| **Écart entre « P-P seul » et le GAT** : « P-P seul » − GAT à 2 sauts | −0,021 [−0,024 ; −0,019] | −0,017 [−0,020 ; −0,015] | −0,019 [−0,024 ; −0,014] | −0,028 [−0,032 ; −0,024] |
| HAN complet − GAT à 2 sauts | −0,021 [−0,024 ; −0,019] | −0,016 [−0,019 ; −0,013] | −0,020 [−0,025 ; −0,014] | −0,028 [−0,032 ; −0,024] |

« P-P seul » et le GAT n'utilisent que les citations, sur les mêmes mini-lots. Leur écart réunit les différences d'architecture (deux relations avec leur propre attention et une attention sémantique, sans auto-boucle, contre une seule couche d'attention avec le sens de la citation en attribut d'arête) et celle des hyperparamètres, chaque modèle ayant ceux de sa propre recherche ; `reports/08b_han_diagnostics.md` en mesure les parts. Le troisième écart est la somme des deux premiers.

## Attention au niveau des méta-chemins

Dans `HANConv` (PyG), le poids d'un méta-chemin est calculé **une fois par mini-lot** : les scores sont moyennés sur tous les nœuds du lot avant le softmax. Tous les nœuds d'un mini-lot combinent donc leurs méta-chemins avec les mêmes poids.

Poids appliqués par `han_2` sur le test (moyenne des mini-lots ; moyenne ± écart-type entre graines) :

| Couche | cité par (P-P) | références (P-P) | P-A-P | P-S-P | P-T-P |
|---|---|---|---|---|---|
| couche 1 | 0,220 ± 0,058 | 0,403 ± 0,097 | 0,175 ± 0,021 | 0,156 ± 0,042 | 0,047 ± 0,045 |
| couche 2 | 0,204 ± 0,032 | 0,371 ± 0,098 | 0,166 ± 0,021 | 0,151 ± 0,026 | 0,109 ± 0,041 |

Poids appliqués par `han_2_pp` sur le test (moyenne des mini-lots ; moyenne ± écart-type entre graines) :

| Couche | cité par (P-P) | références (P-P) |
|---|---|---|
| couche 1 | 0,451 ± 0,018 | 0,549 ± 0,018 |
| couche 2 | 0,421 ± 0,054 | 0,579 ± 0,054 |

**Par catégorie.** Diagnostic par nœud : le poids que la dernière couche donnerait à chaque méta-chemin pour chacune des deux extrémités d'une arête, avec la même formule mais sans la moyenne sur le lot. Ce n'est pas le poids appliqué. Test de l'ensemble principal, `han_2`, moyenne des graines :

| Catégorie | Arêtes | Extrémité | cité par (P-P) | références (P-P) | P-A-P | P-S-P | P-T-P | Somme des métadonnées |
|---|---|---|---|---|---|---|---|---|
| facile | vraies références | citant | 0,490 | 0,108 | 0,164 | 0,140 | 0,098 | 0,402 |
| facile | vraies références | cité | 0,210 | 0,298 | 0,205 | 0,190 | 0,097 | 0,492 |
| facile | négatifs | citant | 0,486 | 0,108 | 0,167 | 0,140 | 0,099 | 0,406 |
| facile | négatifs | cité | 0,217 | 0,296 | 0,210 | 0,186 | 0,091 | 0,486 |
| dur | vraies références | citant | 0,441 | 0,163 | 0,169 | 0,140 | 0,088 | 0,397 |
| dur | vraies références | cité | 0,222 | 0,293 | 0,171 | 0,223 | 0,090 | 0,485 |
| dur | négatifs | citant | 0,440 | 0,164 | 0,169 | 0,142 | 0,086 | 0,396 |
| dur | négatifs | cité | 0,227 | 0,274 | 0,176 | 0,231 | 0,092 | 0,499 |
| tres_dur | vraies références | citant | 0,450 | 0,157 | 0,162 | 0,147 | 0,084 | 0,393 |
| tres_dur | vraies références | cité | 0,222 | 0,264 | 0,173 | 0,243 | 0,096 | 0,513 |
| tres_dur | négatifs | citant | 0,452 | 0,159 | 0,160 | 0,145 | 0,084 | 0,389 |
| tres_dur | négatifs | cité | 0,221 | 0,269 | 0,172 | 0,241 | 0,096 | 0,510 |

**Poids et contribution.** À la dernière couche, les trois méta-chemins de métadonnées reçoivent ensemble un poids de 0,425 sur le test. L'apport mesuré des métadonnées (HAN complet − « P-P seul ») est de +0,000 [−0,002 ; +0,002] (n.s.) sur la métrique principale. Un poids élevé ne prouve pas une contribution : seul l'écart mesuré par la variante le dit.

## Attention entre voisins sur la relation « références »

Poids que l'article citant accorde à chacune de ses références à la dernière couche (moyenne des têtes). Dans le HAN, l'attention de cette relation ne porte que sur les références de l'article : les poids somment à 1 sur sa liste, et l'attention relative vaut le poids multiplié par le nombre de références (1 = attention uniforme). Cette attention a la même forme que celle du GAT d'origine (un terme du nœud qui regarde, un terme du voisin) : elle est statique au sens de Brody, Alon et Yahav (2022). Le poids seul comme détecteur, dans les deux sens (ensemble principal, graines [0, 1, 2] ; moyenne ± écart-type entre graines) :

| Modèle | Split | Attention | AUC-ROC facile | AUC-ROC dur | AUC-ROC tres_dur | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|---|
| HAN, 2 sauts | validation | élevée ⇒ non pertinente | 0,623 ± 0,005 | 0,605 ± 0,030 | 0,563 ± 0,009 | 0,327 ± 0,023 | 0,312 ± 0,026 | 0,218 ± 0,008 |
| HAN, 2 sauts | validation | faible ⇒ non pertinente | 0,377 ± 0,005 | 0,395 ± 0,030 | 0,437 ± 0,009 | 0,129 ± 0,003 | 0,148 ± 0,021 | 0,135 ± 0,003 |
| HAN, 2 sauts | test | élevée ⇒ non pertinente | 0,622 ± 0,018 | 0,607 ± 0,043 | 0,573 ± 0,007 | 0,346 ± 0,011 | 0,308 ± 0,031 | 0,235 ± 0,007 |
| HAN, 2 sauts | test | faible ⇒ non pertinente | 0,378 ± 0,018 | 0,393 ± 0,043 | 0,427 ± 0,007 | 0,139 ± 0,014 | 0,145 ± 0,027 | 0,136 ± 0,004 |
| HAN, 2 sauts, P-P seul | validation | élevée ⇒ non pertinente | 0,649 ± 0,028 | 0,617 ± 0,034 | 0,546 ± 0,010 | 0,358 ± 0,043 | 0,339 ± 0,059 | 0,210 ± 0,004 |
| HAN, 2 sauts, P-P seul | validation | faible ⇒ non pertinente | 0,351 ± 0,028 | 0,383 ± 0,034 | 0,454 ± 0,010 | 0,119 ± 0,012 | 0,139 ± 0,015 | 0,142 ± 0,003 |
| HAN, 2 sauts, P-P seul | test | élevée ⇒ non pertinente | 0,656 ± 0,025 | 0,622 ± 0,026 | 0,551 ± 0,009 | 0,384 ± 0,033 | 0,323 ± 0,043 | 0,225 ± 0,003 |
| HAN, 2 sauts, P-P seul | test | faible ⇒ non pertinente | 0,344 ± 0,025 | 0,378 ± 0,026 | 0,449 ± 0,009 | 0,123 ± 0,013 | 0,133 ± 0,010 | 0,145 ± 0,004 |
| GAT, 3 sauts | test | élevée ⇒ non pertinente | 0,666 ± 0,046 | 0,634 ± 0,042 | 0,560 ± 0,020 | 0,405 ± 0,061 | 0,336 ± 0,041 | 0,240 ± 0,025 |
| GAT, 3 sauts | test | faible ⇒ non pertinente | 0,334 ± 0,046 | 0,366 ± 0,042 | 0,440 ± 0,020 | 0,119 ± 0,014 | 0,125 ± 0,015 | 0,145 ± 0,007 |

`gat_3` n'a d'attention que sur le test (entraîné avant qu'elle soit enregistrée sur la validation). Pour comparaison, le score du HAN retenu donne une AUC-ROC de 0,957 ± 0,001 / 0,901 ± 0,002 / 0,869 ± 0,001.

## Recherche d'hyperparamètres

- 1 saut, validation seule (le test n'est pas chargé), une graine, entraînement raccourci : 50 % du train de l'ensemble principal, 6 époques au plus, patience 2, abandon des essais sous la médiane.
- Espace : celui du GAT, sauf la taille cachée, limitée à 64 : avec 128, le HAN à 3 sauts ne tient sous le plafond de mémoire avec aucune taille de lot (mesure préalable).
- **Consommé : 20 essais sur 20 en 8,4 minutes** (12 menés au bout, 8 abandonnés, 0 hors mémoire).
- Configuration retenue : hidden=64, heads=8, dropout=0, lr=0.00287, weight_decay=1e-05, classifier_width=128 ; métrique principale en validation 0,7049.

## Durées et mémoire

Durée de toute la phase annoncée avant le lancement : 10,0 heures attendues, 16,6 au pire. **Consommé : 5,6 heures** de calcul sur le GPU (recherche et entraînements).

| Modèle | Graines | Durée totale des entraînements | Durée d'une époque | Pic de mémoire GPU | Lot |
|---|---|---|---|---|---|
| HAN, 1 saut | 3 | 6,6 min | 9 s | 3,6 Gio | 2048 |
| HAN, 2 sauts | 5 | 157,1 min | 114 s | 10,3 Gio | 2048 |
| HAN, 3 sauts | 3 | 144,7 min | 174 s | 15,3 Gio | 2048 |
| HAN, 2 sauts, P-P seul | 3 | 20,1 min | 25 s | 4,1 Gio | 2048 |

Plafond de mémoire GPU : 19 Gio (toute la carte), vérifiés libres avant chaque étape. Les embeddings de tous les articles restent sur le GPU (1,3 Gio) et sont compris dans les pics.
