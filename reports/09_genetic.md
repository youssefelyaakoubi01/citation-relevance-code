# Phase 9 — algorithme génétique

Rapport généré par `citation_relevance.eval.report_genetic` le 2026-12-01 13:35:23 UTC, à partir des scores de `data/processed/pilot_scores/`, de `han/reference.json` et des fichiers de `ga/`. Aucun modèle n'est réentraîné pour produire ce rapport.

Ensemble principal ; graines [0, 1, 2] pour les modèles comparés à 2 sauts ; écarts par bootstrap apparié sur les articles citants du test (1000 tirages, intervalles à 95 %, « n.s. » : l'intervalle contient zéro). **Toutes les décisions et toute la recherche se font sur la validation** ; le test n'est lu que pour les modèles entraînés à 2 sauts.

## Conclusions

- **HAN complet avec auto-boucles (`han_2_loops`)** : validation 0,7377 contre 0,7336 pour `han_2` (écart +0,0041, tolérance entre graines 0,0046) : **il ne remplace pas `han_2`**, qui reste le HAN standard à cinq relations. Sur le test : +0,004 [+0,002 ; +0,006] sur `han_2`, −0,021 [−0,023 ; −0,018] sur `gat_3`.
- **Apport des métadonnées avec auto-boucles** (`han_2_loops` − `han_2_pp_loops`, 2 sauts, graines [0, 1, 2]) : −0,005 [−0,007 ; −0,004].
- **Auto-boucles selon les relations** (énumération, 1 saut, fitness sur 2 graines) : sur les 31 combinaisons de relations, les auto-boucles font mieux dans 30 ; écart moyen +0,0036, de −0,0012 à +0,0075. Meilleure des 62 : références (toutes) ; cité par (10) ; P-A-P (20) ; avec auto-boucles (0,7123).
- **Algorithme génétique** (12 gènes, auto-boucles comprises) : 124 configurations distinctes en 20 générations de 16 individus ; meilleure fitness 0,7143 ; recherche aléatoire avec le même nombre de configurations (124) : 0,7129 ; meilleure des 62 combinaisons : 0,7123. Chaque méthode n'a tourné qu'une fois : ces écarts n'ont pas d'intervalle.
- **Configurations retenues** (finalistes sur 5 graines, la plus légère à moins de la tolérance de la meilleure) : algorithme génétique : références (toutes) ; cité par (5) ; P-A-P (5) ; P-S-P (plus proches, 5) ; avec auto-boucles ; recherche aléatoire : références (toutes) ; cité par (10) ; avec auto-boucles.
- **Sur le test, à 2 sauts** : configuration de l'algorithme génétique (`han_2_ga`) 0,731 ± 0,003 [0,725 ; 0,738] ; écart avec le HAN standard (`han_2`) : +0,006 [+0,004 ; +0,008] ; avec `han_2_pp` : +0,006 [+0,004 ; +0,008] ; avec `han_2_pp_loops` (aussi la configuration de la recherche aléatoire) : −0,004 [−0,005 ; −0,002] ; avec `gat_3` : −0,019 [−0,021 ; −0,017].
- **Clôture (décisions de l'utilisateur)** : `han_2_pp_loops` est le **meilleur HAN** : validation 0,7425 contre 0,7336 pour `han_2` sur les graines [0, 1, 2] (écart +0,0089, au-delà de la tolérance de 0,0039) ; complété à 5 graines : 0,7427 contre 0,7347 (écart +0,0080, au-delà de la tolérance de 0,0034). Sur le test, 5 graines : 0,735 ± 0,002 [0,729 ; 0,741], soit +0,008 [+0,007 ; +0,010] sur `han_2`, qui reste dans les tableaux comme HAN standard à cinq relations, et −0,014 [−0,016 ; −0,012] par rapport à `gat_3`, qui reste le modèle principal. Pas de nouvelle recherche génétique.

## Mises en garde

- **Chaque méthode n'a tourné qu'une fois** (une seule graine de recherche) : l'écart entre l'algorithme génétique et la recherche aléatoire n'a pas d'intervalle et ne permet pas de dire que l'une est meilleure que l'autre.
- **La fitness est mesurée à 1 saut, entraînement raccourci** (50 % du train, 6 époques au plus), alors que le résultat final est à 2 sauts, où l'apport des métadonnées était nul en phase 8 (+0,000 [−0,002 ; +0,002]) : une configuration qui gagne à 1 saut peut ne rien gagner à 2 sauts.
- Les écarts de fitness entre bonnes configurations sont de l'ordre de l'écart-type entre graines : c'est pourquoi les finalistes sont réévalués sur 5 graines et que la configuration retenue est la plus légère à moins de la tolérance de la meilleure.

## 1. HAN complet avec auto-boucles

`han_2_loops` : les cinq relations, une auto-boucle dans chacune (Wang et al., 2019, définition 3.3), 2 sauts, hyperparamètres de la recherche du HAN, mêmes mini-lots que `han_2`. Règle fixée avant le lancement : il remplace `han_2` s'il le dépasse en validation de plus que la tolérance entre graines (le plus grand des deux écarts-types).

| Modèle | Validation par graine | Moyenne | Écart-type |
|---|---|---|---|
| `han_2_loops` | 0,7356 / 0,7334 / 0,7441 | 0,7377 | 0,0046 |
| `han_2` | 0,7344 / 0,7303 / 0,7360 | 0,7336 | 0,0024 |

Écart +0,0041, tolérance 0,0046 : **`han_2_loops` ne remplace pas `han_2`**.

| Modèle | Graines | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|
| HAN complet avec auto-boucles (`han_2_loops`) | 3 | 0,7377 ± 0,0046 | **0,730 ± 0,004** | [0,723 ; 0,736] | 0,854 ± 0,002 [0,848 ; 0,860] | 0,708 ± 0,009 [0,694 ; 0,723] | 0,626 ± 0,001 [0,616 ; 0,636] |
| HAN standard, cinq relations, 2 sauts (`han_2`) | 3 | 0,7336 ± 0,0024 | **0,725 ± 0,001** | [0,718 ; 0,731] | 0,847 ± 0,003 [0,841 ; 0,854] | 0,706 ± 0,002 [0,691 ; 0,721] | 0,623 ± 0,002 [0,612 ; 0,632] |
| HAN « P-P seul » avec auto-boucles (`han_2_pp_loops`) = configuration de la recherche aléatoire | 3 | 0,7425 ± 0,0039 | **0,735 ± 0,002** | [0,728 ; 0,741] | 0,855 ± 0,004 [0,849 ; 0,861] | 0,718 ± 0,005 [0,704 ; 0,732] | 0,632 ± 0,004 [0,622 ; 0,642] |
| GAT retenu (`gat_3`) | 3 | 0,7587 ± 0,0031 | **0,750 ± 0,004** | [0,745 ; 0,756] | 0,870 ± 0,005 [0,865 ; 0,876] | 0,727 ± 0,006 [0,712 ; 0,739] | 0,655 ± 0,003 [0,645 ; 0,664] |

Écarts sur le test, graines [0, 1, 2], bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| `han_2_loops` − `han_2` | +0,004 [+0,002 ; +0,006] | +0,007 [+0,005 ; +0,009] | +0,002 [−0,002 ; +0,006] (n.s.) | +0,004 [+0,001 ; +0,007] |
| `han_2_loops` − `gat_3` | −0,021 [−0,023 ; −0,018] | −0,016 [−0,018 ; −0,014] | −0,018 [−0,024 ; −0,013] | −0,028 [−0,032 ; −0,024] |
| **Apport des métadonnées** : `han_2_loops` − `han_2_pp_loops` | −0,005 [−0,007 ; −0,004] | −0,001 [−0,002 ; +0,001] (n.s.) | −0,010 [−0,013 ; −0,006] | −0,006 [−0,008 ; −0,003] |
| Pour mémoire, sans auto-boucles : `han_2` − `gat_3` | −0,025 [−0,028 ; −0,023] | −0,023 [−0,026 ; −0,021] | −0,020 [−0,026 ; −0,015] | −0,032 [−0,036 ; −0,028] |

## 2. Algorithme génétique : protocole

- **Chromosome** (12 gènes, 3134 configurations distinctes) : cinq relations actives ou non (au moins une) ; nombre de voisins (5, 10, 20) pour « cité par » (citants tirés au premier saut), P-A-P, P-S-P et P-T-P (voisins gardés par article) ; choix des voisins de P-S-P et P-T-P (hasard ou plus proches par cosinus SPECTER2) ; **auto-boucles** ou non, dans toutes les relations actives (Wang et al., 2019, définition 3.3) : l'étape 1 et la phase 8b montrent que leur effet dépend des relations lues, elles sont donc un gène et non un réglage. Les références sortantes sont toutes gardées. Les k voisins sont les k premiers des fichiers de la phase 5 et de la phase 8b : aucun graphe n'est reconstruit, la visibilité est celle des vues.
- **Fitness** : métrique principale sur la validation de l'ensemble principal, 1 saut, 50 % du train, 6 époques au plus, patience 2 ; moyenne de 2 graines ([0, 1]), les mêmes pour tous. Le test n'est jamais chargé. Chaque entraînement est mis en cache : 865 entraînements pour 398 configurations en tout, dont 354 entraînements sans auto-boucles faits par le premier lancement (annexe) et réutilisés tels quels.
- **Algorithme** (DEAP) : population 16, élitisme 2, tournoi de taille 3, croisement uniforme (p = 0,9), mutation de chaque gène avec p = 1/12. Il continue jusqu'à 128 configurations distinctes évaluées (la génération qui atteint ce budget est coupée : les individus qui demanderaient une configuration de plus sont écartés), avec un plafond de 20 générations. **Réalisé : 124 configurations distinctes en 20 générations**.
- **Recherche aléatoire** : même loi de tirage que la génération 0, 124 configurations distinctes (le nombre évalué par l'algorithme), même fitness.
- **Énumération** : les 31 combinaisons de relations avec les voisins par défaut (hasard, 20 voisins, 10 citants), sans puis avec auto-boucles (62 configurations).

## 3. Fitness par génération

| Génération | Individus | Meilleure | Moyenne | Minimum | Configurations distinctes dans la population | Nouvelles évaluations | Évaluations cumulées | Meilleur individu |
|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 0,7102 | 0,7041 | 0,6993 | 16 | 16 | 16 | `ref1.cit10.pap5.psp-n20.ptp-n20.loops` |
| 1 | 16 | 0,7111 | 0,7069 | 0,6986 | 16 | 13 | 29 | `ref1.cit0.pap5.psp-n20.ptp-n20.loops` |
| 2 | 16 | 0,7143 | 0,7104 | 0,7060 | 15 | 10 | 39 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 3 | 16 | 0,7143 | 0,7104 | 0,7051 | 16 | 11 | 50 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 4 | 16 | 0,7143 | 0,7109 | 0,7053 | 14 | 10 | 60 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 5 | 16 | 0,7143 | 0,7112 | 0,7069 | 13 | 8 | 68 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 6 | 16 | 0,7143 | 0,7108 | 0,7037 | 13 | 7 | 75 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 7 | 16 | 0,7143 | 0,7107 | 0,7069 | 14 | 7 | 82 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 8 | 16 | 0,7143 | 0,7105 | 0,7054 | 14 | 9 | 91 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 9 | 16 | 0,7143 | 0,7100 | 0,7009 | 12 | 6 | 97 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 10 | 16 | 0,7143 | 0,7109 | 0,7022 | 12 | 6 | 103 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 11 | 16 | 0,7143 | 0,7126 | 0,7085 | 9 | 1 | 104 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 12 | 16 | 0,7143 | 0,7121 | 0,7080 | 6 | 1 | 105 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 13 | 16 | 0,7143 | 0,7115 | 0,7069 | 8 | 0 | 105 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 14 | 16 | 0,7143 | 0,7102 | 0,7040 | 9 | 4 | 109 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 15 | 16 | 0,7143 | 0,7106 | 0,7049 | 10 | 2 | 111 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 16 | 16 | 0,7143 | 0,7108 | 0,7065 | 10 | 1 | 112 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 17 | 16 | 0,7143 | 0,7111 | 0,7027 | 9 | 5 | 117 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 18 | 16 | 0,7143 | 0,7111 | 0,7065 | 11 | 4 | 121 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |
| 19 | 16 | 0,7143 | 0,7108 | 0,7067 | 9 | 3 | 124 | `ref1.cit5.pap0.psp-r20.ptp-n20.loops` |

![Fitness de l'algorithme génétique et de la recherche aléatoire](figures/09_fitness.png)

Meilleure fitness atteinte après n configurations distinctes. Pour la recherche aléatoire, la médiane et l'intervalle à 90 % viennent de 1000 rééchantillonnages (avec remise) de ses 124 évaluations : ils disent ce qu'une autre recherche aléatoire, tirée parmi les mêmes configurations, aurait atteint. L'algorithme génétique n'a qu'une exécution.

| n | Algorithme génétique | Recherche aléatoire, son exécution | Recherche aléatoire, médiane | Intervalle à 90 % |
|---|---|---|---|---|
| 16 | 0,7102 | 0,7125 | 0,7122 | [0,7092 ; 0,7129] |
| 31 | 0,7143 | 0,7125 | 0,7128 | [0,7108 ; 0,7129] |
| 62 | 0,7143 | 0,7129 | 0,7129 | [0,7115 ; 0,7129] |
| 93 | 0,7143 | 0,7129 | 0,7129 | [0,7125 ; 0,7129] |
| 124 | 0,7143 | 0,7129 | 0,7129 | [0,7128 ; 0,7129] |

## 4. Fréquence de chaque gène dans la population finale

Population de la génération 19 (16 individus), à côté de la génération 0 (tirage uniforme). Le nombre de voisins et le mode ne sont comptés que chez les individus où la relation est active : ailleurs le gène est muet.

| Relation | Active, génération 0 | Active, population finale | 5 voisins | 10 voisins | 20 voisins | hasard | plus proches |
|---|---|---|---|---|---|---|---|
| références | 44 % | 94 % |  |  |  |  |  |
| cité par | 38 % | 100 % | 88 % | 0 % | 12 % |  |  |
| P-A-P | 56 % | 12 % | 100 % | 0 % | 0 % |  |  |
| P-S-P | 88 % | 81 % | 8 % | 8 % | 85 % | 92 % | 8 % |
| P-T-P | 50 % | 88 % | 14 % | 7 % | 79 % | 0 % | 100 % |
| **Auto-boucles** | 50 % | 88 % |  |  |  |  |  |

## 5. Énumération des 31 combinaisons, sans et avec auto-boucles (62 configurations)

Voisins par défaut ; fitness sur 2 graines, 1 saut ; lignes rangées par la meilleure des deux fitness. Écart = avec − sans auto-boucles ; il n'a pas d'intervalle (deux graines), et l'écart-type entre graines donne son ordre de grandeur. Les arêtes de messages sont comptées hors auto-boucles : elles sont les mêmes des deux côtés.

| Rang | Relations | Fitness sans auto-boucles | Fitness avec auto-boucles | Écart | Écart-type entre graines (sans / avec) | Arêtes de messages par mini-lot | Durée d'une époque (sans / avec) |
|---|---|---|---|---|---|---|---|
| 1 | références + cité par + P-A-P | 0,7069 | 0,7123 | +0,0054 | 0,0022 / 0,0009 | 194208 | 2,4 s / 2,8 s |
| 2 | références + cité par | 0,7048 | 0,7122 | +0,0075 | 0,0004 / 0,0007 | 145838 | 1,9 s / 1,9 s |
| 3 | références + cité par + P-A-P + P-S-P | 0,7064 | 0,7113 | +0,0050 | 0,0016 / 0,0004 | 260326 | 3,2 s / 4,3 s |
| 4 | références + cité par + P-S-P | 0,7046 | 0,7112 | +0,0065 | 0,0021 / 0,0036 | 211956 | 2,5 s / 3,1 s |
| 5 | références + cité par + P-T-P | 0,7039 | 0,7105 | +0,0065 | 0,0002 / 0,0005 | 221612 | 2,6 s / 3,2 s |
| 6 | références | 0,7067 | 0,7103 | +0,0036 | 0,0008 / 0,0004 | 126099 | 1,4 s / 1,5 s |
| 7 | références + P-A-P + P-S-P + P-T-P | 0,7054 | 0,7097 | +0,0043 | 0,0001 / 0,0011 | 316360 | 3,8 s / 5,1 s |
| 8 | références + P-A-P + P-T-P | 0,7038 | 0,7095 | +0,0056 | 0,0017 / 0,0010 | 250242 | 2,7 s / 3,5 s |
| 9 | références + cité par + P-A-P + P-T-P | 0,7042 | 0,7091 | +0,0050 | 0,0011 / 0,0004 | 269982 | 3,3 s / 4,4 s |
| 10 | références + cité par + P-S-P + P-T-P | 0,7037 | 0,7090 | +0,0054 | 0,0007 / 0,0012 | 287729 | 3,6 s / 4,8 s |
| 11 | références + cité par + P-A-P + P-S-P + P-T-P | 0,7047 | 0,7089 | +0,0042 | 0,0003 / 0,0020 | 336098 | 5,5 s / 6,2 s |
| 12 | cité par + P-A-P + P-S-P | 0,7047 | 0,7086 | +0,0039 | 0,0018 / 0,0010 | 134226 | 2,2 s / 2,3 s |
| 13 | références + P-A-P | 0,7028 | 0,7085 | +0,0057 | 0,0034 / 0,0022 | 174468 | 1,9 s / 2,0 s |
| 14 | références + P-A-P + P-S-P | 0,7056 | 0,7084 | +0,0028 | 0,0005 / 0,0027 | 240586 | 2,6 s / 3,5 s |
| 15 | références + P-S-P | 0,7053 | 0,7074 | +0,0021 | 0,0021 / 0,0003 | 192217 | 2,1 s / 2,3 s |
| 16 | références + P-S-P + P-T-P | 0,7036 | 0,7066 | +0,0030 | 0,0014 / 0,0011 | 267990 | 2,9 s / 3,8 s |
| 17 | cité par + P-A-P + P-S-P + P-T-P | 0,7024 | 0,7063 | +0,0039 | 0,0008 / 0,0005 | 210000 | 3,0 s / 4,0 s |
| 18 | P-A-P + P-S-P + P-T-P | 0,7011 | 0,7050 | +0,0040 | 0,0009 / 0,0002 | 190260 | 2,5 s / 3,1 s |
| 19 | cité par + P-A-P + P-T-P | 0,6999 | 0,7049 | +0,0050 | 0,0011 / 0,0024 | 143882 | 2,2 s / 2,5 s |
| 20 | cité par + P-S-P + P-T-P | 0,7030 | 0,7048 | +0,0018 | 0,0019 / 0,0016 | 161630 | 2,3 s / 2,7 s |
| 21 | références + P-T-P | 0,7024 | 0,7047 | +0,0023 | 0,0017 / 0,0036 | 201872 | 2,2 s / 2,4 s |
| 22 | cité par | 0,7018 | 0,7046 | +0,0028 | 0,0004 / 0,0022 | 19739 | 1,1 s / 1,1 s |
| 23 | cité par + P-A-P | 0,6985 | 0,7046 | +0,0061 | 0,0008 / 0,0006 | 68108 | 1,6 s / 1,7 s |
| 24 | cité par + P-S-P | 0,7013 | 0,7044 | +0,0031 | 0,0011 / 0,0008 | 85856 | 1,7 s / 1,9 s |
| 25 | P-A-P + P-S-P | 0,6995 | 0,7030 | +0,0035 | 0,0013 / 0,0014 | 114488 | 1,7 s / 1,8 s |
| 26 | P-S-P | 0,7029 | 0,7016 | −0,0012 | 0,0022 / 0,0004 | 66118 | 1,2 s / 1,2 s |
| 27 | cité par + P-T-P | 0,7011 | 0,7015 | +0,0004 | 0,0013 / 0,0016 | 95512 | 1,8 s / 1,8 s |
| 28 | P-T-P | 0,7004 | 0,7011 | +0,0007 | 0,0021 / 0,0011 | 75774 | 1,4 s / 1,4 s |
| 29 | P-A-P | 0,7004 | 0,7009 | +0,0005 | 0,0005 / 0,0012 | 48370 | 1,1 s / 1,1 s |
| 30 | P-S-P + P-T-P | 0,6995 | 0,7008 | +0,0012 | 0,0021 / 0,0008 | 141891 | 1,9 s / 2,0 s |
| 31 | P-A-P + P-T-P | 0,6986 | 0,7002 | +0,0016 | 0,0007 / 0,0002 | 124143 | 1,9 s / 1,9 s |

Les auto-boucles font mieux dans 30 combinaisons sur 31 ; écart moyen +0,0036. Selon que la relation « cité par » est lue ou non : avec « cité par » : +0,0045 (16 combinaisons) ; sans « cité par » : +0,0026 (15 combinaisons).

## 6. Finalistes et configurations retenues

Les 5 meilleures configurations de chaque méthode sont réévaluées sur les graines [0, 1, 2, 3, 4] (même protocole, validation). Règle, la même pour toutes les méthodes : parmi les finalistes dont la moyenne est à moins de la tolérance entre graines de la meilleure (son écart-type), on retient celle qui a le moins d'arêtes de messages par mini-lot. Les arêtes de messages sont celles du mini-lot échantillonné, **hors auto-boucles** (ajoutées ensuite dans le modèle) : deux configurations qui ne diffèrent que par les auto-boucles sont à égalité et départagées par leur moyenne.

| Méthode | Meilleure moyenne brute | Tolérance | Configuration retenue | Sa moyenne | Ses arêtes de messages |
|---|---|---|---|---|---|
| Algorithme génétique | 0,7147 (`ref1.cit5.pap5.psp-n5.ptp0.loops`) | 0,0016 | `ref1.cit5.pap5.psp-n5.ptp0.loops` | 0,7147 | 171246 |
| Recherche aléatoire | 0,7141 (`ref1.cit20.pap0.psp-r10.ptp0.loops`) | 0,0011 | `ref1.cit10.pap0.psp0.ptp0.loops` | 0,7136 | 145748 |
| Énumération des 31 combinaisons | 0,7136 (`ref1.cit10.pap0.psp0.ptp0.loops`) | 0,0024 | `ref1.cit10.pap0.psp0.ptp0.loops` | 0,7136 | 145748 |

**Algorithme génétique** :

| Configuration | Relations et voisins | Fitness à la recherche (2 graines) | Fitness sur 5 graines | Arêtes de messages par mini-lot | À moins de la tolérance | |
|---|---|---|---|---|---|---|
| `ref1.cit5.pap5.psp-n5.ptp0.loops` | références (toutes) ; cité par (5) ; P-A-P (5) ; P-S-P (plus proches, 5) ; avec auto-boucles | 0,7132 | 0,7147 ± 0,0016 | 171246 | oui | **retenue** meilleure moyenne |
| `ref1.cit5.pap0.psp-n20.ptp-n20.loops` | références (toutes) ; cité par (5) ; P-S-P (plus proches, 20) ; P-T-P (plus proches, 20) ; avec auto-boucles | 0,7143 | 0,7142 ± 0,0012 | 279754 | oui |  |
| `ref1.cit5.pap5.psp-n20.ptp0.loops` | références (toutes) ; cité par (5) ; P-A-P (5) ; P-S-P (plus proches, 20) ; avec auto-boucles | 0,7137 | 0,7142 ± 0,0024 | 219692 | oui |  |
| `ref1.cit10.pap0.psp-n20.ptp-n20.loops` | références (toutes) ; cité par (10) ; P-S-P (plus proches, 20) ; P-T-P (plus proches, 20) ; avec auto-boucles | 0,7133 | 0,7142 ± 0,0026 | 287611 | oui |  |
| `ref1.cit5.pap0.psp-r20.ptp-n20.loops` | références (toutes) ; cité par (5) ; P-S-P (hasard, 20) ; P-T-P (plus proches, 20) ; avec auto-boucles | 0,7143 | 0,7130 ± 0,0022 | 279754 | non |  |

**Recherche aléatoire** :

| Configuration | Relations et voisins | Fitness à la recherche (2 graines) | Fitness sur 5 graines | Arêtes de messages par mini-lot | À moins de la tolérance | |
|---|---|---|---|---|---|---|
| `ref1.cit20.pap0.psp-r10.ptp0.loops` | références (toutes) ; cité par (20) ; P-S-P (hasard, 10) ; avec auto-boucles | 0,7129 | 0,7141 ± 0,0011 | 191716 | oui |  meilleure moyenne |
| `ref1.cit10.pap0.psp-n10.ptp-n10.loops` | références (toutes) ; cité par (10) ; P-S-P (plus proches, 10) ; P-T-P (plus proches, 10) ; avec auto-boucles | 0,7129 | 0,7136 ± 0,0015 | 218032 | oui |  |
| `ref1.cit10.pap0.psp0.ptp0.loops` | références (toutes) ; cité par (10) ; avec auto-boucles | 0,7122 | 0,7136 ± 0,0024 | 145748 | oui | **retenue** |
| `ref1.cit10.pap10.psp-n20.ptp0.loops` | références (toutes) ; cité par (10) ; P-A-P (10) ; P-S-P (plus proches, 20) ; avec auto-boucles | 0,7125 | 0,7134 ± 0,0017 | 240242 | oui |  |
| `ref1.cit10.pap0.psp-n20.ptp-n5.loops` | références (toutes) ; cité par (10) ; P-S-P (plus proches, 20) ; P-T-P (plus proches, 5) ; avec auto-boucles | 0,7128 | 0,7132 ± 0,0024 | 230791 | oui |  |

**Énumération des 31 combinaisons** :

| Configuration | Relations et voisins | Fitness à la recherche (2 graines) | Fitness sur 5 graines | Arêtes de messages par mini-lot | À moins de la tolérance | |
|---|---|---|---|---|---|---|
| `ref1.cit10.pap0.psp0.ptp0.loops` | références (toutes) ; cité par (10) ; avec auto-boucles | 0,7122 | 0,7136 ± 0,0024 | 145748 | oui | **retenue** meilleure moyenne |
| `ref1.cit10.pap0.psp-r20.ptp0.loops` | références (toutes) ; cité par (10) ; P-S-P (hasard, 20) ; avec auto-boucles | 0,7112 | 0,7124 ± 0,0029 | 211851 | oui |  |
| `ref1.cit10.pap20.psp0.ptp0.loops` | références (toutes) ; cité par (10) ; P-A-P (20) ; avec auto-boucles | 0,7123 | 0,7123 ± 0,0006 | 194106 | oui |  |
| `ref1.cit10.pap20.psp-r20.ptp0.loops` | références (toutes) ; cité par (10) ; P-A-P (20) ; P-S-P (hasard, 20) ; avec auto-boucles | 0,7113 | 0,7121 ± 0,0012 | 260209 | oui |  |
| `ref1.cit10.pap0.psp0.ptp-r20.loops` | références (toutes) ; cité par (10) ; P-T-P (hasard, 20) ; avec auto-boucles | 0,7105 | 0,7108 ± 0,0004 | 221509 | non |  |

## 7. Résultats sur le test, 2 sauts

Configurations retenues réentraînées à 2 sauts, entraînement complet, graines [0, 1, 2] ; la configuration de la recherche aléatoire est le modèle `han_2_pp_loops` déjà entraîné.

| Modèle | Graines | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|
| Configuration de l'algorithme génétique (`han_2_ga`) | 3 | 0,7403 ± 0,0004 | **0,731 ± 0,003** | [0,725 ; 0,738] | 0,851 ± 0,002 [0,845 ; 0,857] | 0,710 ± 0,006 [0,696 ; 0,724] | 0,633 ± 0,004 [0,623 ; 0,643] |
| HAN « P-P seul » avec auto-boucles (`han_2_pp_loops`) = configuration de la recherche aléatoire | 3 | 0,7425 ± 0,0039 | **0,735 ± 0,002** | [0,728 ; 0,741] | 0,855 ± 0,004 [0,849 ; 0,861] | 0,718 ± 0,005 [0,704 ; 0,732] | 0,632 ± 0,004 [0,622 ; 0,642] |
| HAN standard, cinq relations, 2 sauts (`han_2`) | 3 | 0,7336 ± 0,0024 | **0,725 ± 0,001** | [0,718 ; 0,731] | 0,847 ± 0,003 [0,841 ; 0,854] | 0,706 ± 0,002 [0,691 ; 0,721] | 0,623 ± 0,002 [0,612 ; 0,632] |
| HAN complet avec auto-boucles (`han_2_loops`) | 3 | 0,7377 ± 0,0046 | **0,730 ± 0,004** | [0,723 ; 0,736] | 0,854 ± 0,002 [0,848 ; 0,860] | 0,708 ± 0,009 [0,694 ; 0,723] | 0,626 ± 0,001 [0,616 ; 0,636] |
| HAN « P-P seul » (`han_2_pp`) | 3 | 0,7318 ± 0,0025 | **0,725 ± 0,002** | [0,719 ; 0,731] | 0,846 ± 0,002 [0,839 ; 0,852] | 0,707 ± 0,005 [0,693 ; 0,721] | 0,622 ± 0,001 [0,612 ; 0,632] |
| GAT retenu (`gat_3`) | 3 | 0,7587 ± 0,0031 | **0,750 ± 0,004** | [0,745 ; 0,756] | 0,870 ± 0,005 [0,865 ; 0,876] | 0,727 ± 0,006 [0,712 ; 0,739] | 0,655 ± 0,003 [0,645 ; 0,664] |
| Gradient boosting, 11 car. (`gradient_boosting_11`, référence) | 3 | 0,6791 ± 0,0001 | **0,666 ± 0,000** | [0,659 ; 0,674] | 0,812 ± 0,000 [0,804 ; 0,820] | 0,650 ± 0,001 [0,633 ; 0,666] | 0,538 ± 0,000 [0,526 ; 0,549] |
| MLP cité seul (`mlp_cited_only`, plancher) | 3 | 0,1885 ± 0,0024 | **0,172 ± 0,001** | [0,169 ; 0,175] | 0,180 ± 0,004 [0,175 ; 0,186] | 0,170 ± 0,004 [0,164 ; 0,178] | 0,164 ± 0,002 [0,161 ; 0,168] |
| Hasard |  |  | 0,148 |  | 0,147 | 0,150 | 0,148 |

## 8. Écarts de la configuration retenue, bootstrap apparié

Graines [0, 1, 2] des deux côtés ; écart = premier modèle − second.

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Algorithme génétique − HAN standard (`han_2`) | +0,006 [+0,004 ; +0,008] | +0,004 [+0,002 ; +0,006] | +0,004 [−0,001 ; +0,008] (n.s.) | +0,011 [+0,007 ; +0,014] |
| Algorithme génétique − `han_2_pp` | +0,006 [+0,004 ; +0,008] | +0,006 [+0,004 ; +0,008] | +0,003 [−0,002 ; +0,007] (n.s.) | +0,011 [+0,007 ; +0,014] |
| Algorithme génétique − `han_2_pp_loops` = configuration de la recherche aléatoire | −0,004 [−0,005 ; −0,002] | −0,004 [−0,005 ; −0,002] | −0,008 [−0,012 ; −0,004] | +0,001 [−0,002 ; +0,004] (n.s.) |
| Algorithme génétique − `gat_3` | −0,019 [−0,021 ; −0,017] | −0,019 [−0,021 ; −0,017] | −0,017 [−0,022 ; −0,012] | −0,022 [−0,025 ; −0,018] |
| Recherche aléatoire − HAN standard (`han_2`) | +0,010 [+0,008 ; +0,012] | +0,008 [+0,006 ; +0,010] | +0,012 [+0,007 ; +0,016] | +0,009 [+0,006 ; +0,013] |

## 9. Coût de chaque configuration

À 1 saut : mesure de la fitness (50 % du train). À 2 sauts : entraînement complet, lot de 2048.

| Modèle | Relations et voisins | Époque, 1 saut | Arêtes de messages, 1 saut | Pic de mémoire, 1 saut | Époque, 2 sauts | Arêtes de messages, 2 sauts | Pic de mémoire, 2 sauts | Durée des entraînements, 2 sauts |
|---|---|---|---|---|---|---|---|---|
| `han_2_ga` | références (toutes) ; cité par (5) ; P-A-P (5) ; P-S-P (plus proches, 5) ; avec auto-boucles | 3,0 s | 171340 | 2,6 Gio | 43,2 s | 1971090 | 8,2 Gio | 45,0 min |
| `han_2_pp_loops` | références (toutes) ; cité par (10) ; avec auto-boucles | 1,9 s | 145838 | 2,1 Gio | 25,1 s | 902559 | 4,5 Gio | 23,4 min |
| `han_2` | références (toutes) ; cité par (10) ; P-A-P (20) ; P-S-P (hasard, 20) ; P-T-P (hasard, 20) ; sans auto-boucles | 5,5 s | 336098 | 3,6 Gio | 116,6 s | 4390385 | 10,3 Gio | 99,6 min |
| `han_2_loops` | références (toutes) ; cité par (10) ; P-A-P (20) ; P-S-P (hasard, 20) ; P-T-P (hasard, 20) ; avec auto-boucles | 6,2 s | 336098 | 4,0 Gio | 112,1 s | 4390385 | 11,8 Gio | 95,3 min |
| `han_2_pp` | références (toutes) ; cité par (10) ; sans auto-boucles | 1,9 s | 145838 | 2,0 Gio | 25,0 s | 902559 | 4,1 Gio | 20,1 min |

## 10. Clôture : meilleur HAN et tableau final

Décisions de l'utilisateur à la clôture de la phase : **`han_2_pp_loops` est le meilleur HAN** ; `han_2` reste dans les tableaux comme HAN standard à cinq relations ; `gat_3` reste le modèle principal ; pas de nouvelle recherche génétique. `han_2_pp_loops` a été complété à 5 graines (graines [3, 4] ajoutées, mêmes hyperparamètres ; les graines déjà entraînées sont gardées).

Validation, métrique principale, `han_2_pp_loops` contre `han_2` ; tolérance = le plus grand des deux écarts-types entre graines :

| Graines | `han_2_pp_loops` par graine | `han_2` par graine | Moyenne `han_2_pp_loops` | Moyenne `han_2` | Écart | Tolérance | Au-delà de la tolérance |
|---|---|---|---|---|---|---|---|
| [0, 1, 2] | 0,7372 / 0,7464 / 0,7439 | 0,7344 / 0,7303 / 0,7360 | 0,7425 | 0,7336 | +0,0089 | 0,0039 | oui |
| [0, 1, 2, 3, 4] | 0,7372 / 0,7464 / 0,7439 / 0,7433 / 0,7429 | 0,7344 / 0,7303 / 0,7360 / 0,7323 / 0,7404 | 0,7427 | 0,7347 | +0,0080 | 0,0034 | oui |

Test de l'ensemble principal, **toutes les graines de chaque modèle** (`han_2_ga` n'en a que 3) :

| Modèle | Graines | Validation, métrique principale | Test, métrique principale | Intervalle à 95 % | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|---|---|
| GAT retenu, modèle principal (`gat_3`) | 5 | 0,7576 ± 0,0027 | **0,749 ± 0,003** | [0,744 ; 0,755] | 0,870 ± 0,004 [0,865 ; 0,876] | 0,725 ± 0,005 [0,710 ; 0,738] | 0,654 ± 0,003 [0,644 ; 0,663] |
| **Meilleur HAN** : « P-P seul » avec auto-boucles (`han_2_pp_loops`) | 5 | 0,7427 ± 0,0030 | **0,735 ± 0,002** | [0,729 ; 0,741] | 0,855 ± 0,003 [0,850 ; 0,861] | 0,717 ± 0,005 [0,703 ; 0,731] | 0,633 ± 0,003 [0,623 ; 0,643] |
| Configuration de l'algorithme génétique (`han_2_ga`) | 3 | 0,7403 ± 0,0004 | **0,731 ± 0,003** | [0,725 ; 0,738] | 0,851 ± 0,002 [0,845 ; 0,857] | 0,710 ± 0,006 [0,696 ; 0,724] | 0,633 ± 0,004 [0,623 ; 0,643] |
| HAN standard, cinq relations (`han_2`) | 5 | 0,7347 ± 0,0034 | **0,727 ± 0,003** | [0,720 ; 0,733] | 0,849 ± 0,004 [0,843 ; 0,855] | 0,707 ± 0,003 [0,692 ; 0,721] | 0,624 ± 0,003 [0,614 ; 0,634] |
| MLP embeddings + 11 car. (`mlp_embeddings_11`) | 5 | 0,7307 ± 0,0019 | **0,717 ± 0,002** | [0,711 ; 0,724] | 0,839 ± 0,001 [0,833 ; 0,846] | 0,696 ± 0,004 [0,682 ; 0,712] | 0,617 ± 0,001 [0,605 ; 0,627] |
| Gradient boosting, 11 car. (`gradient_boosting_11`, référence) | 5 | 0,6792 ± 0,0001 | **0,666 ± 0,000** | [0,659 ; 0,674] | 0,812 ± 0,000 [0,804 ; 0,820] | 0,649 ± 0,001 [0,633 ; 0,666] | 0,538 ± 0,000 [0,526 ; 0,549] |
| MLP cité seul (`mlp_cited_only`, plancher) | 5 | 0,1885 ± 0,0030 | **0,171 ± 0,001** | [0,169 ; 0,175] | 0,180 ± 0,005 [0,175 ; 0,185] | 0,170 ± 0,003 [0,164 ; 0,177] | 0,164 ± 0,002 [0,161 ; 0,167] |
| Hasard |  |  | 0,148 |  | 0,147 | 0,150 | 0,148 |

Écarts sur le test, graines [0, 1, 2, 3, 4] des deux côtés, bootstrap apparié :

| | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|
| Meilleur HAN (`han_2_pp_loops`) − HAN standard (`han_2`) | +0,008 [+0,007 ; +0,010] | +0,007 [+0,005 ; +0,008] | +0,010 [+0,006 ; +0,014] | +0,009 [+0,006 ; +0,012] |
| Meilleur HAN (`han_2_pp_loops`) − modèle principal (`gat_3`) | −0,014 [−0,016 ; −0,012] | −0,015 [−0,016 ; −0,013] | −0,007 [−0,011 ; −0,003] | −0,021 [−0,024 ; −0,017] |

## Durées

**Second lancement** (12 gènes, celui de ce rapport) : durée mesurée par l'étape `estimate` avant de lancer : 6,9 heures attendues, 11,3 au pire, sous la limite de 12 heures, qui porte sur ce lancement seul (décision du 2026-12-01). **Consommé : 3,7 heures** de calcul sur le GPU (3,0 pour ses 511 entraînements à 1 saut, 0,8 pour le réentraînement à 2 sauts).

**Premier lancement** (11 gènes, sans auto-boucles ; durée annoncée le 2026-11-30 : 7,6 heures attendues, 11,0 au pire) : 1,7 heures pour 354 entraînements, puis arrêté à l'étape des finalistes quand les auto-boucles sont devenues un gène. Ses entraînements sont ceux de configurations sans auto-boucles et servent de cache au second lancement. Les deux lancements ensemble : 5,4 heures (865 entraînements à 1 saut et le réentraînement) ; avec le premier, la mesure donnait 8,6 heures attendues et 13,0 au pire.

L'étape 1 (`han_2_loops`, 3 graines) a pris 1,6 heures. Le complément de `han_2_pp_loops` à la clôture (graines [3, 4]) a pris 17,6 minutes.

Plafond de mémoire GPU : 19 Gio, vérifiés libres avant chaque étape. Tous les traitements ont tourné détachés du terminal.

## Annexe : premier lancement, sans le gène des auto-boucles

Avant que les auto-boucles deviennent un gène, l'algorithme génétique et la recherche aléatoire ont tourné une première fois sur le chromosome à 11 gènes, toutes les configurations étant sans auto-boucles (décision de l'étape 1 appliquée comme un réglage) : 9 générations, 77 configurations distinctes pour l'algorithme, 77 pour la recherche aléatoire, fitness sur 2 graines, même protocole. Ce lancement a été arrêté à l'étape des finalistes : aucune configuration n'y est retenue ni réentraînée.

**C'est une seconde exécution de chaque méthode, sur le sous-espace sans auto-boucles**, avec d'autres tirages : elle ne se compare pas point par point au lancement principal (espace deux fois plus petit, budget plus court), et ses configurations font partie de l'espace du lancement principal.

| Génération | Individus | Meilleure | Moyenne | Minimum | Configurations distinctes dans la population | Nouvelles évaluations | Évaluations cumulées | Meilleur individu |
|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 0,7069 | 0,7036 | 0,6976 | 16 | 16 | 16 | `ref1.cit10.pap20.psp0.ptp0` |
| 1 | 16 | 0,7070 | 0,7042 | 0,6985 | 13 | 10 | 26 | `ref1.cit10.pap5.psp-n20.ptp-n10` |
| 2 | 16 | 0,7070 | 0,7049 | 0,6985 | 13 | 7 | 33 | `ref1.cit10.pap5.psp-n20.ptp-n10` |
| 3 | 16 | 0,7074 | 0,7060 | 0,7033 | 13 | 8 | 41 | `ref1.cit10.pap0.psp-r10.ptp0` |
| 4 | 16 | 0,7074 | 0,7048 | 0,6985 | 12 | 7 | 48 | `ref1.cit10.pap0.psp-r10.ptp0` |
| 5 | 16 | 0,7075 | 0,7055 | 0,7002 | 14 | 8 | 56 | `ref1.cit10.pap5.psp-n10.ptp0` |
| 6 | 16 | 0,7078 | 0,7061 | 0,7000 | 12 | 8 | 64 | `ref1.cit5.pap0.psp-n10.ptp0` |
| 7 | 16 | 0,7078 | 0,7062 | 0,7036 | 14 | 7 | 71 | `ref1.cit5.pap0.psp-n10.ptp0` |
| 8 | 16 | 0,7078 | 0,7060 | 0,7013 | 13 | 6 | 77 | `ref1.cit5.pap0.psp-n10.ptp0` |

![Premier lancement : fitness de l'algorithme génétique et de la recherche aléatoire](figures/09_fitness_first_run.png)

| n | Algorithme génétique | Recherche aléatoire, son exécution | Recherche aléatoire, médiane | Intervalle à 90 % |
|---|---|---|---|---|
| 16 | 0,7069 | 0,7078 | 0,7067 | [0,7054 ; 0,7078] |
| 19 | 0,7069 | 0,7078 | 0,7069 | [0,7057 ; 0,7078] |
| 38 | 0,7074 | 0,7078 | 0,7077 | [0,7066 ; 0,7078] |
| 57 | 0,7075 | 0,7078 | 0,7078 | [0,7067 ; 0,7078] |
| 77 | 0,7078 | 0,7078 | 0,7078 | [0,7069 ; 0,7078] |

Meilleure fitness : 0,7078 pour l'algorithme (`ref1.cit5.pap0.psp-n10.ptp0`), 0,7078 pour la recherche aléatoire (`ref1.cit20.pap0.psp-n20.ptp-n10`), 0,7069 pour la meilleure des 31 combinaisons sans auto-boucles.

## Référence

Wang, X. et al. (2019). *Heterogeneous Graph Attention Network*. The World Wide Web Conference (WWW '19). arXiv:1903.07293.
