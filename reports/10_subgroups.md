# Phase 10 — analyses par sous-groupe

Rapport généré par `citation_relevance.eval.report_subgroups` le 2026-12-01 14:21:10 UTC, à partir des scores de `data/processed/pilot_scores/` et du résumé `subgroups/summary.json`. Aucun modèle n'est réentraîné.

**Ces analyses sont exploratoires : aucune décision de modèle n'en dépend.** Elles décrivent le comportement des modèles déjà retenus sur trois sous-populations du test.

Test de l'ensemble principal seulement ; graines [0, 1, 2, 3, 4] pour tous les modèles ; métriques calculées à l'intérieur de la catégorie thématique ; intervalles à 95 % et écarts par bootstrap apparié sur les articles citants (1000 tirages, les mêmes que dans les phases précédentes, restreints au sous-groupe ; « n.s. » : l'intervalle contient zéro).

Modèles : `gat_3` (GAT retenu, modèle principal) ; `han_2_pp_loops` (meilleur HAN) ; `han_2` (HAN standard, cinq relations) ; `mlp_embeddings_11` (meilleur modèle sans graphe) ; `gradient_boosting_11` (référence) ; `mlp_cited_only` (plancher : le cité seul).

## Conclusions

- **Articles non anglais** (prévalence : citant non anglais 14,6 % ; citant anglais ou de langue inconnue 14,8 % ; cité non anglais 15,3 % ; cité anglais ou de langue inconnue 14,8 %) : l'écart `gat_3` − `mlp_embeddings_11` est positif avec un intervalle hors de zéro dans 10 des 10 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,027 à +0,102) ; l'écart `gat_3` − `han_2_pp_loops` est positif avec un intervalle hors de zéro dans 10 des 10 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,007 à +0,064). Cases sous le seuil, sans métrique : citant non anglais, dur ; cité non anglais, dur.
- **Travaux rétractés** : 154 vraies références et 32 négatifs, sous le seuil de 100 : aucune métrique. Score moyen de `gat_3` sur les vraies références vers un travail rétracté : 0,074 contre 0,072 pour les autres vraies références ; écart +0,002 [−0,016 ; +0,023] (n.s.), et +0,007 [−0,010 ; +0,027] (n.s.) à mélange de catégories égal : aucun écart établi entre les deux groupes.
- **Auteur commun** (prévalence : avec auteur commun 5,9 % ; sans auteur commun 15,2 % ; les AUC-PR des deux groupes ne se comparent pas directement) : l'écart `gat_3` − `mlp_embeddings_11` est positif avec un intervalle hors de zéro dans 5 des 5 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,028 à +0,046) ; l'écart `gat_3` − `han_2_pp_loops` est positif avec un intervalle hors de zéro dans 5 des 5 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,007 à +0,044). Cases sous le seuil, sans métrique : avec auteur commun, dur.

## Mises en garde

- **L'AUC-PR dépend de la prévalence.** Deux sous-groupes ne se comparent sur une AUC-PR ou sur la métrique principale qu'avec leur prévalence, donnée dans chaque tableau d'effectifs et sur chaque ligne « Hasard ». L'AUC-ROC n'en dépend pas.
- **Seuil de 100 par catégorie** (décision du 2026-12-01) : une catégorie d'un sous-groupe n'est mesurée que si elle contient au moins 100 vraies références et 100 négatifs ; sinon le rapport donne les effectifs et la distribution des scores, sans métrique ni intervalle (cases « † » et « — »). La métrique principale, moyenne des trois AUC-PR, n'est donnée que si les trois catégories sont mesurées.
- **Un négatif appartient au sous-groupe de son propre cité**, pas à celui de la référence qu'il remplace : les colonnes sont appliquées telles quelles. La prévalence d'un sous-groupe défini par le cité n'est donc pas celle de la construction du jeu.
- **Comparaisons multiples** : les intervalles ne sont pas corrigés pour le nombre de sous-groupes et de catégories regardés ; un écart isolé à la limite de zéro ne se lit pas comme un résultat.
- « Anglais » inclut les travaux de langue inconnue ; `citing_non_english`, `cited_non_english` et `cited_retracted` sont des colonnes de signalement, jamais des labels ni des entrées d'un modèle ; l'auteur commun (`shares_author`) est en revanche une des onze caractéristiques vues par tous les modèles.

## Repère : ensemble principal entier

| Sous-groupe | Articles citants | facile : vraies références / négatifs (prévalence) | dur : vraies références / négatifs (prévalence) | tres_dur : vraies références / négatifs (prévalence) | Trois catégories |
|---|---|---|---|---|---|
| Ensemble principal entier | 5 954 | 69 930 / 12 096 (14,7 %) | 26 076 / 4 611 (15,0 %) | 67 044 / 11 606 (14,8 %) | 163 050 / 28 313 (14,8 %) |

105 arêtes de l'ensemble principal du test n'ont pas de catégorie thématique connue : elles ne sont comptées dans aucune colonne et ne sont mesurées nulle part.

| Sous-groupe | Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | AUC-ROC facile / dur / tres_dur |
|---|---|---|---|---|---|---|
| Ensemble principal entier | `gat_3` | 0,749 [0,744 ; 0,755] | 0,870 [0,865 ; 0,876] | 0,725 [0,710 ; 0,738] | 0,654 [0,644 ; 0,663] | 0,963 / 0,907 / 0,876 |
| Ensemble principal entier | `han_2_pp_loops` | 0,735 [0,729 ; 0,741] | 0,855 [0,850 ; 0,861] | 0,717 [0,703 ; 0,731] | 0,633 [0,623 ; 0,643] | 0,958 / 0,903 / 0,871 |
| Ensemble principal entier | `han_2` | 0,727 [0,720 ; 0,733] | 0,849 [0,843 ; 0,855] | 0,707 [0,692 ; 0,721] | 0,624 [0,614 ; 0,634] | 0,957 / 0,901 / 0,869 |
| Ensemble principal entier | `mlp_embeddings_11` | 0,717 [0,711 ; 0,724] | 0,839 [0,833 ; 0,846] | 0,696 [0,682 ; 0,712] | 0,617 [0,605 ; 0,627] | 0,956 / 0,898 / 0,871 |
| Ensemble principal entier | `gradient_boosting_11` | 0,666 [0,659 ; 0,674] | 0,812 [0,804 ; 0,820] | 0,649 [0,633 ; 0,666] | 0,538 [0,526 ; 0,549] | 0,949 / 0,882 / 0,852 |
| Ensemble principal entier | `mlp_cited_only` | 0,171 [0,169 ; 0,175] | 0,180 [0,175 ; 0,185] | 0,170 [0,164 ; 0,177] | 0,164 [0,161 ; 0,167] | 0,558 / 0,542 / 0,534 |
| Ensemble principal entier | Hasard | 0,148 | 0,147 | 0,150 | 0,148 | 0,500 / 0,500 / 0,500 |

| Sous-groupe | Écart | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|
| Ensemble principal entier | `gat_3` − `mlp_embeddings_11` | +0,032 [+0,029 ; +0,035] | +0,031 [+0,027 ; +0,034] | +0,028 [+0,021 ; +0,034] | +0,037 [+0,032 ; +0,043] |
| Ensemble principal entier | `gat_3` − `han_2_pp_loops` | +0,014 [+0,012 ; +0,016] | +0,015 [+0,013 ; +0,016] | +0,007 [+0,003 ; +0,011] | +0,021 [+0,017 ; +0,024] |

## 1. Articles non anglais

Deux coupes séparées : selon la langue de l'article citant, puis selon celle du travail cité. Effectifs : vraies références / négatifs (prévalence) ; « † » : catégorie sous le seuil de 100.

| Sous-groupe | Articles citants | facile : vraies références / négatifs (prévalence) | dur : vraies références / négatifs (prévalence) | tres_dur : vraies références / négatifs (prévalence) | Trois catégories |
|---|---|---|---|---|---|
| Citant non anglais | 348 | 1 914 / 333 (14,8 %) | 541 / 93 (14,7 %) † | 1 585 / 266 (14,4 %) | 4 040 / 692 (14,6 %) |
| Citant anglais ou de langue inconnue | 5 606 | 68 016 / 11 763 (14,7 %) | 25 535 / 4 518 (15,0 %) | 65 459 / 11 340 (14,8 %) | 159 010 / 27 621 (14,8 %) |
| Cité non anglais | 980 | 709 / 149 (17,4 %) | 142 / 28 (16,5 %) † | 788 / 118 (13,0 %) | 1 639 / 295 (15,3 %) |
| Cité anglais ou de langue inconnue | 5 946 | 69 221 / 11 947 (14,7 %) | 25 934 / 4 583 (15,0 %) | 66 256 / 11 488 (14,8 %) | 161 411 / 28 018 (14,8 %) |

Croisement des deux colonnes, en effectifs seulement :

| Arêtes | Articles citants | facile | dur | tres_dur | Trois catégories |
|---|---|---|---|---|---|
| Citant non anglais, cité non anglais | 202 | 256 / 5 (1,9 %) | 41 / 0 (0,0 %) | 314 / 15 (4,6 %) | 611 / 20 (3,2 %) |
| Citant non anglais, cité anglais | 342 | 1 658 / 328 (16,5 %) | 500 / 93 (15,7 %) | 1 271 / 251 (16,5 %) | 3 429 / 672 (16,4 %) |
| Citant anglais, cité non anglais | 778 | 453 / 144 (24,1 %) | 101 / 28 (21,7 %) | 474 / 103 (17,9 %) | 1 028 / 275 (21,1 %) |
| Citant anglais, cité anglais | 5 604 | 67 563 / 11 619 (14,7 %) | 25 434 / 4 490 (15,0 %) | 64 985 / 11 237 (14,7 %) | 157 982 / 27 346 (14,8 %) |

Quand le cité est non anglais, 37,3 % des vraies références ont aussi un citant non anglais, contre 6,8 % des négatifs : dans ce sous-groupe, la langue du citant est à elle seule un indice du label, que les modèles ne voient pas directement mais que le texte des embeddings peut porter.

Métriques (moyenne des graines, intervalle du bootstrap entre crochets) :

| Sous-groupe | Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | AUC-ROC facile / dur / tres_dur |
|---|---|---|---|---|---|---|
| Citant non anglais | `gat_3` | — | 0,854 [0,823 ; 0,883] | — | 0,619 [0,558 ; 0,668] | 0,946 / — / 0,850 |
| Citant non anglais | `han_2_pp_loops` | — | 0,818 [0,781 ; 0,851] | — | 0,554 [0,489 ; 0,614] | 0,935 / — / 0,836 |
| Citant non anglais | `han_2` | — | 0,789 [0,747 ; 0,828] | — | 0,517 [0,453 ; 0,583] | 0,931 / — / 0,828 |
| Citant non anglais | `mlp_embeddings_11` | — | 0,755 [0,708 ; 0,800] | — | 0,513 [0,453 ; 0,587] | 0,924 / — / 0,833 |
| Citant non anglais | `gradient_boosting_11` | — | 0,708 [0,651 ; 0,765] | — | 0,413 [0,356 ; 0,486] | 0,908 / — / 0,794 |
| Citant non anglais | `mlp_cited_only` | — | 0,148 [0,128 ; 0,177] | — | 0,143 [0,129 ; 0,164] | 0,473 / — / 0,502 |
| Citant non anglais | Hasard | — | 0,148 | — | 0,144 | 0,500 / — / 0,500 |
| Citant anglais ou de langue inconnue | `gat_3` | 0,750 [0,744 ; 0,756] | 0,870 [0,865 ; 0,876] | 0,724 [0,709 ; 0,738] | 0,655 [0,645 ; 0,665] | 0,963 / 0,907 / 0,876 |
| Citant anglais ou de langue inconnue | `han_2_pp_loops` | 0,736 [0,730 ; 0,743] | 0,857 [0,851 ; 0,863] | 0,717 [0,702 ; 0,731] | 0,635 [0,625 ; 0,646] | 0,958 / 0,903 / 0,872 |
| Citant anglais ou de langue inconnue | `han_2` | 0,728 [0,722 ; 0,734] | 0,851 [0,844 ; 0,857] | 0,707 [0,692 ; 0,722] | 0,627 [0,617 ; 0,637] | 0,957 / 0,901 / 0,869 |
| Citant anglais ou de langue inconnue | `mlp_embeddings_11` | 0,719 [0,713 ; 0,726] | 0,841 [0,835 ; 0,848] | 0,697 [0,682 ; 0,713] | 0,619 [0,608 ; 0,630] | 0,957 / 0,898 / 0,871 |
| Citant anglais ou de langue inconnue | `gradient_boosting_11` | 0,671 [0,664 ; 0,678] | 0,814 [0,806 ; 0,822] | 0,652 [0,636 ; 0,669] | 0,547 [0,536 ; 0,558] | 0,950 / 0,883 / 0,855 |
| Citant anglais ou de langue inconnue | `mlp_cited_only` | 0,172 [0,169 ; 0,175] | 0,181 [0,176 ; 0,187] | 0,170 [0,164 ; 0,177] | 0,165 [0,161 ; 0,168] | 0,560 / 0,542 / 0,535 |
| Citant anglais ou de langue inconnue | Hasard | 0,148 | 0,147 | 0,150 | 0,148 | 0,500 / 0,500 / 0,500 |
| Cité non anglais | `gat_3` | — | 0,922 [0,889 ; 0,950] | — | 0,733 [0,662 ; 0,802] | 0,970 / — / 0,889 |
| Cité non anglais | `han_2_pp_loops` | — | 0,882 [0,841 ; 0,917] | — | 0,706 [0,634 ; 0,778] | 0,957 / — / 0,865 |
| Cité non anglais | `han_2` | — | 0,877 [0,832 ; 0,916] | — | 0,688 [0,609 ; 0,768] | 0,957 / — / 0,871 |
| Cité non anglais | `mlp_embeddings_11` | — | 0,869 [0,818 ; 0,914] | — | 0,630 [0,537 ; 0,720] | 0,956 / — / 0,859 |
| Cité non anglais | `gradient_boosting_11` | — | 0,797 [0,734 ; 0,852] | — | 0,514 [0,417 ; 0,619] | 0,932 / — / 0,834 |
| Cité non anglais | `mlp_cited_only` | — | 0,243 [0,193 ; 0,310] | — | 0,158 [0,124 ; 0,206] | 0,591 / — / 0,559 |
| Cité non anglais | Hasard | — | 0,174 | — | 0,130 | 0,500 / — / 0,500 |
| Cité anglais ou de langue inconnue | `gat_3` | 0,749 [0,743 ; 0,754] | 0,869 [0,864 ; 0,875] | 0,723 [0,709 ; 0,737] | 0,653 [0,643 ; 0,663] | 0,963 / 0,906 / 0,876 |
| Cité anglais ou de langue inconnue | `han_2_pp_loops` | 0,735 [0,728 ; 0,741] | 0,855 [0,849 ; 0,861] | 0,716 [0,702 ; 0,730] | 0,632 [0,622 ; 0,643] | 0,958 / 0,903 / 0,871 |
| Cité anglais ou de langue inconnue | `han_2` | 0,726 [0,720 ; 0,733] | 0,849 [0,842 ; 0,855] | 0,706 [0,691 ; 0,720] | 0,624 [0,614 ; 0,634] | 0,957 / 0,901 / 0,869 |
| Cité anglais ou de langue inconnue | `mlp_embeddings_11` | 0,717 [0,711 ; 0,724] | 0,839 [0,832 ; 0,846] | 0,696 [0,681 ; 0,711] | 0,617 [0,606 ; 0,628] | 0,956 / 0,898 / 0,871 |
| Cité anglais ou de langue inconnue | `gradient_boosting_11` | 0,667 [0,660 ; 0,675] | 0,812 [0,804 ; 0,820] | 0,649 [0,633 ; 0,666] | 0,541 [0,529 ; 0,552] | 0,950 / 0,882 / 0,853 |
| Cité anglais ou de langue inconnue | `mlp_cited_only` | 0,171 [0,168 ; 0,174] | 0,179 [0,174 ; 0,185] | 0,170 [0,164 ; 0,177] | 0,164 [0,161 ; 0,168] | 0,557 / 0,541 / 0,534 |
| Cité anglais ou de langue inconnue | Hasard | 0,148 | 0,147 | 0,150 | 0,148 | 0,500 / 0,500 / 0,500 |

Écarts dans chaque sous-groupe :

| Sous-groupe | Écart | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|
| Citant non anglais | `gat_3` − `mlp_embeddings_11` | — | +0,100 [+0,073 ; +0,127] | — | +0,102 [+0,058 ; +0,147] |
| Citant non anglais | `gat_3` − `han_2_pp_loops` | — | +0,036 [+0,022 ; +0,050] | — | +0,064 [+0,038 ; +0,093] |
| Citant anglais ou de langue inconnue | `gat_3` − `mlp_embeddings_11` | +0,030 [+0,027 ; +0,034] | +0,029 [+0,026 ; +0,032] | +0,027 [+0,020 ; +0,033] | +0,036 [+0,031 ; +0,041] |
| Citant anglais ou de langue inconnue | `gat_3` − `han_2_pp_loops` | +0,013 [+0,011 ; +0,015] | +0,014 [+0,012 ; +0,016] | +0,007 [+0,003 ; +0,011] | +0,019 [+0,016 ; +0,022] |
| Cité non anglais | `gat_3` − `mlp_embeddings_11` | — | +0,053 [+0,027 ; +0,083] | — | +0,102 [+0,046 ; +0,172] |
| Cité non anglais | `gat_3` − `han_2_pp_loops` | — | +0,041 [+0,023 ; +0,060] | — | +0,027 [+0,002 ; +0,054] |
| Cité anglais ou de langue inconnue | `gat_3` − `mlp_embeddings_11` | +0,031 [+0,028 ; +0,034] | +0,030 [+0,027 ; +0,034] | +0,028 [+0,021 ; +0,034] | +0,036 [+0,031 ; +0,041] |
| Cité anglais ou de langue inconnue | `gat_3` − `han_2_pp_loops` | +0,014 [+0,012 ; +0,016] | +0,014 [+0,012 ; +0,016] | +0,007 [+0,003 ; +0,011] | +0,020 [+0,017 ; +0,024] |

Catégories sous le seuil : distribution des scores (score moyen des graines par arête), sans métrique.

| Sous-groupe | Catégorie | Modèle | Vraies références | Score moyen | Médiane [Q1 ; Q3] | Négatifs | Score moyen | Médiane [Q1 ; Q3] |
|---|---|---|---|---|---|---|---|---|
| Citant non anglais | dur | `gat_3` | 541 | 0,135 | 0,074 [0,028 ; 0,187] | 93 | 0,671 | 0,832 [0,389 ; 0,939] |
| Citant non anglais | dur | `han_2_pp_loops` | 541 | 0,158 | 0,100 [0,034 ; 0,225] | 93 | 0,663 | 0,746 [0,393 ; 0,937] |
| Citant non anglais | dur | `han_2` | 541 | 0,167 | 0,094 [0,035 ; 0,238] | 93 | 0,656 | 0,794 [0,336 ; 0,939] |
| Citant non anglais | dur | `mlp_embeddings_11` | 541 | 0,192 | 0,097 [0,034 ; 0,267] | 93 | 0,668 | 0,799 [0,377 ; 0,933] |
| Citant non anglais | dur | `gradient_boosting_11` | 541 | 0,186 | 0,116 [0,041 ; 0,273] | 93 | 0,533 | 0,598 [0,242 ; 0,819] |
| Citant non anglais | dur | `mlp_cited_only` | 541 | 0,136 | 0,139 [0,117 ; 0,159] | 93 | 0,145 | 0,144 [0,127 ; 0,160] |
| Cité non anglais | dur | `gat_3` | 142 | 0,087 | 0,043 [0,014 ; 0,125] | 28 | 0,731 | 0,853 [0,564 ; 0,973] |
| Cité non anglais | dur | `han_2_pp_loops` | 142 | 0,093 | 0,057 [0,020 ; 0,129] | 28 | 0,699 | 0,835 [0,529 ; 0,961] |
| Cité non anglais | dur | `han_2` | 142 | 0,104 | 0,050 [0,025 ; 0,130] | 28 | 0,668 | 0,796 [0,357 ; 0,950] |
| Cité non anglais | dur | `mlp_embeddings_11` | 142 | 0,142 | 0,065 [0,025 ; 0,230] | 28 | 0,703 | 0,762 [0,568 ; 0,920] |
| Cité non anglais | dur | `gradient_boosting_11` | 142 | 0,133 | 0,077 [0,029 ; 0,203] | 28 | 0,493 | 0,481 [0,276 ; 0,750] |
| Cité non anglais | dur | `mlp_cited_only` | 142 | 0,132 | 0,128 [0,118 ; 0,147] | 28 | 0,146 | 0,144 [0,134 ; 0,159] |

**Conclusion.** **Articles non anglais** (prévalence : citant non anglais 14,6 % ; citant anglais ou de langue inconnue 14,8 % ; cité non anglais 15,3 % ; cité anglais ou de langue inconnue 14,8 %) : l'écart `gat_3` − `mlp_embeddings_11` est positif avec un intervalle hors de zéro dans 10 des 10 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,027 à +0,102) ; l'écart `gat_3` − `han_2_pp_loops` est positif avec un intervalle hors de zéro dans 10 des 10 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,007 à +0,064). Cases sous le seuil, sans métrique : citant non anglais, dur ; cité non anglais, dur.

## 2. Citations vers des travaux rétractés

| Sous-groupe | Articles citants | facile : vraies références / négatifs (prévalence) | dur : vraies références / négatifs (prévalence) | tres_dur : vraies références / négatifs (prévalence) | Trois catégories |
|---|---|---|---|---|---|
| Cité rétracté | 170 | 74 / 14 (15,9 %) † | 11 / 5 (31,2 %) † | 69 / 13 (15,9 %) † | 154 / 32 (17,2 %) |
| Cité non rétracté | 5 954 | 69 856 / 12 082 (14,7 %) | 26 065 / 4 606 (15,0 %) | 66 975 / 11 593 (14,8 %) | 162 896 / 28 281 (14,8 %) |

Aucune catégorie du sous-groupe n'atteint le seuil de 100 vraies références et 100 négatifs : ni métrique ni intervalle. Distribution des scores, toutes catégories réunies (score moyen des graines par arête ; un score élevé désigne une référence jugée non pertinente) :

| Sous-groupe | Catégorie | Modèle | Vraies références | Score moyen | Médiane [Q1 ; Q3] | Négatifs | Score moyen | Médiane [Q1 ; Q3] |
|---|---|---|---|---|---|---|---|---|
| Cité rétracté | toutes | `gat_3` | 154 | 0,074 | 0,026 [0,006 ; 0,078] | 32 | 0,544 | 0,565 [0,186 ; 0,930] |
| Cité rétracté | toutes | `han_2_pp_loops` | 154 | 0,089 | 0,029 [0,009 ; 0,097] | 32 | 0,509 | 0,411 [0,178 ; 0,874] |
| Cité rétracté | toutes | `han_2` | 154 | 0,106 | 0,037 [0,011 ; 0,145] | 32 | 0,534 | 0,600 [0,217 ; 0,917] |
| Cité rétracté | toutes | `mlp_embeddings_11` | 154 | 0,131 | 0,042 [0,009 ; 0,132] | 32 | 0,586 | 0,642 [0,295 ; 0,927] |
| Cité rétracté | toutes | `gradient_boosting_11` | 154 | 0,110 | 0,048 [0,018 ; 0,122] | 32 | 0,461 | 0,405 [0,132 ; 0,826] |
| Cité rétracté | toutes | `mlp_cited_only` | 154 | 0,133 | 0,130 [0,111 ; 0,146] | 32 | 0,148 | 0,145 [0,135 ; 0,163] |

Vraies références seulement, `gat_3` : celles dont le cité est rétracté contre les autres vraies références du test. Les 154 vraies références vers un travail rétracté dépassent 100 : l'écart de score moyen porte un intervalle en global seulement, brut puis après avoir donné aux autres références le mélange de catégories thématiques des références vers un travail rétracté. Le global brut compte aussi 105 vraies références de catégorie inconnue, absentes des lignes par catégorie.

| Portée | Vers un rétracté | Score moyen | Médiane [Q1 ; Q3] | Autres vraies références | Score moyen | Médiane [Q1 ; Q3] | Écart de score moyen |
|---|---|---|---|---|---|---|---|
| Global, brut | 154 | 0,074 | 0,026 [0,006 ; 0,078] | 163 001 | 0,072 | 0,021 [0,005 ; 0,074] | +0,002 [−0,016 ; +0,023] (n.s.) |
| Global, mélange de catégories égal | 154 | 0,074 | 0,026 [0,006 ; 0,078] | 163 001 | 0,067 | — | +0,007 [−0,010 ; +0,027] (n.s.) |
| facile | 74 | 0,063 | 0,026 [0,006 ; 0,074] | 69 856 | 0,065 | 0,011 [0,002 ; 0,055] | — |
| dur | 11 | 0,188 | 0,148 [0,021 ; 0,283] | 26 065 | 0,119 | 0,046 [0,013 ; 0,143] | — |
| tres_dur | 69 | 0,068 | 0,020 [0,006 ; 0,066] | 66 975 | 0,061 | 0,026 [0,008 ; 0,070] | — |

Part des vraies références dont le score atteint le seuil de F1 de leur catégorie (choisi sur la validation, moyenne des graines) : 4,7 % vers un travail rétracté, 5,3 % pour les autres.

**Conclusion.** **Travaux rétractés** : 154 vraies références et 32 négatifs, sous le seuil de 100 : aucune métrique. Score moyen de `gat_3` sur les vraies références vers un travail rétracté : 0,074 contre 0,072 pour les autres vraies références ; écart +0,002 [−0,016 ; +0,023] (n.s.), et +0,007 [−0,010 ; +0,027] (n.s.) à mélange de catégories égal : aucun écart établi entre les deux groupes.

## 3. Auteur commun entre le citant et le cité

Auteur commun : `shares_author`, au moins un auteur partagé par le citant et le cité. L'écart de prévalence entre les deux groupes vient de la construction du jeu (limite connue du pilote : trop peu de candidats négatifs partageant un auteur). « † » : catégorie sous le seuil de 100.

| Sous-groupe | Articles citants | facile : vraies références / négatifs (prévalence) | dur : vraies références / négatifs (prévalence) | tres_dur : vraies références / négatifs (prévalence) | Trois catégories |
|---|---|---|---|---|---|
| Avec auteur commun | 2 247 | 3 562 / 218 (5,8 %) | 843 / 53 (5,9 %) † | 3 363 / 218 (6,1 %) | 7 768 / 489 (5,9 %) |
| Sans auteur commun | 5 954 | 66 368 / 11 878 (15,2 %) | 25 233 / 4 558 (15,3 %) | 63 681 / 11 388 (15,2 %) | 155 282 / 27 824 (15,2 %) |

Métriques (moyenne des graines, intervalle du bootstrap entre crochets) :

| Sous-groupe | Modèle | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur | AUC-ROC facile / dur / tres_dur |
|---|---|---|---|---|---|---|
| Avec auteur commun | `gat_3` | — | 0,414 [0,342 ; 0,482] | — | 0,327 [0,270 ; 0,391] | 0,868 / — / 0,840 |
| Avec auteur commun | `han_2_pp_loops` | — | 0,368 [0,301 ; 0,439] | — | 0,298 [0,244 ; 0,361] | 0,865 / — / 0,827 |
| Avec auteur commun | `han_2` | — | 0,393 [0,324 ; 0,462] | — | 0,320 [0,265 ; 0,383] | 0,866 / — / 0,835 |
| Avec auteur commun | `mlp_embeddings_11` | — | 0,368 [0,298 ; 0,439] | — | 0,287 [0,233 ; 0,351] | 0,854 / — / 0,832 |
| Avec auteur commun | `gradient_boosting_11` | — | 0,363 [0,300 ; 0,442] | — | 0,256 [0,207 ; 0,322] | 0,868 / — / 0,826 |
| Avec auteur commun | `mlp_cited_only` | — | 0,066 [0,055 ; 0,083] | — | 0,073 [0,062 ; 0,087] | 0,542 / — / 0,574 |
| Avec auteur commun | Hasard | — | 0,058 | — | 0,061 | 0,500 / — / 0,500 |
| Sans auteur commun | `gat_3` | 0,755 [0,749 ; 0,760] | 0,876 [0,870 ; 0,881] | 0,728 [0,714 ; 0,742] | 0,659 [0,650 ; 0,669] | 0,964 / 0,907 / 0,876 |
| Sans auteur commun | `han_2_pp_loops` | 0,741 [0,734 ; 0,747] | 0,862 [0,856 ; 0,867] | 0,721 [0,707 ; 0,735] | 0,639 [0,629 ; 0,649] | 0,959 / 0,903 / 0,871 |
| Sans auteur commun | `han_2` | 0,732 [0,725 ; 0,738] | 0,855 [0,849 ; 0,861] | 0,711 [0,696 ; 0,725] | 0,630 [0,619 ; 0,640] | 0,958 / 0,901 / 0,869 |
| Sans auteur commun | `mlp_embeddings_11` | 0,723 [0,716 ; 0,729] | 0,845 [0,839 ; 0,852] | 0,700 [0,686 ; 0,715] | 0,622 [0,611 ; 0,632] | 0,957 / 0,898 / 0,871 |
| Sans auteur commun | `gradient_boosting_11` | 0,671 [0,664 ; 0,679] | 0,818 [0,810 ; 0,825] | 0,654 [0,638 ; 0,671] | 0,543 [0,531 ; 0,554] | 0,951 / 0,882 / 0,852 |
| Sans auteur commun | `mlp_cited_only` | 0,174 [0,172 ; 0,178] | 0,183 [0,178 ; 0,189] | 0,173 [0,166 ; 0,180] | 0,167 [0,164 ; 0,171] | 0,555 / 0,541 / 0,532 |
| Sans auteur commun | Hasard | 0,152 | 0,152 | 0,153 | 0,152 | 0,500 / 0,500 / 0,500 |

Écarts dans chaque sous-groupe :

| Sous-groupe | Écart | Métrique principale | AUC-PR facile | AUC-PR dur | AUC-PR tres_dur |
|---|---|---|---|---|---|
| Avec auteur commun | `gat_3` − `mlp_embeddings_11` | — | +0,046 [+0,016 ; +0,076] | — | +0,039 [+0,010 ; +0,068] |
| Avec auteur commun | `gat_3` − `han_2_pp_loops` | — | +0,044 [+0,022 ; +0,070] | — | +0,029 [+0,011 ; +0,049] |
| Sans auteur commun | `gat_3` − `mlp_embeddings_11` | +0,032 [+0,029 ; +0,035] | +0,030 [+0,027 ; +0,034] | +0,028 [+0,021 ; +0,034] | +0,037 [+0,032 ; +0,043] |
| Sans auteur commun | `gat_3` − `han_2_pp_loops` | +0,014 [+0,012 ; +0,016] | +0,014 [+0,012 ; +0,016] | +0,007 [+0,003 ; +0,011] | +0,020 [+0,017 ; +0,024] |

Catégories sous le seuil : distribution des scores (score moyen des graines par arête), sans métrique.

| Sous-groupe | Catégorie | Modèle | Vraies références | Score moyen | Médiane [Q1 ; Q3] | Négatifs | Score moyen | Médiane [Q1 ; Q3] |
|---|---|---|---|---|---|---|---|---|
| Avec auteur commun | dur | `gat_3` | 843 | 0,075 | 0,027 [0,011 ; 0,079] | 53 | 0,331 | 0,250 [0,110 ; 0,505] |
| Avec auteur commun | dur | `han_2_pp_loops` | 843 | 0,089 | 0,034 [0,013 ; 0,099] | 53 | 0,350 | 0,283 [0,143 ; 0,533] |
| Avec auteur commun | dur | `han_2` | 843 | 0,085 | 0,034 [0,012 ; 0,096] | 53 | 0,344 | 0,303 [0,122 ; 0,537] |
| Avec auteur commun | dur | `mlp_embeddings_11` | 843 | 0,088 | 0,036 [0,014 ; 0,087] | 53 | 0,337 | 0,222 [0,107 ; 0,530] |
| Avec auteur commun | dur | `gradient_boosting_11` | 843 | 0,070 | 0,024 [0,012 ; 0,063] | 53 | 0,258 | 0,180 [0,065 ; 0,399] |
| Avec auteur commun | dur | `mlp_cited_only` | 843 | 0,132 | 0,134 [0,116 ; 0,146] | 53 | 0,134 | 0,136 [0,118 ; 0,147] |

**Conclusion.** **Auteur commun** (prévalence : avec auteur commun 5,9 % ; sans auteur commun 15,2 % ; les AUC-PR des deux groupes ne se comparent pas directement) : l'écart `gat_3` − `mlp_embeddings_11` est positif avec un intervalle hors de zéro dans 5 des 5 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,028 à +0,046) ; l'écart `gat_3` − `han_2_pp_loops` est positif avec un intervalle hors de zéro dans 5 des 5 cases mesurées (sous-groupe × catégorie ; AUC-PR, de +0,007 à +0,044). Cases sous le seuil, sans métrique : avec auteur commun, dur.
