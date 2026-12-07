# Phase 4 — caractéristiques des arêtes

Rapport généré par `citation_relevance.features.report` le 2026-11-29 02:42:40 UTC, à partir de `data/processed/pilot_features/`.

## Point d'arrêt

- Non déclenché : l'AUC de la structure seule reste sous 0,95 dans chaque catégorie.

## Ce qui est calculé

- 728 583 arêtes étiquetées (train 416 351, val 80 086, test 232 146), 10 caractéristiques.
- Embeddings : `allenai/specter2_base` avec l'adaptateur `allenai/specter2`, texte « titre [SEP] résumé », titre seul quand le cité n'a pas de résumé.
- **Visibilité** : les quatre caractéristiques de structure sont calculées sur le graphe observé restreint aux arêtes visibles au split de l'article (train ; train + val ; tout). Les références mises de côté n'y figurent pas ; les négatifs injectés y figurent comme les vraies références.
- Aucune caractéristique n'utilise `cited_by_count` brut : seul le rang centile dans l'année de publication est utilisé.
- Normalisation (`edge_features_normalized.parquet`) : `log1p` pour les comptages et l'écart d'années, puis moyenne et écart-type ajustés sur le train uniquement (`scaler.json`).
- **Lecture** : chaque type de négatif est comparé aux seuls positifs de la même catégorie thématique. Les modèles sont entraînés sur le train et évalués sur le test.

| Caractéristique | Définition |
|---|---|
| similarité cosinus | cosinus entre les embeddings du citant et du cité |
| écart d'années | année du citant − année du cité |
| rang centile de citations du cité | rang parmi les travaux de la même année de publication |
| Jaccard des topics | topics communs / topics de l'un ou l'autre |
| auteur commun, même revue | booléens |
| couplage bibliographique | nombre de références communes au citant et au cité |
| co-citation | nombre d'articles citant à la fois le citant et le cité |
| autres références citant le cité | nombre d'autres références de l'article qui citent le cité |
| co-citation avec les autres références | nombre de travaux tiers citant le cité et au moins une autre référence de l'article |

## Distribution de chaque caractéristique, par label et par type (tous splits)

| | Positifs, autre sous-domaine | `facile` | Positifs, même sous-domaine, autre topic | `dur` | Positifs, même topic | `tres_dur` |
|---|---|---|---|---|---|---|
| similarité cosinus : P10 | 0,838 | 0,769 | 0,841 | 0,787 | 0,883 | 0,851 |
| similarité cosinus : médiane | 0,886 | 0,814 | 0,885 | 0,831 | 0,920 | 0,889 |
| similarité cosinus : P90 | 0,926 | 0,862 | 0,925 | 0,875 | 0,950 | 0,924 |
| écart d'années : P10 | 1 | 1 | 1 | 1 | 1 | 1 |
| écart d'années : médiane | 6 | 6 | 5 | 5 | 4 | 4 |
| écart d'années : P90 | 22 | 22 | 20 | 20 | 16 | 15 |
| rang centile de citations du cité : P10 | 0,161 | 0,159 | 0,216 | 0,221 | 0,186 | 0,181 |
| rang centile de citations du cité : médiane | 0,678 | 0,670 | 0,844 | 0,851 | 0,723 | 0,715 |
| rang centile de citations du cité : P90 | 0,986 | 0,984 | 0,999 | 0,998 | 0,987 | 0,983 |
| Jaccard des topics : P10 | 0,000 | 0,000 | 0,000 | 0,000 | 0,200 | 0,200 |
| Jaccard des topics : médiane | 0,000 | 0,000 | 0,200 | 0,000 | 0,500 | 0,200 |
| Jaccard des topics : P90 | 0,500 | 0,000 | 0,500 | 0,200 | 1,000 | 0,500 |
| auteur commun : part | 7,06 % | 2,38 % | 5,39 % | 2,15 % | 7,84 % | 3,10 % |
| même revue : part | 3,31 % | 2,63 % | 2,12 % | 1,81 % | 3,30 % | 2,35 % |
| couplage bibliographique : part > 0 | 37,9 % | 3,2 % | 46,1 % | 9,1 % | 66,4 % | 33,4 % |
| couplage bibliographique : moyenne | 1,00 | 0,06 | 1,28 | 0,15 | 2,72 | 0,83 |
| couplage bibliographique : P90 | 3 | 0 | 4 | 0 | 7 | 3 |
| co-citation : part > 0 | 5,5 % | 0,4 % | 8,0 % | 1,0 % | 12,7 % | 3,3 % |
| co-citation : moyenne | 0,12 | 0,01 | 0,19 | 0,02 | 0,37 | 0,08 |
| co-citation : P90 | 0 | 0 | 0 | 0 | 1 | 0 |
| autres références citant le cité : part > 0 | 42,1 % | 1,8 % | 49,5 % | 7,6 % | 56,5 % | 17,0 % |
| autres références citant le cité : moyenne | 1,25 | 0,04 | 1,64 | 0,19 | 2,38 | 0,51 |
| autres références citant le cité : P90 | 3 | 0 | 5 | 0 | 7 | 1 |
| co-citation avec les autres références : part > 0 | 65,1 % | 19,1 % | 82,8 % | 52,5 % | 86,3 % | 72,0 % |
| co-citation avec les autres références : moyenne | 63,94 | 13,65 | 156,21 | 69,94 | 82,34 | 44,54 |
| co-citation avec les autres références : P90 | 45 | 2 | 383 | 103 | 192 | 97 |

![Similarité cosinus par catégorie](figures/04_cosine_similarity.png)

## AUC de chaque caractéristique seule (test)

La valeur brute de la caractéristique sert de score. Une AUC sous 0,5 signifie que la caractéristique est plus élevée chez les négatifs.

| Caractéristique | Global | facile | dur | tres_dur |
|---|---|---|---|---|
| similarité cosinus | 0,799 | 0,904 | 0,857 | 0,786 |
| autres références citant le cité | 0,682 | 0,678 | 0,694 | 0,685 |
| couplage bibliographique | 0,673 | 0,665 | 0,689 | 0,693 |
| Jaccard des topics | 0,664 | 0,721 | 0,727 | 0,662 |
| co-citation avec les autres références | 0,642 | 0,698 | 0,655 | 0,593 |
| auteur commun | 0,518 | 0,519 | 0,512 | 0,519 |
| co-citation | 0,512 | 0,508 | 0,513 | 0,516 |
| rang centile de citations du cité | 0,504 | 0,504 | 0,502 | 0,506 |
| même revue | 0,503 | 0,503 | 0,500 | 0,504 |
| écart d'années | 0,500 | 0,499 | 0,507 | 0,498 |

![AUC de chaque caractéristique](figures/04_feature_auc.png)

## Gradient boosting : texte, structure, ensemble (test)

| Variables | Global | facile | dur | tres_dur |
|---|---|---|---|---|
| Texte seul (1) | 0,798 | 0,904 | 0,857 | 0,785 |
| Structure seule (4) | 0,777 | 0,789 | 0,797 | 0,778 |
| Ensemble (10) | 0,876 | 0,927 | 0,875 | 0,848 |

- Texte seul : similarité cosinus. Structure seule : couplage bibliographique, co-citation, autres références citant le cité, co-citation avec les autres références. Ensemble : les dix caractéristiques.

![Texte, structure, ensemble](figures/04_models.png)

## Paires jugeables dans le test

Une paire est jugeable sur le texte quand le citant et le cité sont en anglais et que le cité a un résumé d'au moins 50 mots. L'annotation humaine est tirée parmi ces paires ; le taux de références non pertinentes qu'elle estime vaut pour cette sous-population.

| | Arêtes | Jugeables | Part | Vraies références jugeables | Part |
|---|---|---|---|---|---|
| Tout le test | 232 146 | 172 998 | 74,5 % | 146 919 | 74,5 % |
| Autre sous-domaine | 108 807 | 77 684 | 71,4 % | 66 105 | 71,5 % |
| Même sous-domaine, autre topic | 34 258 | 27 074 | 79,0 % | 22 930 | 79,0 % |
| Même topic | 88 914 | 68 231 | 76,7 % | 57 875 | 76,7 % |
