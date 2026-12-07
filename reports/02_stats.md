# Phase 2 — nettoyage, tables normalisées et statistiques

Rapport généré par `citation_relevance.data.stats` le 2026-11-29 01:11:43 UTC, à partir des tables de `data/processed/pilot/`. Données extraites d'OpenAlex le 2026-11-29.

## Nettoyage

| | Articles du corpus | Travaux cités |
|---|---|---|
| Lus | 20 000 | 441 086 |
| Retirés : sans titre | 2 | 95 |
| Retirés : résumé de moins de 50 mots | 189 | 0 |
| Retirés : doublon fusionné | 2 | 1 485 |
| Retirés : identifiant répété | 0 | 0 |
| **Gardés** | **19 807** | **439 506** |

- Le filtre « résumé de moins de 50 mots » ne s'applique qu'aux articles du corpus ; un travail cité est gardé dès qu'il a un titre.
- Doublons fusionnés : 0 par DOI identique, 1 487 par titre normalisé + année + auteur commun. Les citations vers un doublon sont redirigées vers le travail gardé.

| Citations | À classer (citant dans le corpus) | Contexte (citant hors corpus) |
|---|---|---|
| listées dans les données brutes | 743 836 | 15 802 047 |
| **conservées** | 734 216 | 6 239 521 |
| … dont redirigées vers le représentant d'un doublon | 3 027 | 43 542 |
| perdues : article citant retiré | 4 848 | 0 |
| perdues : cité sans métadonnées (jamais téléchargé) | 3 457 | 9 552 639 |
| perdues : cité retiré au nettoyage | 180 | 628 |
| perdues : boucle créée par une fusion | 12 | 20 |
| perdues : arête répétée après fusion | 1 123 | 9 239 |

## Nœuds et arêtes par type

| Nœuds | Nombre |
|---|---|
| Articles du corpus | 19 807 |
| Travaux cités (hors corpus) | 439 506 |
| Auteurs | 766 897 |
| Institutions | 31 517 |
| Sources | 31 938 |
| Topics | 4 203 |
| **Articles au total** | **459 313** |

| Arêtes | Nombre |
|---|---|
| cites — à classer (citant dans le corpus) | 734 216 |
| cites — contexte | 6 239 521 |
| written_by | 1 666 094 |
| affiliated_with | 1 863 695 |
| has_topic | 1 376 250 |
| published_in | 445 046 |

- `affiliated_with` compte les triplets (article, auteur, institution) ; cela représente 1 057 139 paires auteur-institution distinctes.
- Parmi les 734 216 arêtes à classer, 6 902 (0,9 %) pointent vers un autre article du corpus.

![Nœuds et arêtes par type](figures/02_nodes_edges.png)

## Références par article du corpus

| | Moyenne | P5 | P25 | Médiane | P75 | P95 | P99 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Listées par OpenAlex | 37,3 | 11 | 20 | 31 | 46 | 80 | 143 | 10 | 628 |
| Conservées dans `cites` | 37,1 | 11 | 20 | 31 | 46 | 80 | 141 | 6 | 626 |

- Part des références conservées : 99,4 % (734 216 sur 738 988).
- Articles passés sous 10 références conservées : 34, dont 0 sans aucune.

![Distribution du nombre de références](figures/02_references_per_article.png)

## Articles par année

| Année | Éligibles dans OpenAlex | Corpus après nettoyage | Références listées (moy.) | Citations reçues (médiane) | Citations reçues (moy.) | Jamais cités |
|---|---|---|---|---|---|---|
| 2017 | 9 433 | 1 965 | 30,8 | 11 | 40,8 | 11,2 % |
| 2018 | 11 286 | 1 979 | 32,4 | 12 | 52,6 | 8,9 % |
| 2019 | 14 393 | 1 976 | 35,1 | 12 | 51,1 | 9,8 % |
| 2020 | 18 396 | 1 983 | 37,2 | 14 | 45,9 | 7,4 % |
| 2021 | 22 829 | 1 984 | 38,6 | 13 | 38,9 | 6,6 % |
| 2022 | 27 491 | 1 980 | 40,2 | 11 | 31,5 | 7,0 % |
| 2023 | 32 488 | 1 984 | 40,9 | 9 | 26,2 | 8,7 % |
| 2024 | 41 184 | 1 988 | 41,0 | 7 | 17,6 | 11,9 % |
| 2025 | 51 391 | 1 989 | 39,9 | 3 | 19,2 | 23,0 % |
| 2026 | 53 888 | 1 979 | 37,0 | 0 | 1,7 | 64,5 % |

![Articles par année](figures/02_articles_per_year.png)

## Auto-citations

Une arête est une auto-citation quand l'article citant et le travail cité ont au moins un auteur commun (même identifiant d'auteur OpenAlex).

- Arêtes à classer dont les deux articles ont des auteurs : 713 238 sur 734 216.
- Auto-citations : **52 326**, soit **7,3 %** de ces arêtes.
- Par année du citant : de 4,3 % (2026) à 10,0 % (2017).
- Articles du corpus avec au moins une auto-citation : 11 593 sur 19 807.
- La part baisse avec l'année du citant. Cause non établie : ce peut être une évolution réelle ou un identifiant d'auteur moins bien consolidé par OpenAlex pour les publications récentes.

![Part des auto-citations](figures/02_self_citations.png)

## Articles rétractés cités

- Travaux rétractés cités par le corpus : **494**.
- Citations vers ces travaux : **590**, faites par 504 articles du corpus.
- Articles du corpus eux-mêmes rétractés : 0.

![Citations de travaux rétractés](figures/02_retracted_cited.png)

## Anomalies

### Années récentes incomplètes (2025-2026)

- L'extraction date du 2026-11-29 : l'année 2026 n'est pas terminée et l'indexation d'OpenAlex a du retard sur les publications récentes. Les 53 888 articles éligibles de 2026 sont un minimum provisoire.
- 2025 : médiane de 3 citations reçues par article, contre 12 (médiane des années 2017-2024) ; 23,0 % des articles n'ont encore jamais été cités.
- 2026 : médiane de 0 citations reçues par article, contre 12 (médiane des années 2017-2024) ; 64,5 % des articles n'ont encore jamais été cités.
- Les moyennes de citations sont tirées par quelques articles très cités (maximum 19 574 citations, 99e centile 362) : préférer la médiane.
- Références listées par article : 37,0 en 2026, contre 41,0 en 2024. Les listes de références des articles récents peuvent être encore partielles.
- Conséquence : `cited_by_count` n'est pas comparable entre années, et toute variable ou étiquette fondée sur les citations reçues doit tenir compte de l'âge de l'article.

![Années récentes](figures/02_recent_years.png)

### Échantillonnage

- Le corpus contient 2 000 articles par année par construction (tirage aléatoire), alors que la population éligible passe de 9 433 en 2017 à 53 888 en 2026. Le taux de sondage va donc de 20,8 % à 3,7 % : les années anciennes sont sur-représentées par rapport à la production réelle.
- Seules 6 902 arêtes à classer relient deux articles du corpus : le graphe interne au corpus est très peu dense, presque toutes les arêtes pointent vers des travaux cités hors corpus.
- Les arêtes de contexte sont partielles : sur 15 802 047 références listées par les travaux cités, seules 6 239 521 (39,5 %) pointent vers un article présent dans les tables.

### Dates

- Arêtes à classer dont le travail cité est postérieur à l'article citant : 2 624, dont 1 018 avec deux ans d'écart ou plus (préprints datés avant leur version finale, erreurs de date).
- Travaux cités sans année de publication : 1 971 ; antérieurs à 1900 : 140 (le plus ancien : 1617) ; postérieurs à 2026 : 1.

### Contenu

- Articles du corpus non anglais : 1 006 (5,1 %) ; principales langues : id 281, es 192, tr 106, pt 102, fr 70.
- Résumés de plus de 1 000 mots dans le corpus : 6 (maximum 4 968 mots) ; probablement du texte intégral ou plusieurs résumés concaténés.
- Travaux cités sans résumé : 118 976 (27,1 %) ; avec un résumé de moins de 50 mots : 7 706. 187 197 arêtes à classer pointent vers un travail sans résumé.
- Types inhabituels parmi les travaux cités : paratext 344, erratum 116, retraction 30, editorial 1 440, letter 159, dataset 917, peer-review 7, other 845.
- Travaux cités masqués par défaut dans les listes d'OpenAlex (qualité de métadonnées moindre) : 7 567.

### Auteurs et sources

- Articles sans aucun auteur identifié : 354 dans le corpus, 7 836 parmi les cités. L'auto-citation est indéterminable pour 20 978 arêtes à classer.
- Listes d'auteurs plafonnées : 34 articles ont 100 auteurs, le maximum renvoyé par l'API ; leur liste est tronquée.
- Articles sans source : 165 dans le corpus, 14 102 parmi les cités.

### Doublons et valeurs extrêmes

- Paires « même titre, auteur commun, années différentes » non fusionnées (préprint et version publiée) : 1 846. Une citation du préprint et une de la version publiée comptent comme deux travaux cités distincts.
- Article du corpus avec le plus de références : `W4362724099` (628 références, 2023) ; 88 articles en listent plus de 200.
