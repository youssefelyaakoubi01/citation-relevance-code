# Phase 1 — extraction du corpus pilote

Rapport généré par `citation_relevance.data.extract` le 2026-11-29 00:47:40 UTC, à partir des fichiers de `data/raw/pilot/`.

## Requête

- Sous-domaine : Artificial Intelligence = `https://openalex.org/subfields/1702` (sous-domaine du topic principal)
- Filtres : `type=article`, années 2017-2026, avec résumé, au moins 10 références
- Échantillon : 2 000 articles tirés au hasard par année (`sample`, graine 0), pagination par page de 200
- Champs : id, doi, title, publication_year, abstract_inverted_index, referenced_works, authorships, primary_location, topics, cited_by_count, is_retracted, language, type
- Travaux cités : lots de 100 identifiants, en deux passes — la liste par défaut d'OpenAlex, puis `include_xpac=true` pour les travaux qu'OpenAlex masque par défaut dans les listes

## Volumes

| Année | Articles éligibles dans OpenAlex | Articles téléchargés |
|---|---|---|
| 2017 | 9 433 | 2 000 |
| 2018 | 11 286 | 2 000 |
| 2019 | 14 393 | 2 000 |
| 2020 | 18 396 | 2 000 |
| 2021 | 22 829 | 2 000 |
| 2022 | 27 491 | 2 000 |
| 2023 | 32 488 | 2 000 |
| 2024 | 41 184 | 2 000 |
| 2025 | 51 391 | 2 000 |
| 2026 | 53 888 | 2 000 |
| **Total** | 282 779 | **20 000** |

- Articles du corpus : **20 000** (cible 20 000), identifiants uniques : 20 000
- Avec résumé : 20 000 ; rétractés : 0
- Langues : en 18 967, id 282, es 193, tr 106, pt 104, fr 71
- Références par article : moyenne 37.2, médiane 31, min 10, max 628
- Arêtes citant→cité : **743 836**
- Travaux cités distincts : **447 286**, dont 3 510 déjà dans le corpus
- Travaux cités téléchargés : **441 086** ; introuvables dans OpenAlex : 2 690 ; non résolus (lots abandonnés) : 0
- Dont masqués par défaut et récupérés à la seconde passe : 7 786 sur 10 476 demandés ; avec résumé : 5 336 ; types : article 3 051, book 1 153, conference-paper 628, dataset 566
- Travaux cités avec résumé : 321 605 (73%) ; rétractés : 495
- Types des travaux cités : article 267 196, conference-paper 112 139, preprint 14 808, book 12 729, book-chapter 12 372, review 11 849
- Langues des travaux cités : en 431 344, id 2 924, es 1 399, fr 1 194, de 944, zh 614

| Fichier | Taille |
|---|---|
| `checkpoint.json` | 0.0 Mo |
| `cited_hidden_by_default.jsonl` | 0.2 Mo |
| `cited_not_found.jsonl` | 0.1 Mo |
| `cited_works.jsonl` | 3 755.9 Mo |
| `extract.log` | 0.0 Mo |
| `requests_log.jsonl` | 0.4 Mo |
| `run_stats.json` | 0.0 Mo |
| `works.jsonl` | 185.4 Mo |

## Coût

| Clé | Crédits comptés par le script | Différence de `/rate-limit` |
|---|---|---|
| 1 | 4 646 | 4 646 |
| 2 | 0 | 0 |
| 3 | 0 | 0 |
| **Total** | **4 646** | **4 646** |

- Estimation affichée avant le téléchargement : attendu 4 153 à 5 953, maximum 9 103 crédits.
- Requêtes envoyées : 4 646, réussies : 4 646.
- La différence de `/rate-limit` inclut tout autre usage des mêmes clés pendant le run.

## Erreurs et reprises

- Runs : 3 (interrupted, completed, completed)
- HTTP 429 : 0 ; HTTP 5xx : 0 ; erreurs réseau : 0 ; relances : 0
- Bascules de clé : 0
- Lots abandonnés : 0
- Octets retirés à la reprise (ligne tronquée) : 0
- Requêtes par étape et statut : articles 200: 100, cited 200: 4 438, cited_hidden 200: 105, subfield 200: 2, year_counts 200: 1

## Recouvrement avec impactgnn (lecture seule)

- Travaux connus d'impactgnn : 426 236
- Articles du pilote déjà présents : 302 sur 20 000
- Travaux cités déjà présents : 31 451 sur 447 286 (7.0%)
