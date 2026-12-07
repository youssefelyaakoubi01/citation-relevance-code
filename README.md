# citation-relevance

Code and data of a study on the detection of substituted references in scientific articles. The task is the
classification of citing-to-cited edges of a citation graph: a model receives a reference of an article and
returns the probability that this reference was substituted. The corpus is a pilot drawn from
[OpenAlex](https://openalex.org) (subfield *Artificial Intelligence*, publication years 2017 to 2026).

**All negatives are constructed.** In each article, a share of the references is replaced by works matched to
them (thematic category, citation rank, publication year). No person judged any pair: the results say how well
a model finds substituted references, not how many references of real articles are irrelevant.

## Where to find it

- Code and data, archived on Zenodo: https://doi.org/10.5281/zenodo.24953562
- Code, on GitHub: https://github.com/youssefelyaakoubi01/citation-relevance-code

## What this deposit holds

| Archive | Content |
|---|---|
| `citation-relevance-code.zip` | the pipeline, its tests, its configuration, and the reports of each phase |
| `citation-relevance-data.zip` | identifiers of the works, labeled edges, edge features, scores of every model |

The data archive unpacks at the root of the code: its paths start with `data/processed/`.

| Folder of the data archive | Content |
|---|---|
| `data/processed/pilot_works/` | OpenAlex identifier, publication year, and corpus flag of every work |
| `data/processed/pilot_labels/` | labeled edges, held-out references, edges of the observed graph, citation ranks |
| `data/processed/pilot_features/` | the eleven edge features, raw and standardized, and the main-set flag |
| `data/processed/pilot_scores/` | scores on the validation and test splits, seed by seed, attention weights, summaries |

Not included, because the code rebuilds them from OpenAlex: the raw records, the cleaned tables with titles and
abstracts, the SPECTER2 embeddings, and the graph files.

## Setup

```bash
make env               # Python 3.11 virtual environment from uv.lock (uv is required)
cp .env.example .env   # then fill in the OpenAlex API keys, needed only to collect the corpus again
make test
```

The parameters are in `configs/config.yaml` (subfield, years, seeds, paths, hyperparameters). The entry points
are the targets of the `Makefile`, in the order of the phases: extraction, tables, labels, embeddings, features,
graph, baselines, GAT, HAN, genetic algorithm, subgroups, controls. Each phase leaves a short report in
`reports/` (in French). Long runs are started detached from the terminal by `scripts/run_detached.sh`.

With the data archive unpacked, the reports that read the score files can be rebuilt without training
(`make baselines-report`, `make gat-report`, `make han-report`, `make ga-report`, `make subgroups-report`,
`make controls-report`).

## What is left out of the code

- The targets `annotation-*` of the `Makefile` call modules that are not part of this deposit: a human
  annotation was prepared and has not been run.
- The targets `paper*` build the article from its LaTeX sources, which are not part of this deposit. The modules
  under `src/citation_relevance/paper/` are the programs that write its tables, figures, and numbers.
- The targets `release-*` built this deposit itself; their module is not part of it.

## Licenses

The code is under the MIT license (`LICENSE`). The data are under the Creative Commons Attribution 4.0
International license (`LICENSE-DATA`); they derive from OpenAlex, which is released under CC0.
