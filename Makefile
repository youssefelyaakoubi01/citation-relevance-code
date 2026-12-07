# citation-relevance: entry points. Targets are added phase by phase.
UV := uv

.PHONY: env check test lint extract-estimate extract extract-report extract-bg tables tables-bg stats labels-bg labels-report embeddings-env embeddings-bg features-bg features-report annotation-export annotation-notice annotation-sheets annotation-check graph-bg graph-trial-bg graph-report baselines-bg mlp-search-bg mlp-bg baselines-report gat-estimate-bg gat-search-bg gat-depths-bg gat-complete-bg gat-variant-bg gat-memory-bg gat-v2-bg gat-v2-deep-bg gat-report han-estimate-bg han-search-bg han-depths-bg han-complete-bg han-pp-bg han-report han-diag-bg han-diag-report han-loops-bg han-best-bg ga-estimate-bg ga-bg ga-after-loops-bg ga-report subgroups-report controls-estimate controls-trial-bg controls-bg controls-nociting-bg controls-architecture-bg controls-report test-bg paper-attention paper-counts paper-tables paper paper-references paper-references-audit paper-literature paper-literature-check paper-word release-bg release-export-bg release-zenodo-bg release-status release-github-bg

env:            ## create .venv (Python 3.11) and install the locked dependencies
	$(UV) sync

check:          ## hardware + package report -> reports/phase_00_setup.md
	$(UV) run python scripts/check_env.py

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check .

extract-estimate:   ## OpenAlex budget and cost estimate, no download (0 credit)
	$(UV) run python -m citation_relevance.data.extract --estimate-only

extract:            ## download the pilot corpus (resumes from the checkpoint)
	$(UV) run python -m citation_relevance.data.extract

extract-bg:         ## same, detached from the terminal (log: logs/extract.log, status: logs/extract.status)
	scripts/run_detached.sh extract $(UV) run python -m citation_relevance.data.extract

extract-report:     ## rebuild reports/01_extraction.md from data/raw/pilot
	$(UV) run python -m citation_relevance.data.extract --report-only

tables:             ## clean data/raw/pilot into Parquet tables under data/processed/pilot
	$(UV) run python -m citation_relevance.data.clean

tables-bg:          ## same, detached from the terminal (log: logs/tables.log, status: logs/tables.status)
	scripts/run_detached.sh tables $(UV) run python -m citation_relevance.data.clean

stats:              ## statistics, figures and reports/02_stats.md from the tables
	$(UV) run python -m citation_relevance.data.stats

labels-bg:          ## labeled edges with injected negatives, detached (log: logs/labels.log)
	scripts/run_detached.sh labels $(UV) run python -m citation_relevance.data.labels

labels-report:      ## shortcut diagnostics and reports/03_labels.md
	$(UV) run python -m citation_relevance.data.labels_report

SPECTER_PY := envs/specter2/.venv/bin/python

embeddings-env:     ## dedicated environment for SPECTER2 (adapters needs an older transformers)
	$(UV) venv envs/specter2/.venv --python 3.11
	$(UV) pip install --python $(SPECTER_PY) --index-strategy unsafe-best-match -r envs/specter2/requirements.txt
	$(UV) pip install --python $(SPECTER_PY) -e . --no-deps

embeddings-bg:      ## SPECTER2 embeddings of every paper, detached, resumable (log: logs/embeddings.log)
	scripts/run_detached.sh embeddings $(SPECTER_PY) -m citation_relevance.features.embeddings

features-bg:        ## edge features and train-fitted normalization, detached (log: logs/features.log)
	scripts/run_detached.sh features $(UV) run python -m citation_relevance.features.edge_features

features-report:    ## feature distributions, AUC and reports/04_features.md
	$(UV) run python -m citation_relevance.features.report

annotation-export:  ## 300 test pairs for the two annotators, with the notice and the private key
	$(UV) run python -m citation_relevance.eval.annotation

annotation-notice:  ## rewrite the notice alone (nothing is drawn again, pairs and key untouched); detached
	scripts/run_detached.sh annotation_notice $(UV) run python -m citation_relevance.eval.annotation --notice-only

annotation-sheets:  ## one .xlsx per annotator: same pairs, own random order, drop-down judgment; detached (FORCE=1 to replace existing files)
	scripts/run_detached.sh annotation_sheets $(UV) run python -m citation_relevance.eval.annotation_sheets $(if $(FORCE),--force)

annotation-check:   ## check a returned file: make annotation-check FILE=data/annotation/returned/annotateur_A.xlsx
	$(UV) run python scripts/check_annotation.py $(FILE)

graph-bg:           ## PyG graphs: views, capped metapaths, supervised edges; detached (log: logs/graph.log)
	scripts/run_detached.sh graph $(UV) run python -m citation_relevance.graph.build

graph-trial-bg:     ## one trial mini-batch of a small GAT and a small HAN on the GPU; detached
	scripts/run_detached.sh graph_trial $(UV) run python -m citation_relevance.graph.loaders

graph-report:       ## reports/05_graph.md
	$(UV) run python -m citation_relevance.graph.report

baselines-bg:       ## cosine threshold, logistic regression, gradient boosting; detached (log: logs/baselines.log)
	scripts/run_detached.sh baselines $(UV) run python -m citation_relevance.models.baselines

mlp-search-bg:      ## MLP hyper-parameter search within the announced budget, validation only; detached
	scripts/run_detached.sh mlp_search $(UV) run python -m citation_relevance.models.mlp search

mlp-bg:             ## final MLP models on the five seeds; detached
	scripts/run_detached.sh mlp $(UV) run python -m citation_relevance.models.mlp train

baselines-report:   ## reports/06_baselines.md (bootstrap on the saved scores, nothing is retrained)
	scripts/run_detached.sh baselines_report $(UV) run python -m citation_relevance.eval.report_baselines

EXTRA ?= references

gat-estimate-bg:    ## time of one search epoch of the GAT, before launching the search; detached
	scripts/run_detached.sh gat_estimate $(UV) run python -m citation_relevance.models.gat estimate

gat-search-bg:      ## GAT hyper-parameter search at two hops, validation only; detached
	scripts/run_detached.sh gat_search $(UV) run python -m citation_relevance.models.gat search

gat-depths-bg:      ## GAT at 0, 1, 2 and 3 hops on three seeds, depth chosen on validation; detached
	scripts/run_detached.sh gat_depths $(UV) run python -m citation_relevance.models.gat depths

gat-variant-bg:     ## GAT variant with extra edges in the mini-batches (EXTRA=references|induced); detached
	scripts/run_detached.sh gat_variant_$(EXTRA) $(UV) run python -m citation_relevance.models.gat variant --extra $(EXTRA)

gat-memory-bg:      ## peak memory of a variant at the base batch size (EXTRA=references|induced); detached
	scripts/run_detached.sh gat_memory_$(EXTRA) $(UV) run python -m citation_relevance.models.gat memory --extra $(EXTRA)

gat-complete-bg:    ## complete the retained GAT to the five seeds; detached
	scripts/run_detached.sh gat_complete $(UV) run python -m citation_relevance.models.gat complete

gat-v2-bg:          ## GATv2 at one hop next to the GAT, and the decision to go deeper (validation only); detached
	scripts/run_detached.sh gat_v2 $(UV) run python -m citation_relevance.models.gat gatv2

gat-v2-deep-bg:     ## GATv2 at the retained depth, only when the decision says so; detached
	scripts/run_detached.sh gat_v2_deep $(UV) run python -m citation_relevance.models.gat gatv2-deep

gat-report:         ## reports/07_gat.md; detached
	scripts/run_detached.sh gat_report $(UV) run python -m citation_relevance.eval.report_gat

han-estimate-bg:    ## duration of the whole HAN phase, measured before launching anything; detached
	scripts/run_detached.sh han_estimate $(UV) run python -m citation_relevance.models.han estimate

han-search-bg:      ## HAN hyper-parameter search at one hop, validation only; detached
	scripts/run_detached.sh han_search $(UV) run python -m citation_relevance.models.han search

han-depths-bg:      ## HAN at 1, 2 and 3 hops on three seeds, depth chosen on validation; detached
	scripts/run_detached.sh han_depths $(UV) run python -m citation_relevance.models.han depths

han-complete-bg:    ## complete the retained HAN to the five seeds; detached
	scripts/run_detached.sh han_complete $(UV) run python -m citation_relevance.models.han complete

han-pp-bg:          ## the same HAN on the citation relations only, at the retained depth; detached
	scripts/run_detached.sh han_pp $(UV) run python -m citation_relevance.models.han pp

han-report:         ## reports/08_han.md; detached
	scripts/run_detached.sh han_report $(UV) run python -m citation_relevance.eval.report_han

han-diag-bg:        ## phase 8b: depth 0, self-loops, GAT hyper-parameters, joint softmax if needed, nearest neighbours; detached
	scripts/run_detached.sh han_diagnostics scripts/han_diagnostics.sh

han-diag-report:    ## reports/08b_han_diagnostics.md; detached
	scripts/run_detached.sh han_diag_report $(UV) run python -m citation_relevance.eval.report_han_diagnostics

han-loops-bg:       ## phase 9: full HAN with self-loops; becomes the reference HAN if it beats han_2 on validation; detached
	scripts/run_detached.sh han_loops $(UV) run python -m citation_relevance.models.han loops

han-best-bg:        ## closure of phase 9: best HAN (han.best) completed to every seed, then the report; detached
	scripts/run_detached.sh han_best scripts/han_best.sh

ga-estimate-bg:     ## phase 9: duration of the genetic algorithm and its comparisons, measured before launching; detached
	scripts/run_detached.sh ga_estimate $(UV) run python -m citation_relevance.ga.search estimate

ga-bg:              ## phase 9: estimate, 62 combinations (31 without and with self-loops), genetic algorithm, random search, finalists, retraining; detached
	scripts/run_detached.sh ga_all scripts/ga_all.sh

ga-after-loops-bg:  ## phase 9 unattended: waits for han-loops-bg to end, then the ga-bg chain and the report; detached
	scripts/run_detached.sh ga_chain scripts/ga_after_loops.sh

ga-report:          ## reports/09_genetic.md; detached
	scripts/run_detached.sh ga_report $(UV) run python -m citation_relevance.eval.report_genetic

subgroups-report:   ## phase 10: reports/10_subgroups.md, exploratory subgroup analyses on the saved scores; detached
	scripts/run_detached.sh subgroups_report $(UV) run python -m citation_relevance.eval.report_subgroups

controls-estimate:  ## phase 11: duration of the control experiments, from the saved runs of the retained models, before launching them
	$(UV) run python -m citation_relevance.eval.report_controls --estimate

controls-trial-bg:  ## phase 11: a short run of every GAT control (one epoch on 5 % of the train edges, nothing saved); detached
	scripts/run_detached.sh controls_trial $(UV) run python -m citation_relevance.models.gat control-trial

controls-bg:        ## phase 11: controls after the cold review (MLP and GAT without the structure counts, one end of the edge alone), then the report; detached
	scripts/run_detached.sh controls scripts/controls_all.sh

controls-nociting-bg:  ## phase 11, control 5: the cited work alone, its citing article removed from its sampled subgraph at every hop; then the report; detached
	scripts/run_detached.sh controls scripts/controls_nociting.sh

controls-architecture-bg:  ## phase 11, control 6: the network with zero hops without the structure counts, and the one with zero hops completed to five seeds (decomposition at equal architecture); then the report; detached
	scripts/run_detached.sh controls_architecture scripts/controls_architecture.sh

controls-report:    ## phase 11: reports/11_controls.md, without retraining; detached
	scripts/run_detached.sh controls_report $(UV) run python -m citation_relevance.eval.report_controls

test-bg:            ## pytest, detached from the terminal (log in logs/test.log)
	scripts/run_detached.sh test $(UV) run pytest

paper-attention:    ## article: attention weight as a detector, seed by seed -> pilot_scores/paper/attention_detectors.json; detached
	scripts/run_detached.sh paper_attention $(UV) run python -m citation_relevance.paper.attention

paper-counts:       ## article: citing papers of each split, labelled and in the main set -> pilot_scores/paper/data_counts.json; detached
	scripts/run_detached.sh paper_counts $(UV) run python -m citation_relevance.paper.counts

paper-tables:       ## article: tables, numbers and reference lists generated from the result files, checks of the sources; detached
	scripts/run_detached.sh paper_tables $(UV) run python -m citation_relevance.paper.build --no-compile

paper:              ## article: generated files, then paper/main.pdf and paper/supplement.pdf; fails beyond a limit (pages of the article and of its five blocks, abstract of 200 words, American spelling); detached
	scripts/run_detached.sh paper $(UV) run python -m citation_relevance.paper.build

paper-word:         ## article (phase R10): Word version in the template of the journal (paper/template_ije/), LibreOffice rendering, page count, checks -> paper/word/; after make paper; detached
	scripts/run_detached.sh paper_word $(UV) run python -m citation_relevance.paper.word

paper-literature:   ## article (phase R4): records of the given candidates (Crossref, arXiv), inventory of the Scopus exports, reading files; detached
	scripts/run_detached.sh paper_literature $(UV) run python -I -m citation_relevance.paper.literature all

paper-literature-check:   ## article (phase R4): paper/literature/screening.csv against the exports (one decision and one reason per record); detached
	scripts/run_detached.sh paper_literature_check $(UV) run python -I -m citation_relevance.paper.literature check

paper-references-audit:   ## article (phase R13): audit of the references; STEP=inventory (call sites), refetch (records asked again, nothing rewritten) or report (reports/13_references_audit.md, default); detached
	scripts/run_detached.sh paper_references_audit $(UV) run python -m citation_relevance.paper.reference_audit $(or $(STEP),report)

paper-references:   ## article (phase R4): verify paper/references.yaml against Crossref and arXiv -> paper/references.json; detached
	scripts/run_detached.sh paper_references $(UV) run python -m citation_relevance.paper.references

release-bg:         ## phase R14: clean export of the code and of the data, its checks, the archives, then the Zenodo draft (reserved DOI, upload); nothing is published; detached
	scripts/run_detached.sh release scripts/release_all.sh

release-export-bg:  ## phase R14: the export alone (copy, forbidden paths, secrets, tests and linter inside it, archives); nothing is sent; detached
	scripts/run_detached.sh release_export $(UV) run python -m citation_relevance.release.export all

release-zenodo-bg:  ## phase R14: the Zenodo draft alone; STEP=token, draft, upload, status (default) or delete; never publishes; detached
	scripts/run_detached.sh release_zenodo $(UV) run python -m citation_relevance.release.zenodo $(or $(STEP),status)

release-github-bg:  ## phase R15: public GitHub repository of the code alone, from the checked export; STEP=push or status (default); the private repository is never pushed; detached
	scripts/run_detached.sh release_github $(UV) run python -m citation_relevance.release.github $(or $(STEP),status)

release-status:     ## phase R14: state of the Zenodo draft (direct, one request)
	$(UV) run python -m citation_relevance.release.zenodo status
