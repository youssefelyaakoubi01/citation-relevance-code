"""Tests of the report helpers: judgeable pairs, per-category AUC, train-on-train boosting."""

import numpy as np
import pandas as pd

from citation_relevance.data.labels import CATEGORIES, NEG_TYPES
from citation_relevance.features.edge_features import FEATURES
from citation_relevance.features.report import SETS, auc_by_type, boosting_auc, distribution_rows, judgeable


def frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    category = rng.integers(3, size=n)
    label = (rng.random(n) > 0.3).astype(int)
    out = pd.DataFrame({
        "label": label, "thematic_category": np.array(CATEGORIES, dtype=object)[category],
        "neg_type": [None if y else NEG_TYPES[c] for y, c in zip(label, category, strict=True)],
        "split": rng.choice(["train", "val", "test"], size=n, p=[0.6, 0.1, 0.3]),
    })
    for name in FEATURES:
        out[name] = rng.random(n)
    # this feature separates the labels in the first category only, and is inverted in the second one
    out["cosine_similarity"] = np.where(category == 0, label + rng.random(n) * 0.1,
                                        np.where(category == 1, -label + rng.random(n) * 0.1, rng.random(n)))
    return out


def test_judgeable_needs_two_english_papers_and_a_long_enough_cited_abstract():
    papers = pd.DataFrame({"paper_id": ["A", "B", "C", "D", "E"], "language": ["en", "en", "fr", "en", None],
                           "abstract_n_words": [200, 80, 300, 49, 300]})
    pairs = pd.DataFrame({"citing_id": ["A", "A", "A", "C", "B", "A"], "cited_id": ["B", "C", "D", "B", "A", "E"]})
    # A-B ok | cited C is French | cited D has 49 words | citing C is French | B-A ok | cited E has no language
    assert judgeable(pairs, papers, 50).tolist() == [True, False, False, False, True, False]


def test_auc_of_a_type_only_uses_the_positives_of_its_category():
    data = frame()
    test = data[data.split == "test"]
    auc = auc_by_type(test.cosine_similarity, test)
    assert auc["facile"] == 1.0          # perfect inside the first category
    assert auc["dur"] == 0.0             # inverted inside the second one
    assert 0.4 < auc["tres_dur"] < 0.6   # noise inside the third one
    assert 0.3 < auc["global"] < 0.7     # the global figure hides all of it


def test_boosting_is_trained_on_train_and_scored_on_test():
    data = frame()
    learned = boosting_auc(data, ["cosine_similarity"])
    # a boosting is not monotone: it also learns the inverted pattern of the second category from the train rows
    assert learned["facile"] > 0.99 and learned["dur"] > 0.99 and 0.4 < learned["tres_dur"] < 0.6
    shuffled = data.copy()
    train = (shuffled.split == "train").to_numpy()
    shuffled.loc[train, "label"] = np.random.default_rng(1).permutation(shuffled.loc[train, "label"].to_numpy())
    assert abs(boosting_auc(shuffled, ["cosine_similarity"])["global"] - 0.5) < 0.1   # nothing learned from test
    assert set(SETS) == {"Texte seul", "Structure seule", "Ensemble"} and SETS["Ensemble"] == FEATURES
    assert "cocitation_with_references" in SETS["Structure seule"] and len(SETS["Structure seule"]) == 4


def test_distribution_table_has_one_column_per_group():
    rows = distribution_rows(frame())
    assert all(len(values) == 6 for _, values in rows)      # positives and negatives of the three categories
    assert len({label for label, _ in rows}) == len(rows)
