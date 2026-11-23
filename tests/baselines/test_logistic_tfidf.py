import json

import numpy as np

from baselines.logistic_tfidf import GRID, calibrated, fit, model_columns, probabilities, select

ROWS = [
    {"lane": "full_time", "title": "Junior Data Engineer", "description": "entry level, 0 to 2 years of Python", "label": True},
    {"lane": "full_time", "title": "Data Engineer", "description": "new grads welcome, Python and SQL", "label": True},
    {"lane": "full_time", "title": "Staff Data Engineer", "description": "10 or more years leading teams", "label": False},
    {"lane": "full_time", "title": "Principal Engineer", "description": "12 years of distributed systems", "label": False},
] * 5


def test_the_title_and_the_description_are_separate_columns_of_the_text_haiku_read():
    """The level words sit in the title, so a title column keeps them from being lost in a long description."""
    row = {"lane": "internship", "title": "Data Intern", "description": "x" * 7000}
    assert model_columns(row) == ("laneinternship Data Intern", "x" * 6000)


def test_a_fit_model_scores_raw_rows_as_probabilities():
    model = fit(ROWS, c=10.0, ngrams=(1, 2))
    scores = probabilities(model, ROWS)
    assert scores.shape == (len(ROWS),)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert scores[0] > scores[2]


def test_the_grid_is_fixed_and_the_pick_is_the_best_dev_pr_auc():
    """The grid is the tuning budget, so the search cannot run on."""
    assert len(GRID) == 12
    picked, table = select(ROWS, ROWS)
    assert picked in GRID
    assert max(table, key=lambda entry: entry["dev_pr_auc"])["params"] == picked
    json.dumps(table)
    assert np.isfinite([entry["dev_pr_auc"] for entry in table]).all()


def test_the_calibrated_model_keeps_the_ranking_and_saves(tmp_path):
    import joblib
    model = calibrated(ROWS, c=10.0, ngrams=(1, 2))
    scores = probabilities(model, ROWS)
    assert scores[0] > scores[2]
    joblib.dump(model, tmp_path / "model.joblib")
    assert (probabilities(joblib.load(tmp_path / "model.joblib"), ROWS) == scores).all()
