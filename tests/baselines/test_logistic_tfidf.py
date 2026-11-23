import json

import numpy as np

from baselines.logistic_tfidf import GRID, fit, model_text, select

ROWS = [
    {"lane": "full_time", "title": "Junior Data Engineer", "description": "entry level, 0 to 2 years of Python", "label": True},
    {"lane": "full_time", "title": "Data Engineer", "description": "new grads welcome, Python and SQL", "label": True},
    {"lane": "full_time", "title": "Staff Data Engineer", "description": "10 or more years leading teams", "label": False},
    {"lane": "full_time", "title": "Principal Engineer", "description": "12 years of distributed systems", "label": False},
] * 5


def test_the_model_reads_what_the_tensorflow_baseline_reads():
    """Both baselines take the same text, so a difference between them is the model, not the input."""
    from baselines.keras_tfidf import model_text as keras_text
    row = {"lane": "internship", "title": "Data Intern", "description": "x" * 7000}
    assert model_text(row) == keras_text(row)


def test_a_fit_model_scores_raw_rows_as_probabilities():
    model = fit(ROWS, c=10.0, ngrams=(1, 2))
    scores = model.predict_proba([model_text(row) for row in ROWS])[:, 1]
    assert scores.shape == (len(ROWS),)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert scores[0] > scores[2]


def test_the_grid_is_fixed_and_the_pick_is_the_best_dev_pr_auc():
    """The grid is the tuning budget, so the search cannot run on."""
    assert len(GRID) == 8
    picked, table = select(ROWS, ROWS)
    assert picked in GRID
    assert max(table, key=lambda entry: entry["dev_pr_auc"])["params"] == picked
    json.dumps(table)
    assert np.isfinite([entry["dev_pr_auc"] for entry in table]).all()
