import random

import torch

from encoder.text import MAX_DESCRIPTION, model_text
from encoder.train import batches, class_weights


def test_the_model_reads_the_lane_the_title_and_the_description_haiku_read():
    text = model_text({"lane": "full_time", "title": "Data Engineer", "description": "x" * (MAX_DESCRIPTION + 10)})
    assert text.startswith("Full-time posting. Data Engineer\n")
    assert text.count("x") == MAX_DESCRIPTION


def test_the_class_weights_balance_the_classes():
    rows = [{"label": True}] + [{"label": False}] * 3
    assert torch.allclose(class_weights(rows), torch.tensor([4 / 6, 2.0]))


def test_batches_cover_every_row_once():
    rows = [{"id": i} for i in range(5)]
    chunks = batches(rows, 2, shuffle=True, rng=random.Random(0))
    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert sorted(row["id"] for chunk in chunks for row in chunk) == list(range(5))
