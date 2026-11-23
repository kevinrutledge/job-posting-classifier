import json

import numpy as np
import pytest

from evaluate.serving_bundle import probabilities, score_bundle


class FakeClassifier:
    """Stands in for the ONNX bundle: a margin that rises with the word junior, and the bundle's temperature."""

    def __init__(self):
        self.config = {"temperature": 2.0, "model": "fake-bundle"}

    def margins(self, texts):
        return [4.0 if "junior" in text.lower() else -4.0 for text in texts]


ROWS = [
    {"job_url": "a", "lane": "full_time", "title": "Junior Engineer", "description": "Python", "label": True},
    {"job_url": "b", "lane": "full_time", "title": "Engineer", "description": "10 years", "label": False},
]


def test_probabilities_are_the_bundles_margins_at_its_temperature():
    """The served decision reads the margin through the bundle's temperature, so the scores here must too."""
    scores = probabilities(FakeClassifier(), ROWS)
    assert np.allclose(scores, [1 / (1 + np.exp(-2.0)), 1 / (1 + np.exp(2.0))])


def test_the_bundle_is_scored_on_the_named_splits_with_a_dev_threshold(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for split in ("dev", "test"):
        (dataset / f"{split}.jsonl").write_text("".join(
            json.dumps({"job_url": r["job_url"], "title": r["title"], "description": r["description"],
                        "lane": r["lane"], "is_entry_level": r["label"]}) + "\n" for r in ROWS))
    (dataset / "manifest.json").write_text(json.dumps({"database_sha256": "abc"}))
    run = score_bundle(FakeClassifier(), dataset, tmp_path, splits=("dev", "test"), hand_sets=())
    assert run["model"] == "fake-bundle"
    assert run["dataset"]["database_sha256"] == "abc"
    assert run["results"]["test/full_time"]["f1"] == 1.0
    assert 0 < run["threshold"] < 1
    assert run["scores"] == pytest.approx({"a": 1 / (1 + np.exp(-2.0)), "b": 1 / (1 + np.exp(2.0))})
