import pytest

import serve.model
from serve.model import Classifier, decide


def posting(url, lane, description):
    return {"job_url": url, "title": "Data Engineer", "description": description, "lane": lane}


def test_an_internship_is_deferred_without_running_the_model(bundle):
    decisions = Classifier(bundle, threads=1).classify([posting("a", "internship", "python")])
    assert decisions[0].decision == "defer"
    assert decisions[0].probability is None


def test_a_full_time_posting_is_decided_from_its_probability(bundle):
    decision = Classifier(bundle, threads=1).classify([posting("a", "full_time", "python and sql")])[0]
    assert 0 < decision.probability < 1
    assert decision.decision == decide(decision.probability, 0.2, 0.8)


def test_padding_inside_a_batch_does_not_change_a_score(bundle, monkeypatch):
    monkeypatch.setattr(serve.model, "BATCH", 2)
    classifier = Classifier(bundle, threads=1)
    short = "python"
    long = "senior data engineer 5+ years python and sql and python and sql and python and sql"
    alone = classifier.margins([short])[0]
    batched = classifier.margins([long, short])[1]
    assert batched == pytest.approx(alone, abs=1e-4)


def test_the_decisions_keep_the_request_order(bundle):
    postings = [posting("a", "full_time", "python"), posting("b", "internship", "sql"),
                posting("c", "full_time", "senior")]
    assert [d.job_url for d in Classifier(bundle, threads=1).classify(postings)] == ["a", "b", "c"]


def test_the_cascade_decides_from_the_two_thresholds():
    assert decide(0.96, 0.03, 0.95) == "in_reach"
    assert decide(0.02, 0.03, 0.95) == "out_of_reach"
    assert decide(0.5, 0.03, 0.95) == "defer"


def test_the_version_names_the_model_and_its_labels(bundle):
    assert Classifier(bundle, threads=1).version == {
        "model": "m1", "fingerprints": {"full_time": "f", "internship": "i"}, "cutoff": "2026-11-03",
        "target_error": 0.01,
    }
