from fastapi.testclient import TestClient

from serve.app import create_app
from serve.model import Decision


class FakeClassifier:
    def classify(self, postings):
        decisions = []
        for posting in postings:
            if posting["lane"] == "internship":
                decisions.append(Decision(posting["job_url"], "defer", None))
            else:
                decisions.append(Decision(posting["job_url"], "in_reach", 0.97))
        return decisions


def request(*lanes):
    return {"postings": [{"job_url": f"u{i}", "title": "Data Engineer", "description": "Python", "lane": lane}
                         for i, lane in enumerate(lanes)]}


def test_classify_returns_a_decision_per_posting():
    client = TestClient(create_app(FakeClassifier()))
    response = client.post("/classify", json=request("full_time", "internship"))
    assert response.status_code == 200
    assert response.json()["results"] == [
        {"job_url": "u0", "decision": "in_reach", "probability": 0.97},
        {"job_url": "u1", "decision": "defer", "probability": None},
    ]


def test_an_unknown_lane_is_refused():
    client = TestClient(create_app(FakeClassifier()))
    assert client.post("/classify", json=request("contract")).status_code == 422


def test_the_probes_answer():
    client = TestClient(create_app(FakeClassifier()))
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_the_metrics_count_postings_by_lane_and_decision():
    client = TestClient(create_app(FakeClassifier()))
    client.post("/classify", json=request("full_time", "full_time", "internship"))
    text = client.get("/metrics").text
    assert 'classify_decisions_total{decision="in_reach",lane="full_time"} 2.0' in text
    assert 'classify_decisions_total{decision="defer",lane="internship"} 1.0' in text
    assert "classify_request_seconds_count 1.0" in text
