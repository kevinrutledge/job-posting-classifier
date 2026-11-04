import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from serve.app import create_app
from serve.model import Decision

VERSION = {"model": "m1", "fingerprints": {"full_time": "f"}, "cutoff": "2026-11-03", "target_error": 0.01}


class FakeClassifier:
    @property
    def version(self):
        return VERSION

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
    assert response.json()["model"] == "m1"
    assert response.json()["results"] == [
        {"job_url": "u0", "decision": "in_reach", "probability": 0.97},
        {"job_url": "u1", "decision": "defer", "probability": None},
    ]


def test_version_names_the_model_and_its_labels():
    response = TestClient(create_app(FakeClassifier())).get("/version")
    assert response.json() == VERSION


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


class SlowClassifier(FakeClassifier):
    def __init__(self):
        self.running = 0
        self.most_running = 0
        self.guard = threading.Lock()

    def classify(self, postings):
        with self.guard:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        time.sleep(0.05)
        with self.guard:
            self.running -= 1
        return super().classify(postings)


def test_concurrent_requests_run_the_model_one_at_a_time():
    classifier = SlowClassifier()
    client = TestClient(create_app(classifier))
    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(lambda _: client.post("/classify", json=request("full_time")).status_code, range(12)))
    assert statuses == [200] * 12
    assert classifier.most_running == 1
