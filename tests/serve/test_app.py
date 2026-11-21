import json
import logging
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


class FakeEmbedder:
    model = "e1"

    def embed(self, postings):
        return [[float(len(posting["title"])), 0.0] for posting in postings]

    def embed_queries(self, queries):
        return [[0.0, float(len(query))] for query in queries]


def app(classifier=None, embedder=None):
    return create_app(classifier or FakeClassifier(), embedder or FakeEmbedder())


def request(*lanes):
    return {"postings": [{"job_url": f"u{i}", "title": "Data Engineer", "description": "Python", "lane": lane}
                         for i, lane in enumerate(lanes)]}


def test_classify_returns_a_decision_per_posting():
    client = TestClient(app())
    response = client.post("/classify", json=request("full_time", "internship"))
    assert response.status_code == 200
    assert response.json()["model"] == "m1"
    assert response.json()["results"] == [
        {"job_url": "u0", "decision": "in_reach", "probability": 0.97},
        {"job_url": "u1", "decision": "defer", "probability": None},
    ]


def test_version_names_the_model_and_its_labels():
    response = TestClient(app()).get("/version")
    assert response.json() == VERSION


def test_an_unknown_lane_is_refused():
    client = TestClient(app())
    assert client.post("/classify", json=request("contract")).status_code == 422


def test_the_probes_answer():
    client = TestClient(app())
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_the_metrics_count_postings_by_lane_and_decision():
    client = TestClient(app())
    client.post("/classify", json=request("full_time", "full_time", "internship"))
    text = client.get("/metrics").text
    assert 'classify_decisions_total{decision="in_reach",lane="full_time"} 2.0' in text
    assert 'classify_decisions_total{decision="defer",lane="internship"} 1.0' in text
    assert "classify_request_seconds_count 1.0" in text


def test_embed_returns_a_vector_per_posting_under_the_bundle_id():
    response = TestClient(app()).post("/embed", json={"postings": [{"title": "SRE", "description": "Go"},
                                                                   {"title": "Data Engineer", "description": "SQL"}]})
    assert response.status_code == 200
    assert response.json() == {"model": "e1", "embeddings": [[3.0, 0.0], [13.0, 0.0]]}


def test_embed_query_returns_a_vector_per_query_under_the_bundle_id():
    response = TestClient(app()).post("/embed/query", json={"queries": ["python roles", "sre"]})
    assert response.status_code == 200
    assert response.json() == {"model": "e1", "embeddings": [[0.0, 12.0], [0.0, 3.0]]}


def test_a_posting_without_a_description_or_a_query_that_is_not_text_is_refused():
    client = TestClient(app())
    posting = {"title": "SRE"}
    assert client.post("/embed", json={"postings": [posting]}).status_code == 422
    assert client.post("/embed/query", json={"queries": [{"title": "SRE"}]}).status_code == 422


def test_each_request_is_counted_by_route_and_status():
    """Availability is answered requests by status, so a refused request and an unknown path each count."""
    client = TestClient(app())
    client.post("/classify", json=request("full_time"))
    client.post("/classify", json=request("contract"))
    client.get("/no-such-route")
    text = client.get("/metrics").text
    assert 'http_requests_total{route="/classify",status="200"} 1.0' in text
    assert 'http_requests_total{route="/classify",status="422"} 1.0' in text
    assert 'http_requests_total{route="unmatched",status="404"} 1.0' in text


def test_each_request_is_logged_as_one_json_line(caplog):
    client = TestClient(app())
    with caplog.at_level(logging.INFO, logger="serve.requests"):
        client.post("/classify", json=request("full_time"))
    (line,) = [json.loads(record.getMessage()) for record in caplog.records if record.name == "serve.requests"]
    assert (line["method"], line["route"], line["status"]) == ("POST", "/classify", 200)
    assert line["latency_ms"] >= 0


def test_the_metrics_time_each_route():
    client = TestClient(app())
    client.post("/embed", json={"postings": [{"title": "SRE", "description": "Go"}]})
    client.post("/embed/query", json={"queries": ["sre"]})
    text = client.get("/metrics").text
    assert "embed_request_seconds_count 1.0" in text
    assert "embed_query_request_seconds_count 1.0" in text


class Running:
    def __init__(self):
        self.running = 0
        self.most_running = 0
        self.guard = threading.Lock()

    def run(self):
        with self.guard:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        time.sleep(0.05)
        with self.guard:
            self.running -= 1


def test_classify_and_both_embed_routes_share_one_model_lock():
    running = Running()

    class Classifier(FakeClassifier):
        def classify(self, postings):
            running.run()
            return super().classify(postings)

    class Embedder(FakeEmbedder):
        def embed(self, postings):
            running.run()
            return super().embed(postings)

        def embed_queries(self, queries):
            running.run()
            return super().embed_queries(queries)

    client = TestClient(app(Classifier(), Embedder()))
    posting = {"title": "SRE", "description": "Go"}
    calls = [
        lambda: client.post("/classify", json=request("full_time")),
        lambda: client.post("/embed", json={"postings": [posting]}),
        lambda: client.post("/embed/query", json={"queries": ["sre"]}),
    ] * 4
    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(lambda call: call().status_code, calls))
    assert statuses == [200] * 12
    assert running.most_running == 1
