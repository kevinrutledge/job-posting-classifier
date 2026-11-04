"""The classify service, a FastAPI app over the ONNX classifier.

POST /classify takes a batch of postings and returns each one's decision, in_reach, out_of_reach, or defer, with the
calibrated probability where the model ran, under the id of the model that answered. /version returns that id with
the label fingerprints and the split cutoff the model was trained on. /healthz answers while the process is up,
/readyz once the model has loaded, and /metrics exposes request latency, postings by lane and decision, and the batch
size for Prometheus.
build() reads the bundle from BUNDLE and the ONNX Runtime thread count from THREADS, for uvicorn's --factory.

A lock runs one classify call at a time per process. FastAPI runs the sync handler in a threadpool, and concurrent
ONNX Runtime runs each held their own attention buffers, which took a pod past its 1.5 GiB limit under 6 concurrent
requests, while one run on two threads already uses the CPU the pod requests. Requests queue instead, and the HPA
adds pods for the queue.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Protocol

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel

from serve.model import Classifier, Decision

__all__ = ["create_app", "build", "Posting", "ClassifyRequest"]


class Answers(Protocol):
    @property
    def version(self) -> dict: ...

    def classify(self, postings: Sequence[dict]) -> list[Decision]: ...


class Posting(BaseModel):
    job_url: str
    title: str
    description: str
    lane: Literal["full_time", "internship"]


class ClassifyRequest(BaseModel):
    postings: list[Posting]


def create_app(classifier: Answers) -> FastAPI:
    app = FastAPI(title="job-posting-classifier")
    registry = CollectorRegistry()
    latency = Histogram("classify_request_seconds", "Time to answer one classify request", registry=registry,
                        buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))
    batch_size = Histogram("classify_batch_postings", "Postings in one classify request", registry=registry,
                           buckets=(1, 2, 4, 8, 16, 32, 64, 128))
    decisions = Counter("classify_decisions", "Postings answered, by lane and decision", ["lane", "decision"],
                        registry=registry)
    model_lock = threading.Lock()

    @app.post("/classify")
    def classify(request: ClassifyRequest) -> dict:
        started = time.perf_counter()
        postings = [posting.model_dump() for posting in request.postings]
        with model_lock:
            results = classifier.classify(postings)
        for posting, result in zip(postings, results, strict=True):
            decisions.labels(posting["lane"], result.decision).inc()
        batch_size.observe(len(postings))
        latency.observe(time.perf_counter() - started)
        return {"model": classifier.version["model"], "results": [asdict(result) for result in results]}

    @app.get("/version")
    def version() -> dict:
        return classifier.version

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict:
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


def build() -> FastAPI:
    return create_app(Classifier(Path(os.environ["BUNDLE"]), int(os.environ["THREADS"])))
