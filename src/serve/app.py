"""The classify service, a FastAPI app over the ONNX classifier and embedder.

POST /classify takes a batch of postings and returns each one's decision, in_reach, out_of_reach, or defer, with the
calibrated probability where the model ran, under the id of the model that answered. POST /embed returns each
posting's embedding, and POST /embed/query each search query's, the bundle's query prefix before it, both under the id
of the bundle that answered, so a stored vector names the model that made it and a search can refuse vectors from
another. /version returns the classifier's id with the label fingerprints and the split cutoff it was trained on.
/healthz answers while the process is up, /readyz once the models have loaded, and /metrics exposes request latency
per route, postings by lane and decision, the batch size, and requests by route and status for Prometheus. Each
request is also logged as one JSON line with its method, route, status, and latency, so the server's side of an
outage or a slow request shows in the pod's log, where the pipeline sees only its own calls. A path no route matches
is counted under unmatched, so a scan of unknown paths cannot grow the metric's labels.
build() reads the bundles from BUNDLE and EMBEDDER_BUNDLE and the ONNX Runtime thread count from THREADS, for
uvicorn's --factory.

A lock runs one model call at a time per process, across both models. FastAPI runs the sync handler in a
threadpool, and concurrent ONNX Runtime runs each allocated their own attention buffers, which took a pod past a
1.5 GiB limit under 6 concurrent requests, while one run on two threads already uses the CPU the pod requests.
Requests queue instead, and the HPA adds pods for the queue.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Protocol

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel

from serve.model import Classifier, Decision
from serve.retrieval import Embedder

__all__ = ["create_app", "build", "Posting", "ClassifyRequest", "PostingText", "EmbedRequest", "QueryEmbedRequest",
           "EmbedResponse"]


class Answers(Protocol):
    @property
    def version(self) -> dict: ...

    def classify(self, postings: Sequence[dict]) -> list[Decision]: ...


class Embeds(Protocol):
    @property
    def model(self) -> str: ...

    def embed(self, postings: Sequence[dict]) -> list[list[float]]: ...

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]: ...


class Posting(BaseModel):
    job_url: str
    title: str
    description: str
    lane: Literal["full_time", "internship"]


class ClassifyRequest(BaseModel):
    postings: list[Posting]


class PostingText(BaseModel):
    title: str
    description: str


class EmbedRequest(BaseModel):
    postings: list[PostingText]


class QueryEmbedRequest(BaseModel):
    queries: list[str]


class EmbedResponse(BaseModel):
    model: str
    embeddings: list[list[float]]


def create_app(classifier: Answers, embedder: Embeds) -> FastAPI:
    app = FastAPI(title="job-posting-classifier")
    registry = CollectorRegistry()
    buckets = (0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
    latency = Histogram("classify_request_seconds", "Time to answer one classify request", registry=registry,
                        buckets=buckets)
    embed_latency = Histogram("embed_request_seconds", "Time to answer one embed request", registry=registry,
                              buckets=buckets)
    query_latency = Histogram("embed_query_request_seconds", "Time to answer one query embed request",
                              registry=registry, buckets=buckets)
    batch_size = Histogram("classify_batch_postings", "Postings in one classify request", registry=registry,
                           buckets=(1, 2, 4, 8, 16, 32, 64, 128))
    decisions = Counter("classify_decisions", "Postings answered, by lane and decision", ["lane", "decision"],
                        registry=registry)
    answered = Counter("http_requests", "Requests answered, by route and status", ["route", "status"],
                       registry=registry)
    log = logging.getLogger("serve.requests")
    model_lock = threading.Lock()

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            route = "unmatched"
            matched = request.scope.get("route")
            if matched is not None:
                route = matched.path
            latency_ms = (time.perf_counter() - started) * 1000
            answered.labels(route, str(status)).inc()
            log.info(json.dumps({"method": request.method, "route": route, "status": status,
                                 "latency_ms": round(latency_ms, 1)}))
        return response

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

    @app.post("/embed")
    def embed(request: EmbedRequest) -> EmbedResponse:
        started = time.perf_counter()
        postings = [posting.model_dump() for posting in request.postings]
        with model_lock:
            embeddings = embedder.embed(postings)
        embed_latency.observe(time.perf_counter() - started)
        return EmbedResponse(model=embedder.model, embeddings=embeddings)

    @app.post("/embed/query")
    def embed_query(request: QueryEmbedRequest) -> EmbedResponse:
        started = time.perf_counter()
        with model_lock:
            embeddings = embedder.embed_queries(request.queries)
        query_latency.observe(time.perf_counter() - started)
        return EmbedResponse(model=embedder.model, embeddings=embeddings)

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
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    threads = int(os.environ["THREADS"])
    return create_app(Classifier(Path(os.environ["BUNDLE"]), threads),
                      Embedder(Path(os.environ["EMBEDDER_BUNDLE"]), threads))
