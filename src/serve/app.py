"""FastAPI HTTP service exposing ONNX classification, embedding, and Prometheus metrics.

Model loading and cascade thresholding live in ``serve.model`` and
``serve.retrieval``; this module wires HTTP schemas, request logging,
metrics, and process-level inference serialization.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel

from serve.model import Classifier, Decision
from serve.retrieval import Embedder

__all__ = [
    "ClassifyRequest",
    "EmbedRequest",
    "EmbedResponse",
    "Posting",
    "PostingText",
    "QueryEmbedRequest",
    "build",
    "create_app",
]

# Latency buckets cover fast query embeddings (tens of ms) through large CPU classify batches (tens of s).
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
BATCH_SIZE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)


class Answers(Protocol):
    @property
    def version(self) -> dict[str, Any]: ...

    def classify(self, postings: Sequence[dict[str, Any]]) -> list[Decision]: ...


class Embeds(Protocol):
    @property
    def model(self) -> str: ...

    def embed(self, postings: Sequence[dict[str, Any]]) -> list[list[float]]: ...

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


@dataclass(frozen=True)
class ServiceMetrics:
    registry: CollectorRegistry
    classify_latency: Histogram
    embed_latency: Histogram
    query_latency: Histogram
    batch_size: Histogram
    decisions: Counter
    http_requests: Counter


def create_metrics() -> ServiceMetrics:
    registry = CollectorRegistry()
    return ServiceMetrics(
        registry=registry,
        classify_latency=Histogram(
            "classify_request_seconds",
            "Time to answer one classify request",
            registry=registry,
            buckets=LATENCY_BUCKETS,
        ),
        embed_latency=Histogram(
            "embed_request_seconds",
            "Time to answer one embed request",
            registry=registry,
            buckets=LATENCY_BUCKETS,
        ),
        query_latency=Histogram(
            "embed_query_request_seconds",
            "Time to answer one query embed request",
            registry=registry,
            buckets=LATENCY_BUCKETS,
        ),
        batch_size=Histogram(
            "classify_batch_postings",
            "Postings in one classify request",
            registry=registry,
            buckets=BATCH_SIZE_BUCKETS,
        ),
        decisions=Counter(
            "classify_decisions",
            "Postings answered, by lane and decision",
            ["lane", "decision"],
            registry=registry,
        ),
        http_requests=Counter(
            "http_requests",
            "Requests answered, by route and status",
            ["route", "status"],
            registry=registry,
        ),
    )


def create_app(classifier: Answers, embedder: Embeds) -> FastAPI:
    """Create the FastAPI app backed by ``classifier`` and ``embedder``."""
    app = FastAPI(title="job-posting-classifier")
    metrics_store = create_metrics()
    request_log = logging.getLogger("serve.requests")

    # Serialize ONNX inference per pod: concurrent threadpool calls allocate parallel attention buffers and OOM at 1.5 GiB.
    model_lock = threading.Lock()

    @app.middleware("http")
    async def record_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            matched = request.scope.get("route")
            # Collapse unknown paths under one label so scanner probes cannot explode Prometheus cardinality.
            route = matched.path if matched is not None else "unmatched"
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            metrics_store.http_requests.labels(route, str(status)).inc()
            request_log.info(
                json.dumps({"method": request.method, "route": route, "status": status, "latency_ms": latency_ms})
            )
        return response

    @app.post("/classify")
    def classify(request: ClassifyRequest) -> dict[str, Any]:
        started = time.perf_counter()
        postings = [posting.model_dump() for posting in request.postings]
        with model_lock:
            results = classifier.classify(postings)
        for posting, result in zip(postings, results, strict=True):
            metrics_store.decisions.labels(posting["lane"], result.decision).inc()
        metrics_store.batch_size.observe(len(postings))
        metrics_store.classify_latency.observe(time.perf_counter() - started)
        return {"model": classifier.version["model"], "results": [asdict(result) for result in results]}

    @app.post("/embed")
    def embed(request: EmbedRequest) -> EmbedResponse:
        started = time.perf_counter()
        postings = [posting.model_dump() for posting in request.postings]
        with model_lock:
            embeddings = embedder.embed(postings)
        metrics_store.embed_latency.observe(time.perf_counter() - started)
        return EmbedResponse(model=embedder.model, embeddings=embeddings)

    @app.post("/embed/query")
    def embed_query(request: QueryEmbedRequest) -> EmbedResponse:
        started = time.perf_counter()
        with model_lock:
            embeddings = embedder.embed_queries(request.queries)
        metrics_store.query_latency.observe(time.perf_counter() - started)
        return EmbedResponse(model=embedder.model, embeddings=embeddings)

    @app.get("/version")
    def version() -> dict[str, Any]:
        return classifier.version

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(metrics_store.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def build() -> FastAPI:
    """Factory entry point for ``uvicorn --factory``, reading ``BUNDLE``, ``EMBEDDER_BUNDLE``, and ``THREADS``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    threads = int(os.environ["THREADS"])
    classifier = Classifier(Path(os.environ["BUNDLE"]), threads)
    embedder = Embedder(Path(os.environ["EMBEDDER_BUNDLE"]), threads)
    return create_app(classifier, embedder)
