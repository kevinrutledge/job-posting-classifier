# The classify service: ONNX Runtime on CPU behind FastAPI, with the classifier, embedder, and reranker bundles
# copied in. Build with models/serving written by `python -m serve.bundle` and models/retrieval by
# `python -m retrieval.export_onnx`, the embedder the one retrieval.bakeoff chose.
FROM ghcr.io/astral-sh/uv:0.11.21@sha256:ff07b86af50d4d9391d9daf4ff89ce427bc544f9aae87057e69a1cc0aa369946 AS uv

FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/app/.venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --only-group serve --no-cache
COPY src/encoder/__init__.py src/encoder/text.py src/encoder/
COPY src/retrieval/__init__.py src/retrieval/text.py src/retrieval/
COPY src/serve/ src/serve/
COPY models/serving/ bundle/
COPY models/retrieval/bge-small-en-v1.5/ embedder/
COPY models/retrieval/ms-marco-minilm-l6-v2/ reranker/
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src BUNDLE=/app/bundle EMBEDDER_BUNDLE=/app/embedder \
    RERANKER_BUNDLE=/app/reranker THREADS=2
USER 65532:65532
EXPOSE 8000
CMD ["uvicorn", "--factory", "serve.app:build", "--host", "0.0.0.0", "--port", "8000"]
