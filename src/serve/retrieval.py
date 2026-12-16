"""ONNX Runtime dense embedder loaded from a retrieval export bundle.

Export and parity verification live in ``retrieval.export_onnx``; this module
loads ``model.onnx``, ``tokenizer.json``, and ``model.json`` and produces
unit-length posting and prefixed query embeddings one input at a time.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from retrieval.text import posting_text, serving_tokenizer

__all__ = ["Bundle", "Embedder"]


class Bundle:
    def __init__(self, bundle: Path, threads: int) -> None:
        self.config: dict[str, Any] = json.loads((bundle / "model.json").read_text())
        self.tokenizer = serving_tokenizer(
            bundle / "tokenizer.json",
            self.config["max_length"],
            self.config["pad_token"],
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(bundle / "model.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    @property
    def model(self) -> str:
        return str(self.config["model"])


class Embedder(Bundle):
    def embed(self, postings: Sequence[dict[str, Any]]) -> list[list[float]]:
        """Return unit-length embeddings for formatted posting dicts."""
        return self.embed_texts([posting_text(posting) for posting in postings])

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Return unit-length embeddings for search queries with the bundle's query prefix."""
        prefix = str(self.config.get("query_prefix", ""))
        return self.embed_texts([prefix + query for query in queries])

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode each text individually to avoid padding overhead on CPU inference."""
        embeddings: list[list[float]] = []
        for text in texts:
            encoding = self.tokenizer.encode(text)
            inputs = {
                "input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
            }
            vector = self.session.run(["embeddings"], inputs)[0][0].tolist()
            embeddings.append(vector)
        return embeddings
