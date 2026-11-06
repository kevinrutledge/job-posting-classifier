"""The ONNX embedder the serving image runs, loaded from a bundle retrieval.export_onnx writes.

A bundle directory has model.onnx, tokenizer.json, and model.json, which names the model by its hash and carries the
token length, the pad token, and the query prefix. The service forms each posting's text with posting_text, the text
the parity check read, and puts the bundle's prefix before each search query, the format the retrieval eval measured,
so no caller rebuilds either. The model runs one input at a time, the batch the parity check timed, since padding a
batch to its longest row adds attention work.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from retrieval.text import posting_text, serving_tokenizer

__all__ = ["Bundle", "Embedder"]


class Bundle:
    def __init__(self, bundle: Path, threads: int) -> None:
        self.config = json.loads((bundle / "model.json").read_text())
        self.tokenizer = serving_tokenizer(bundle / "tokenizer.json", self.config["max_length"],
                                           self.config["pad_token"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(bundle / "model.onnx"), options, providers=["CPUExecutionProvider"])

    @property
    def model(self) -> str:
        return self.config["model"]


class Embedder(Bundle):
    def embed(self, postings: Sequence[dict]) -> list[list[float]]:
        """Return each posting's unit-length embedding."""
        return self.embed_texts([posting_text(posting) for posting in postings])

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Return each search query's unit-length embedding, the bundle's query prefix before it."""
        prefix = self.config.get("query_prefix", "")
        return self.embed_texts([prefix + query for query in queries])

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return each text's unit-length embedding."""
        embeddings: list[list[float]] = []
        for text in texts:
            encoding = self.tokenizer.encode(text)
            inputs = {
                "input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
            }
            embeddings.append(self.session.run(["embeddings"], inputs)[0][0].tolist())
        return embeddings
