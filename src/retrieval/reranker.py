"""Score query-posting pairs with the ``ms-marco-MiniLM-L6-v2`` ONNX cross-encoder.

Used only by offline retrieval evaluations as the reranking arm; the production
service does not load this model because reranking lowered search metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from retrieval.text import posting_text
from serve.retrieval import Bundle

__all__ = ["Reranker"]


class Reranker(Bundle):
    """Cross-encoder ONNX bundle scoring one ``(query, passage)`` pair per call."""

    def score(self, query: Mapping[str, Any], postings: Sequence[Mapping[str, Any]]) -> list[float]:
        """Return relevance scores for ``postings`` against ``query`` (higher is more relevant)."""
        return self.score_texts(posting_text(query), [posting_text(posting) for posting in postings])

    def score_texts(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return relevance scores for raw passage ``texts`` against ``query``."""
        scores: list[float] = []
        for text in texts:
            encoding = self.tokenizer.encode(query, text)
            inputs = {
                "input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([encoding.type_ids], dtype=np.int64),
            }
            scores.append(float(self.session.run(["scores"], inputs)[0][0]))
        return scores
