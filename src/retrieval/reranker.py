"""The ms-marco-MiniLM-L6-v2 cross-encoder the retrieval evals score, loaded from a bundle retrieval.export_onnx writes.

The service does not serve it, since it lowered every metric on the posting queries and on the natural-language
queries. The evals keep it as the reranking arm. Each pair runs alone, the batch the parity check timed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from retrieval.text import posting_text
from serve.retrieval import Bundle

__all__ = ["Reranker"]


class Reranker(Bundle):
    def score(self, query: dict, postings: Sequence[dict]) -> list[float]:
        """Return the cross-encoder's score of each posting against the query, higher for a closer match."""
        return self.score_texts(posting_text(query), [posting_text(posting) for posting in postings])

    def score_texts(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return the cross-encoder's score of each text against the query text."""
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
