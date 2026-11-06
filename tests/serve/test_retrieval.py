import numpy as np
import pytest

from serve.retrieval import Embedder
from tests.bundles import QUERY_PREFIX

LONG = " ".join(["python and sql"] * 10)


def posting(title, description):
    return {"title": title, "description": description}


def test_each_posting_gets_a_unit_length_vector_of_the_bundle_dimensions_in_request_order(embedder_bundle):
    a = posting("data engineer", "python and sql")
    b = posting("senior engineer", "5+ years")
    first, second, again = Embedder(embedder_bundle, threads=1).embed([a, b, a])
    assert len(first) == 32
    assert np.linalg.norm(first) == pytest.approx(1.0, abs=1e-5)
    assert first == again
    assert first != second


def test_a_posting_past_the_token_length_is_cut_at_it(embedder_bundle):
    embedder = Embedder(embedder_bundle, threads=1)
    long, longer = embedder.embed([posting("data engineer", LONG), posting("data engineer", LONG + " senior intern")])
    assert long == pytest.approx(longer)


def test_a_query_is_embedded_with_the_bundle_query_prefix_before_it(embedder_bundle):
    embedder = Embedder(embedder_bundle, threads=1)
    query = "python data engineer"
    assert embedder.embed_queries([query]) == embedder.embed_texts([QUERY_PREFIX + query])
    assert embedder.embed_queries([query]) != embedder.embed_texts([query])


def test_the_embedder_is_named_by_its_bundle(embedder_bundle):
    assert Embedder(embedder_bundle, threads=1).model == "e1"
