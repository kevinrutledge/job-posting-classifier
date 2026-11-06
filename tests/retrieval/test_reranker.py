import pytest

from retrieval.reranker import Reranker

LONG = " ".join(["python and sql"] * 10)


def posting(title, description):
    return {"title": title, "description": description}


def test_each_posting_gets_a_score_against_the_query_in_request_order(reranker_bundle):
    query = posting("data engineer", "python and sql")
    a = posting("data engineer", "python")
    b = posting("senior engineer", "5+ years")
    first, second, again = Reranker(reranker_bundle, threads=1).score(query, [a, b, a])
    assert first == again
    assert first != second


def test_a_pair_past_the_token_length_is_cut_at_it(reranker_bundle):
    reranker = Reranker(reranker_bundle, threads=1)
    query = posting("data engineer", "python")
    long, longer = reranker.score(query, [posting("data engineer", LONG), posting("data engineer", LONG + " senior")])
    assert long == pytest.approx(longer)


def test_the_reranker_is_named_by_its_bundle(reranker_bundle):
    assert Reranker(reranker_bundle, threads=1).model == "r1"
