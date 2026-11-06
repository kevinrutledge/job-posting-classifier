import numpy as np
import pytest

from retrieval.systems import bm25_runs, convex, dense_runs, normalized, ranked, rerank_runs, rrf


def row(url, title, description):
    return {"job_url": url, "title": title, "description": description}


def test_bm25_ranks_the_posting_sharing_rare_words_first_and_leaves_out_the_query_row():
    corpus = [row("q", "Kafka Engineer", "flink kafka streaming"), row("x", "Kafka Engineer", "flink kafka"),
              row("y", "Engineer", "react css"), row("z", "Engineer", "streaming video")]
    run = bm25_runs(corpus, {"q": "Kafka Engineer flink kafka streaming"}, {"q": "q"})["q"]
    assert "q" not in run
    assert ranked(run)[0] == "x"


def test_bm25_takes_a_text_query_with_no_row_of_its_own():
    corpus = [row("x", "Kafka Engineer", "flink kafka"), row("y", "Frontend Engineer", "react css")]
    run = bm25_runs(corpus, {"n1": "react developer"})["n1"]
    assert list(run) == ["y"]


def test_dense_ranks_by_cosine_and_leaves_out_the_query_row():
    vectors = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    run = dense_runs(vectors, ["q", "near", "far"], {"q": vectors[0]}, {"q": "q"})["q"]
    assert list(run) == ["near", "far"]


def test_rrf_puts_a_row_both_rankings_carry_over_one_ranked_first_by_one():
    fused = rrf({"q": {"a": 3.0, "b": 2.0, "c": 1.0}}, {"q": {"b": 3.0, "c": 2.0}})["q"]
    assert ranked(fused) == ["b", "c", "a"]
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_min_max_scales_a_query_to_the_unit_range_and_a_single_score_to_one():
    assert normalized({"a": 10.0, "b": 5.0, "c": 0.0}) == {"a": 1.0, "b": 0.5, "c": 0.0}
    assert normalized({"a": 3.0}) == {"a": 1.0}


def test_convex_fusion_weights_dense_against_lexical_and_scores_a_missing_row_zero():
    lexical = {"q": {"a": 10.0, "b": 0.0}}
    dense = {"q": {"b": 0.9, "c": 0.1}}
    assert ranked(convex(lexical, dense, 1.0)["q"])[0] == "b"
    assert ranked(convex(lexical, dense, 0.0)["q"])[0] == "a"
    assert convex(lexical, dense, 0.5)["q"] == {"a": 0.5, "b": 0.5, "c": 0.0}


def test_the_rerank_rescores_the_head_and_keeps_the_tail_below_it():
    run = {"q": {"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}}
    reranked = rerank_runs(run, lambda query, urls: [{"a": -1.0, "b": 2.0}[url] for url in urls], depth=2)["q"]
    assert ranked(reranked) == ["b", "a", "c", "d"]
