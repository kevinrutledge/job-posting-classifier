import pytest

from retrieval.stats import cluster_bootstrap, cluster_permutation, per_query, split_by_cluster


def test_per_query_scores_each_query_and_scores_a_query_the_run_misses_zero():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 1}}
    run = {"q1": {"a": 0.9, "x": 0.5}, "q2": {"x": 0.9, "b": 0.5}}
    assert per_query(qrels, run, "mrr") == {"q1": 1.0, "q2": 0.5, "q3": 0.0}


def test_the_bootstrap_mean_weighs_queries_and_collapses_when_every_query_agrees():
    values = {"a1": 1.0, "a2": 1.0, "a3": 1.0, "b1": 0.0}
    cluster_of = {"a1": "a", "a2": "a", "a3": "a", "b1": "b"}
    mean, low, high = cluster_bootstrap(values, cluster_of, resamples=2000)
    assert mean == 0.75
    assert low == 0.0
    assert high == 1.0
    assert cluster_bootstrap({"a1": 0.5, "b1": 0.5}, {"a1": "a", "b1": "b"}) == (0.5, 0.5, 0.5)


def test_the_permutation_finds_no_difference_between_one_system_and_itself():
    values = {f"q{i}": i / 10 for i in range(10)}
    assert cluster_permutation(values, values, {query: query for query in values}) == 1.0


def test_a_difference_every_cluster_shows_is_significant():
    first = {f"q{i}": 1.0 for i in range(12)}
    second = {f"q{i}": 0.0 for i in range(12)}
    assert cluster_permutation(first, second, {query: query for query in first}) < 0.01


def test_a_difference_one_cluster_shows_is_not_significant_however_many_queries_it_has():
    first = {f"q{i}": 1.0 for i in range(10)} | {"r": 0.5}
    second = {f"q{i}": 0.0 for i in range(10)} | {"r": 0.5}
    cluster_of = {f"q{i}": "big" for i in range(10)} | {"r": "r"}
    assert cluster_permutation(first, second, cluster_of) == pytest.approx(1.0)


def test_the_split_keeps_every_cluster_on_one_side():
    cluster_of = {f"q{i}": f"c{i // 2}" for i in range(12)}
    tune, test = split_by_cluster(sorted(cluster_of), cluster_of, share=1 / 3)
    assert len(tune) == 4
    assert {cluster_of[query] for query in tune}.isdisjoint({cluster_of[query] for query in test})
    assert sorted(tune + test) == sorted(cluster_of)
