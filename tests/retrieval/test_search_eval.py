import pytest

from retrieval.search_eval import copy_clusters, judged_share, nl_set, overlap, overlap_slices, pool_rows, tune_weight


def test_a_copy_group_is_named_by_its_first_url():
    queries = [{"query": "b", "relevant": {"a": 1, "c": 1}}, {"query": "a", "relevant": {"b": 1, "c": 1}},
               {"query": "x", "relevant": {"y": 1}}]
    assert copy_clusters(queries) == {"a": "a", "b": "a", "c": "a", "x": "x", "y": "x"}


def test_the_nl_set_keeps_the_relevant_grades_clusters_by_source_and_drops_a_query_with_none():
    rows = [{"id": "n1", "query": "python data roles", "source": "b", "judged": {"b": 2, "z": 0}},
            {"id": "n2", "query": "nurse roles", "source": "q", "judged": {"q": 0}}]
    qset = nl_set(rows, {"b": "a"})
    assert qset.qrels == {"n1": {"b": 2}}
    assert qset.cluster_of == {"n1": "a"}
    assert qset.judged == {"n1": {"b", "z"}}
    assert qset.dropped == 1


def test_the_tuned_weight_is_the_lowest_that_ranks_the_relevant_row_first():
    lexical = {"q": {"a_wrong": 1.0, "z_right": 0.0}}
    dense = {"q": {"z_right": 1.0, "a_wrong": 0.0}}
    weight, mean = tune_weight(lexical, dense, {"q": {"z_right": 1}}, ["q"])
    assert weight == 0.6
    assert mean == pytest.approx(1.0)


def test_the_judged_share_counts_the_top_rows_with_a_judgment():
    run = {"q": {"a": 3.0, "b": 2.0, "c": 1.0}}
    assert judged_share(run, {"q": {"a", "c"}}, ["q"], depth=2) == 0.5


def test_a_pool_is_the_source_and_every_run_top_rows_once():
    runs = {"one": {"n1": {"a": 2.0, "b": 1.0, "c": 0.5}}, "two": {"n1": {"b": 2.0, "d": 1.0}}}
    rows = pool_rows([{"id": "n1", "query": "q", "source": "s"}], runs, depth=2)
    assert rows == [{"id": "n1", "query": "q", "source": "s", "candidates": ["a", "b", "d", "s"]}]


def test_the_overlap_is_the_share_of_query_words_the_source_has():
    assert overlap("Python data roles", "We hire data engineers who write Python") == pytest.approx(2 / 3)


def test_the_slices_split_the_queries_at_the_median_overlap():
    values = {"bm25": {"a": 1.0, "b": 0.0, "c": 0.5}}
    slices = overlap_slices(values, {"a": 0.9, "b": 0.1, "c": 0.5})
    assert slices["median"] == 0.5
    assert (slices["low_queries"], slices["high_queries"]) == (2, 1)
    assert slices["systems"]["bm25"] == {"low": 0.25, "high": 1.0}
