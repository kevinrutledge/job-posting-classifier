import pytest

from retrieval.bakeoff import auc, corpus_rows, pair_ranks, zero_false_joins


def row(url, title, description):
    return {"job_url": url, "title": title, "description": description}


def test_the_distractors_leave_out_a_labeled_url_or_description():
    labeled = [row("a", "SRE", "go and rust")]
    dataset = [row("a", "SRE", "other"), row("b", "SRE", "go and rust"), row("c", "Data", "sql"),
               row("d", "ML", "torch")]
    corpus = corpus_rows(labeled, dataset, size=2, seed=0)
    assert corpus[0] == labeled[0]
    assert sorted(posting["job_url"] for posting in corpus[1:]) == ["c", "d"]


def test_a_pair_takes_the_better_rank_either_side_gives_the_other():
    run = {"a": {"x": 0.9, "b": 0.5}, "b": {"a": 0.9}, "c": {"x": 0.9}, "d": {"x": 0.9}}
    assert pair_ranks(run, [{"a": "a", "b": "b"}, {"a": "c", "b": "d"}]) == [1, None]


def test_the_join_rule_counts_the_same_pairs_above_every_different_pair():
    scores = [0.95, 0.9, 0.7, 0.8, 0.6]
    same = [True, True, True, False, False]
    assert zero_false_joins(scores, same) == (2, 0.8)
    assert auc(scores, same) == pytest.approx(5 / 6)
