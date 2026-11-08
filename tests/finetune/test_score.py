import math
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")

import mlx.core as mx

from finetune import score
from finetune.score import VERDICT_TOKENS, Instruction, Reader, floor_agreement, summary

ROW = {"job_url": "u", "lane": "full_time", "title": "Data Engineer", "description": "three years of python"}
VOCAB = 1000


class ChatTokenizer:
    def apply_chat_template(self, chat, **kwargs):
        return [1, 2, 3]


def logprobs(true: float, false: float) -> mx.array:
    values = [-50.0] * VOCAB
    values[VERDICT_TOKENS[" true"]] = math.log(true)
    values[VERDICT_TOKENS[" false"]] = math.log(false)
    return mx.array(values)


def stream(pieces):
    """Return a stream_generate stand-in that yields each (text, token, logprobs) piece."""
    def fake(model, tokenizer, tokens, max_tokens):
        for text, token, probs in pieces:
            yield SimpleNamespace(text=text, token=token, logprobs=probs)
    return fake


def test_the_score_is_true_over_true_and_false_at_the_verdict_token(monkeypatch):
    calls = []
    pieces = [("I think it is", 7, logprobs(0.5, 0.5)), (" false", VERDICT_TOKENS[" false"], logprobs(0.1, 0.9)),
              ('. {"is_entry_level":', 8, logprobs(0.5, 0.5)), (" true", VERDICT_TOKENS[" true"], logprobs(0.6, 0.2)),
              (', "years_floor": 3}', 9, logprobs(0.5, 0.5))]

    def counted(*args, **kwargs):
        calls.append(1)
        return stream(pieces)(*args, **kwargs)

    monkeypatch.setattr(score, "stream_generate", counted)
    reader = Reader(None, ChatTokenizer(), Instruction())
    assert reader.predict([ROW]) == [True]
    assert reader.scores([ROW]) == [pytest.approx(0.75)]
    assert reader.reads[next(iter(reader.reads))]["years_floor"] == 3
    assert len(calls) == 1


def test_an_answer_that_does_not_parse_is_out_of_reach_and_counted(monkeypatch):
    monkeypatch.setattr(score, "stream_generate", stream([("in reach", 7, logprobs(0.5, 0.5))]))
    reader = Reader(None, ChatTokenizer(), Instruction())
    assert (reader.predict([ROW]), reader.scores([ROW])) == ([False], [0.0])
    assert summary(reader.reads)["unparsed"] == 1


def test_a_verdict_without_its_token_scores_as_its_verdict_and_is_counted(monkeypatch):
    monkeypatch.setattr(score, "stream_generate", stream([('{"is_entry_level":true,"years_floor":null}', 7,
                                                          logprobs(0.5, 0.5))]))
    reader = Reader(None, ChatTokenizer(), Instruction())
    assert reader.scores([ROW]) == [1.0]
    assert summary(reader.reads)["unscored"] == 1


def test_the_floor_agrees_only_on_parsed_full_time_reads(monkeypatch):
    monkeypatch.setattr(score, "stream_generate", stream([('{"is_entry_level": true, "years_floor": 3}', 7,
                                                          logprobs(0.5, 0.5))]))
    reader = Reader(None, ChatTokenizer(), Instruction())
    reader.predict([ROW])
    records = [{**ROW, "years_floor": 3}, {**ROW, "lane": "internship", "years_floor": None}]
    assert floor_agreement(reader.reads, records) == {"rows": 1, "agreement": 1.0}


class ThreeAnswers(Instruction):
    def keys(self, row):
        return ('"a":', '"b":', '"c":')


def test_the_score_is_the_product_over_every_answer_key(monkeypatch):
    pieces = [('{"a":', 7, logprobs(0.5, 0.5)), (" true", VERDICT_TOKENS[" true"], logprobs(0.8, 0.2)),
              (', "b":', 8, logprobs(0.5, 0.5)), (" true", VERDICT_TOKENS[" true"], logprobs(0.5, 0.5)),
              (', "c":', 9, logprobs(0.5, 0.5)), (" false", VERDICT_TOKENS[" false"], logprobs(0.25, 0.75)),
              (', "is_entry_level": false, "years_floor": null}', 10, logprobs(0.5, 0.5))]
    monkeypatch.setattr(score, "stream_generate", stream(pieces))
    reader = Reader(None, ChatTokenizer(), ThreeAnswers())
    assert reader.scores([ROW]) == [pytest.approx(0.8 * 0.5 * 0.25)]
