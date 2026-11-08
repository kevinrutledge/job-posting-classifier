import json

from encoder.text import model_text
from finetune.chat import INSTRUCTION, answer, messages, parse_answer, prompt

ROW = {"lane": "full_time", "title": "Data Engineer", "description": "three years of python", "is_entry_level": True,
       "years_floor": 3}


def test_the_prompt_is_the_instruction_above_the_encoders_text():
    assert prompt(ROW) == f"{INSTRUCTION}\n\n{model_text(ROW)}"


def test_the_chat_ends_on_the_labeled_answer_and_the_parser_reads_it_back():
    chat = messages(ROW)
    assert [message["role"] for message in chat] == ["user", "assistant"]
    assert json.loads(chat[-1]["content"]) == {"is_entry_level": True, "years_floor": 3}
    assert parse_answer(answer(ROW)) == (True, 3)
    assert parse_answer(answer({**ROW, "is_entry_level": False, "years_floor": None})) == (False, None)


def test_the_answer_is_read_from_a_fence_or_a_sentence_around_it():
    assert parse_answer('```json\n{"is_entry_level": false, "years_floor": 5}\n```') == (False, 5)
    assert parse_answer('The answer is {"is_entry_level": true, "years_floor": null}.') == (True, None)


def test_an_answer_of_another_shape_does_not_parse():
    assert parse_answer("in reach") is None
    assert parse_answer('{"is_entry_level": true') is None
    assert parse_answer('["is_entry_level"]') is None
    assert parse_answer('{"is_entry_level": "yes", "years_floor": 3}') is None
    assert parse_answer('{"is_entry_level": true, "years_floor": true}') is None
    assert parse_answer('{"is_entry_level": true, "years_floor": "3"}') is None
