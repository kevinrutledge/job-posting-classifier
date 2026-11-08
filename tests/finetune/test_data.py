import json

from finetune.data import MAX_SEQ_LENGTH, write


class WordTokenizer:
    """Count a chat's words as its tokens."""

    def apply_chat_template(self, chat, tokenize, return_dict):
        return " ".join(message["content"] for message in chat).split()


def row(url, description):
    return {"job_url": url, "lane": "full_time", "title": "Engineer", "description": description,
            "is_entry_level": True, "years_floor": 2}


def test_the_splits_become_train_and_valid_chats_and_an_overlong_row_is_left_out(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(json.dumps(row("a", "short")) + "\n"
                                         + json.dumps(row("b", "w " * MAX_SEQ_LENGTH * 2)) + "\n")
    (dataset / "dev.jsonl").write_text(json.dumps(row("c", "short")) + "\n")
    stats = write(dataset, tmp_path / "out", WordTokenizer())
    assert (stats["train"]["rows"], stats["train"]["left_out"], stats["dev"]["rows"]) == (1, 1, 1)
    chats = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert chats[0]["messages"][-1] == {"role": "assistant", "content": '{"is_entry_level": true, "years_floor": 2}'}
    assert (tmp_path / "out" / "valid.jsonl").exists()
