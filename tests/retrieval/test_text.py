from tokenizers import Tokenizer, models, pre_tokenizers

from retrieval.text import posting_text, serving_tokenizer

WORDS = ["[PAD]", "[UNK]", "data", "engineer", "python", "sql", "senior"]


def write_tokenizer(path):
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path))
    return path


def test_the_text_is_the_title_then_the_description_cut_to_its_budget():
    text = posting_text({"title": "Data Engineer", "description": "x" * 7000})
    assert text.startswith("Data Engineer\nxxx")
    assert len(text) == len("Data Engineer\n") + 6000


def test_the_tokenizer_truncates_at_the_length_and_pads_a_batch_to_its_longest_row(tmp_path):
    tokenizer = serving_tokenizer(write_tokenizer(tmp_path / "tokenizer.json"), max_length=3, pad_token="[PAD]")
    one, two = tokenizer.encode_batch(["data engineer python sql", "senior"])
    assert one.ids == [2, 3, 4]
    assert two.ids == [6, 0, 0]
    assert two.attention_mask == [1, 0, 0]


def test_a_pair_is_truncated_from_the_longer_side(tmp_path):
    tokenizer = serving_tokenizer(write_tokenizer(tmp_path / "tokenizer.json"), max_length=4, pad_token="[PAD]")
    encoding = tokenizer.encode("senior", "data engineer python sql")
    assert encoding.ids == [6, 2, 3, 4]
    assert encoding.type_ids == [0, 1, 1, 1]
