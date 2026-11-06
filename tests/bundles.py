"""Tiny bundles of the shape the service loads, built from random BERT weights and a word-level tokenizer."""

import json

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig

from retrieval import export_onnx as retrieval_export

WORDS = ["[PAD]", "[UNK]", "full-time", "internship", "posting.", "data", "engineer", "intern", "python", "sql",
         "senior", "years", "5+", "2+", "and", "query:"]
RETRIEVAL_LENGTH = 16
QUERY_PREFIX = "query: "


def write_tokenizer(path):
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path))


def bert_config(**overrides):
    return BertConfig(vocab_size=len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, max_position_embeddings=64, **overrides)


def retrieval_bundle(path, model, kind, model_id):
    model.eval().save_pretrained(path / "model")
    retrieval_export.export(path / "model", kind, path / "model.onnx", max_length=RETRIEVAL_LENGTH)
    write_tokenizer(path / "tokenizer.json")
    config = {"model": model_id, "kind": kind, "max_length": RETRIEVAL_LENGTH, "pad_token": "[PAD]"}
    if kind == retrieval_export.EMBEDDER:
        config |= {"dimensions": 32, "query_prefix": QUERY_PREFIX}
    (path / "model.json").write_text(json.dumps(config))
    return path
