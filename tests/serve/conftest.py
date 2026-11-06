import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    ModernBertConfig,
    ModernBertForSequenceClassification,
)

from encoder.export_onnx import export
from retrieval import export_onnx as retrieval_export

WORDS = ["[PAD]", "[UNK]", "full-time", "internship", "posting.", "data", "engineer", "intern", "python", "sql",
         "senior", "years", "5+", "2+", "and"]
RETRIEVAL_LENGTH = 16


def write_tokenizer(path):
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path))


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle")
    torch.manual_seed(0)
    config = ModernBertConfig(vocab_size=len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                              num_attention_heads=2, local_attention=16, global_attn_every_n_layers=3,
                              pad_token_id=0, num_labels=2)
    ModernBertForSequenceClassification(config).eval().save_pretrained(path / "model")
    export(path / "model", path / "model.onnx")
    write_tokenizer(path / "tokenizer.json")
    (path / "serving.json").write_text(json.dumps({
        "model": "m1", "fingerprints": {"full_time": "f", "internship": "i"}, "cutoff": "2026-11-03",
        "target_error": 0.01, "temperature": 1.0, "lanes": {"full_time": {"low": 0.2, "high": 0.8}},
    }))
    return path


def retrieval_bundle(path, model, kind, model_id):
    model.eval().save_pretrained(path / "model")
    retrieval_export.export(path / "model", kind, path / "model.onnx", max_length=RETRIEVAL_LENGTH)
    write_tokenizer(path / "tokenizer.json")
    (path / "model.json").write_text(json.dumps({
        "model": model_id, "kind": kind, "max_length": RETRIEVAL_LENGTH, "pad_token": "[PAD]", "dimensions": 32,
    }))
    return path


def bert_config(**overrides):
    return BertConfig(vocab_size=len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, max_position_embeddings=64, **overrides)


@pytest.fixture(scope="session")
def embedder_bundle(tmp_path_factory):
    torch.manual_seed(0)
    model = BertModel(bert_config())
    return retrieval_bundle(tmp_path_factory.mktemp("embedder"), model, retrieval_export.EMBEDDER, "e1")


@pytest.fixture(scope="session")
def reranker_bundle(tmp_path_factory):
    torch.manual_seed(0)
    model = BertForSequenceClassification(bert_config(num_labels=1))
    return retrieval_bundle(tmp_path_factory.mktemp("reranker"), model, retrieval_export.RERANKER, "r1")
