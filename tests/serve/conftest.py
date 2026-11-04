import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import ModernBertConfig, ModernBertForSequenceClassification

from encoder.export_onnx import export

WORDS = ["[PAD]", "[UNK]", "full-time", "internship", "posting.", "data", "engineer", "intern", "python", "sql",
         "senior", "years", "5+", "2+", "and"]


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle")
    torch.manual_seed(0)
    config = ModernBertConfig(vocab_size=len(WORDS), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                              num_attention_heads=2, local_attention=16, global_attn_every_n_layers=3,
                              pad_token_id=0, num_labels=2)
    ModernBertForSequenceClassification(config).eval().save_pretrained(path / "model")
    export(path / "model", path / "model.onnx")
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "serving.json").write_text(json.dumps({
        "model": "m1", "fingerprints": {"full_time": "f", "internship": "i"}, "cutoff": "2026-11-03",
        "target_error": 0.01, "temperature": 1.0, "lanes": {"full_time": {"low": 0.2, "high": 0.8}},
    }))
    return path
