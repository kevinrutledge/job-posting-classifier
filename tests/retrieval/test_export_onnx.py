import numpy as np
import onnxruntime as ort
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, ModernBertConfig, ModernBertModel

from retrieval.export_onnx import EMBEDDER, RERANKER, export, ranking_changes


def bert_config(**overrides):
    return BertConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      max_position_embeddings=64, **overrides)


def modernbert_config():
    return ModernBertConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                            num_attention_heads=2, local_attention=16, global_attn_every_n_layers=3, pad_token_id=0)


def inputs(batch, length):
    torch.manual_seed(1)
    input_ids = torch.randint(1, 128, (batch, length))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, length - 10:] = 0
    return input_ids, attention_mask


@pytest.mark.parametrize("build", [lambda: BertModel(bert_config()), lambda: ModernBertModel(modernbert_config())])
def test_the_embedder_graph_returns_the_normalized_cls_state_at_another_batch_and_length(tmp_path, build):
    torch.manual_seed(0)
    model = build().eval()
    model.save_pretrained(tmp_path / "model")
    export(tmp_path / "model", EMBEDDER, tmp_path / "model.onnx", max_length=64)

    input_ids, attention_mask = inputs(3, 40)
    with torch.no_grad():
        cls = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
    expected = torch.nn.functional.normalize(cls, dim=-1).numpy()
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(["embeddings"], {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()})[0]
    assert np.allclose(got, expected, atol=1e-5)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)


def test_the_reranker_graph_returns_one_score_per_pair_at_another_batch_and_length(tmp_path):
    torch.manual_seed(0)
    model = BertForSequenceClassification(bert_config(num_labels=1)).eval()
    model.save_pretrained(tmp_path / "model")
    export(tmp_path / "model", RERANKER, tmp_path / "model.onnx", max_length=64)

    input_ids, attention_mask = inputs(3, 40)
    token_type_ids = torch.zeros_like(input_ids)
    token_type_ids[:, 20:] = 1
    with torch.no_grad():
        expected = model(input_ids=input_ids, attention_mask=attention_mask,
                         token_type_ids=token_type_ids).logits[:, 0].numpy()
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(["scores"], {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy(),
                                   "token_type_ids": token_type_ids.numpy()})[0]
    assert got.shape == (3,)
    assert np.allclose(got, expected, atol=1e-5)


def test_a_checkpoint_stored_in_float16_exports_a_float32_graph(tmp_path):
    torch.manual_seed(0)
    BertModel(bert_config()).half().save_pretrained(tmp_path / "model")
    export(tmp_path / "model", EMBEDDER, tmp_path / "model.onnx", max_length=64)

    input_ids, attention_mask = inputs(3, 40)
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(["embeddings"], {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()})[0]
    assert got.dtype == np.float32


def test_a_changed_top_counts_only_where_the_reference_top_is_not_a_tie():
    expected = np.array([[0.9, 0.5, 0.1], [0.7, 0.7, 0.1], [0.2, 0.8, 0.3]])
    got = np.array([[0.4, 0.6, 0.1], [0.7, 0.70001, 0.1], [0.2, 0.8, 0.3]])
    assert ranking_changes(expected, got) == (1, 1)
