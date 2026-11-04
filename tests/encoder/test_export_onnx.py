import numpy as np
import onnxruntime as ort
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

from encoder.export_onnx import decide, export


def test_the_cascade_decides_from_the_two_thresholds():
    assert decide(0.96, 0.03, 0.95) == "in_reach"
    assert decide(0.02, 0.03, 0.95) == "out_of_reach"
    assert decide(0.5, 0.03, 0.95) == "defer"


def test_the_exported_graph_matches_pytorch_at_another_batch_and_length(tmp_path):
    torch.manual_seed(0)
    config = ModernBertConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                              num_attention_heads=2, local_attention=16, global_attn_every_n_layers=3,
                              pad_token_id=0, num_labels=2)
    model = ModernBertForSequenceClassification(config).eval()
    model.save_pretrained(tmp_path / "model")
    export(tmp_path / "model", tmp_path / "model.onnx")

    input_ids = torch.randint(1, 128, (3, 40))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 30:] = 0
    with torch.no_grad():
        expected = model(input_ids=input_ids, attention_mask=attention_mask).logits.numpy()
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    got = session.run(["logits"], {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()})[0]
    assert np.allclose(got, expected, atol=1e-4)
