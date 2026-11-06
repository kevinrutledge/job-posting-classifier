import pytest
import torch
from transformers import BertForSequenceClassification, BertModel

from retrieval import export_onnx as retrieval_export
from tests.bundles import bert_config, retrieval_bundle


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
