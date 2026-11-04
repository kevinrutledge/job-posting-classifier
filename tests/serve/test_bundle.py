import hashlib

from serve.bundle import model_id, serving_config


def test_the_config_cascades_the_full_time_lane_at_the_one_percent_target():
    cascade = {"temperature": 1.4, "cascades": {
        "0.01": {"thresholds": {"full_time": [0.03, 0.95], "internship": [0.2, 0.9]}},
        "0.05": {"thresholds": {"full_time": [0.5, 0.55], "internship": [0.4, 0.9]}},
    }}
    manifest = {"fingerprints": {"full_time": "f", "internship": "i"}, "cutoff": "2026-11-03"}
    config = serving_config("m1", cascade, manifest)
    assert config["lanes"] == {"full_time": {"low": 0.03, "high": 0.95}}
    assert config["model"] == "m1"
    assert config["temperature"] == 1.4
    assert config["fingerprints"] == {"full_time": "f", "internship": "i"}


def test_the_model_id_is_the_start_of_the_file_hash(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"weights")
    assert model_id(path) == hashlib.sha256(b"weights").hexdigest()[:16]
