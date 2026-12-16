# job-posting-classifier

Seniority classification and retrieval pipeline for software engineering job postings, distilled from LLM teacher labels, evaluated against held-out and temporal splits, exported to ONNX, and served via FastAPI on Kubernetes.

## Overview

Job titles alone misclassify postings whose body text hides a senior years-of-experience floor or graduate-degree requirement. This repository builds a reproducible pipeline that:

1. **Builds deterministic, duplicate-grouped splits** (`src/dataset/`) separating development, test, and future temporal windows without leakage across duplicate postings.
2. **Compares interpretable baselines against neural encoders** (`src/baselines/`, `src/encoder/`, `src/finetune/`):
   - Title-level rules and TF-IDF logistic regression.
   - Policy logistic regression on cubic B-spline years-of-experience floors and body indicators.
   - Fine-tuned PyTorch / KerasHub transformer encoders exported to ONNX for low-latency CPU serving, plus Apple Silicon MLX LoRA fine-tuning.
3. **Evaluates retrieval and classification rigor** (`src/evaluate/`, `src/retrieval/`): duplicate-group bootstrap confidence intervals, exact McNemar tests, and monotonicity/years-floor CheckList probes.
4. **Serves the exported ONNX bundle on Kubernetes** (`src/serve/`, `k8s/`): lightweight FastAPI + ONNX Runtime + Prometheus container (carrying no PyTorch or TensorFlow in the serving image) with HorizontalPodAutoscaler manifests and backlog replay jobs.

## Measured results

On hard full-time rows where title-level rules achieve only base-rate precision (286 test rows, 1,968 temporal test rows; see [docs/experiments.md](docs/experiments.md) for full intervals and probe details):

| Model | Test F1 | Temporal Test F1 |
| --- | --- | --- |
| Served distilled encoder bundle | **0.955** `[0.934, 0.973]` | **0.950** `[0.941, 0.958]` |
| Policy logistic (B-spline years floor + indicators) | 0.901 | 0.917 |
| TF-IDF logistic baseline | 0.891 | 0.888 |
| Title rule | 0.865 | 0.868 |

The served bundle leads the TF-IDF logistic baseline by `+0.064` `[0.038, 0.091]` on test and `+0.062` `[0.051, 0.072]` on temporal test (exact McNemar `p < 1e-6`), and answers `/version` within ~5 seconds during rehearsed Kubernetes rollbacks.

## Repository layout

- `src/dataset/`: split construction, deduplication, and schema validation.
- `src/baselines/`: title rules, TF-IDF logistic regression, and B-spline policy logistic models.
- `src/encoder/`: PyTorch/KerasHub encoder fine-tuning, ONNX export, and years-floor CheckList probes.
- `src/finetune/`: MLX LoRA fine-tuning and evaluation on Apple Silicon.
- `src/retrieval/`: dense/sparse retrieval export and `ranx` evaluation.
- `src/evaluate/`: held-out comparison scripts, bootstrap confidence intervals, and calibration checks.
- `src/serve/`: FastAPI + ONNX Runtime inference service with Prometheus metrics.
- `k8s/`: Kubernetes manifests (Namespace, Deployment, Service, HPA, Kustomize overlay, and backlog job).
- `docs/experiments.md`: recorded baseline, monotonicity, throughput, and rollback measurements.

## Development

Dependencies are split into `uv` dependency groups (`dev`, `train`, `tf`, `serve`, `lora`):

```bash
uv sync --group dev --group serve
uv run ruff check src tests
uv run mypy
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
