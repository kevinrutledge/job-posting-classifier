# job-posting-classifier

Seniority classification and retrieval pipeline for software engineering job postings, distilled from audited teacher labels, verified with monotonicity probes, exported to CPU ONNX, and served via FastAPI on Kubernetes.

---

## 1. The Problem (Whiteboard First)

Job titles alone are unreliable seniority filters because employers routinely pair plain titles ("Software Engineer") with high experience floors or graduate-degree gates buried inside the posting body. A production classifier also has to keep its accuracy on postings published months later without carrying gigabytes of PyTorch inside the serving container.

```mermaid
flowchart LR
    A["Raw Job Postings"] --> B["Duplicate-Grouped\nTemporal Splits\n(286 test / 1,968 future)"]
    B --> C["Baselines & Policy Probe\nTitle Rule, TF-IDF,\nB-Spline Logistic"]
    B --> D["Distilled Encoder\nPyTorch / MLX LoRA ->\nCPU ONNX Bundle"]
    D --> E["FastAPI + Kubernetes\nZero PyTorch in Image\n~5s Rehearsed Rollback"]
```

---

## 2. Simplify (Baseline First)

Before fine-tuning a neural encoder, three simpler baselines establish what each layer buys:

1. **Title rule (`0.865` test / `0.868` temporal F1):** Filters obvious senior titles only, leaving hard full-time rows at base-rate precision (`0.762` / `0.767`).
2. **TF-IDF logistic regression (`0.891` / `0.888`):** Captures lexical signals quickly on duplicate-grouped splits.
3. **B-spline policy logistic probe (`0.901` / `0.917`):** Models stated years of experience plus senior, graduate-degree, and new-grad body indicators directly, giving an interpretable monotonic audit alongside the neural encoder.

---

## 3. Presentable Evidence

<p align="center">
  <img src="docs/figures/benchmark-and-monotonicity.svg" alt="Seniority classifier F1 across test and temporal splits alongside B-spline years of experience monotonicity audit" width="820" />
  <br />
  <em>Fig. 1. Held-out and future temporal F1 across title rules, TF-IDF, B-spline logistic, and fp32 ONNX ModernBERT (left), plus the bootstrap B-spline years curve (1,000 draws) exposing upper-tail teacher mislabels (right).</em>
</p>

Measured on hard full-time rows where title rules stay at base-rate precision (286 held-out test rows and 1,968 future temporal rows, with full intervals in [docs/experiments.md](docs/experiments.md)):

| Model or Probe | Measured Result | What It Means |
| --- | ---: | --- |
| Served ONNX encoder bundle | **0.955** test / **0.950** temporal F1 | Beats TF-IDF by `+0.064` / `+0.062` F1 (McNemar `p < 10⁻⁶`), losing only `0.005` F1 under temporal shift |
| B-spline policy logistic | **0.901** test / **0.917** temporal F1 | Drops `-1.23` log-odds from 5 to 6 years, with odds ratios `0.20×` (senior), `0.40×` (MS/PhD), and `4.06×` (new-grad) |
| 9 to 12 year monotonicity probe | **+0.87** log-odds uptick | Caught 2 of 35 postings stating 11–15 years that the teacher LLM mislabeled positive |
| Rehearsed Kubernetes rollback | **~5 seconds** | Rollback and roll-forward both answered `/version` within ~5 seconds on an ONNX image with no PyTorch |

---

## 4. Expound & Collaborate (Failure Modes & Where to Zoom In)

- **Silent tail mislabels caught by shape:** Aggregate `0.955` F1 hid two mislabeled 11–15 year postings in the sparse upper tail. Plotting the 1,000-draw bootstrap B-spline exposed the `+0.87` monotonicity break immediately ([src/baselines/policy_logistic.py](src/baselines/policy_logistic.py)).
- **Checkpoint resume loss spike:** MLX Adam saves no optimizer state, so resuming LoRA fine-tuning at batch 1,400 with full learning rate spiked dev loss from `0.0150` to `0.0616` until resume warmup was added ([docs/experiments.md](docs/experiments.md)).
- **Zoom in together:**
  - Interactive benchmark and B-spline slider: [krutledge.com/apps/job-posting-classifier/](https://krutledge.com/apps/job-posting-classifier/)
  - Duplicate-grouped splits and ONNX export: [src/dataset/export.py](src/dataset/export.py) · [src/encoder/export_onnx.py](src/encoder/export_onnx.py)
  - FastAPI + Kubernetes manifests: [src/serve/app.py](src/serve/app.py) · [k8s/deployment.yaml](k8s/deployment.yaml)

---

## Running & Verifying Locally

Dependencies are split into `uv` groups (`dev`, `train`, `tf`, `serve`, `lora`):

```bash
uv sync --group dev --group serve
uv run python scripts/render_figure.py
uv run ruff check src tests
uv run mypy
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
