"""Train and evaluate the TensorFlow/Keras TF-IDF MLP baseline.

Adapts a ``TextVectorization`` layer on train text (lane token, title, and
truncated description) inside the saved ``.keras`` model so inference accepts
raw strings, trains with balanced class weights and early stopping on dev
PR-AUC, selects the F1-maximizing dev threshold, and writes the model and report
JSON. Leaves out per-row score export (handled by ``baselines.keras_scores``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf

from evaluate.metrics import best_threshold
from evaluate.report import Row, format_table, report, split_rows

__all__ = ["MAX_DESCRIPTION", "build_model", "main", "model_text"]

# Matches the description character window Haiku receives when labeling postings.
MAX_DESCRIPTION = 6000
LANE_TOKENS = {"full_time": "lanefulltime", "internship": "laneinternship"}
MAX_TOKENS = 50000
NGRAMS = 2
HIDDEN = 64
DROPOUT = 0.5
LEARNING_RATE = 1e-3
BATCH = 64
INFERENCE_BATCH = 256
EPOCHS = 30
PATIENCE = 3
SEED = 0


def model_text(row: Row) -> str:
    """Format a row as ``'<lane_token> <title>\\n<truncated_description>'``."""
    lane_token = LANE_TOKENS[row["lane"]]
    truncated_description = row["description"][:MAX_DESCRIPTION]
    return f"{lane_token} {row['title']}\n{truncated_description}"


def as_dataset(rows: list[Row], shuffle: bool) -> tf.data.Dataset:
    """Build a batched ``tf.data.Dataset`` of ``(text, float32_label)`` pairs."""
    texts = [model_text(row) for row in rows]
    labels = np.array([float(row["label"]) for row in rows], dtype="float32")
    dataset = tf.data.Dataset.from_tensor_slices((texts, labels))
    if shuffle:
        dataset = dataset.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def build_model(train_texts: list[str]) -> keras.Model:
    """Return a compiled Keras TF-IDF MLP with its vectorizer adapted on ``train_texts``."""
    vectorizer = keras.layers.TextVectorization(max_tokens=MAX_TOKENS, ngrams=NGRAMS, output_mode="tf_idf")
    adapt_dataset = tf.data.Dataset.from_tensor_slices(train_texts).batch(INFERENCE_BATCH)
    vectorizer.adapt(adapt_dataset)

    inputs = keras.Input(shape=(1,), dtype="string")
    features = vectorizer(inputs)
    hidden = keras.layers.Dense(HIDDEN, activation="relu")(features)
    hidden = keras.layers.Dropout(DROPOUT)(hidden)
    outputs = keras.layers.Dense(1, activation="sigmoid")(hidden)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training, saving, and reporting the Keras TF-IDF baseline."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/keras_tfidf.keras"))
    parser.add_argument("--out", type=Path, default=Path("data/results/keras_tfidf.json"))
    args = parser.parse_args(argv)

    keras.utils.set_random_seed(SEED)
    train_rows = split_rows(args.dataset, "train")
    dev_rows = split_rows(args.dataset, "dev")

    positive_count = sum(row["label"] for row in train_rows)
    negative_count = len(train_rows) - positive_count
    class_weight = {
        0: len(train_rows) / (2 * negative_count),
        1: len(train_rows) / (2 * positive_count),
    }

    train_texts = [model_text(row) for row in train_rows]
    model = build_model(train_texts)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=PATIENCE,
        restore_best_weights=True,
    )
    train_dataset = as_dataset(train_rows, shuffle=True)
    dev_dataset = as_dataset(dev_rows, shuffle=False)
    history = model.fit(
        train_dataset,
        validation_data=dev_dataset,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )

    def scores(rows: list[Row]) -> list[float]:
        texts = tf.constant([model_text(row) for row in rows])
        raw_predictions = model.predict(texts, batch_size=INFERENCE_BATCH, verbose=0)
        return raw_predictions.reshape(-1).tolist()

    dev_labels = [row["label"] for row in dev_rows]
    dev_scores = np.array(scores(dev_rows))
    threshold = best_threshold(dev_labels, dev_scores)

    def predict(rows: list[Row]) -> list[bool]:
        return [bool(score >= threshold) for score in scores(rows)]

    results = report(args.dataset, args.evals, predict, scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run: dict[str, Any] = {
        "seed": SEED,
        "fingerprints": manifest["fingerprints"],
        "cutoff": manifest["cutoff"],
        "epochs_run": len(history.history["loss"]),
        "best_dev_pr_auc": max(history.history["val_pr_auc"]),
        "threshold": threshold,
        "results": results,
    }

    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")

    print(f"threshold {threshold:.3f} after {run['epochs_run']} epochs")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
