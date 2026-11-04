"""Train the TensorFlow baseline, TF-IDF features into a Keras MLP, and score it on every row set the repo reports.

The model reads what Haiku read, the title and the first 6,000 characters of the description, with the lane as a
leading token, so one model answers both the full-time and the internship question. The TextVectorization layer is
adapted on train alone and sits inside the model, so the saved model takes raw text. Training is class-weighted, stops
on dev PR-AUC, and the decision threshold is the one that maximizes F1 on dev, so no test row sets anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from evaluate.report import Row, format_table, report, split_rows

__all__ = ["main", "model_text", "build_model", "best_threshold"]

MAX_DESCRIPTION = 6000
LANE_TOKENS = {"full_time": "lanefulltime", "internship": "laneinternship"}
MAX_TOKENS = 50000
HIDDEN = 64
DROPOUT = 0.5
BATCH = 64
EPOCHS = 30
PATIENCE = 3
SEED = 0


def model_text(row: Row) -> str:
    return f"{LANE_TOKENS[row['lane']]} {row['title']}\n{row['description'][:MAX_DESCRIPTION]}"


def as_dataset(rows: list[Row], shuffle: bool) -> tf.data.Dataset:
    texts = [model_text(row) for row in rows]
    labels = np.array([float(row["label"]) for row in rows], dtype="float32")
    dataset = tf.data.Dataset.from_tensor_slices((texts, labels))
    if shuffle:
        dataset = dataset.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)
    return dataset.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def build_model(train_texts: list[str]) -> keras.Model:
    vectorizer = keras.layers.TextVectorization(max_tokens=MAX_TOKENS, ngrams=2, output_mode="tf_idf")
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(train_texts).batch(256))
    inputs = keras.Input(shape=(1,), dtype="string")
    features = vectorizer(inputs)
    hidden = keras.layers.Dense(HIDDEN, activation="relu")(features)
    hidden = keras.layers.Dropout(DROPOUT)(hidden)
    outputs = keras.layers.Dense(1, activation="sigmoid")(hidden)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def best_threshold(labels: list[bool], scores: np.ndarray) -> float:
    """Return the score threshold that maximizes F1 over the given rows."""
    best, best_f1 = 0.5, -1.0
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        true_positives = int(np.sum(predicted & np.array(labels)))
        if true_positives == 0:
            continue
        precision = true_positives / int(np.sum(predicted))
        recall = true_positives / sum(labels)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best, best_f1 = float(threshold), f1
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/keras_tfidf.keras"))
    parser.add_argument("--out", type=Path, default=Path("data/results/keras_tfidf.json"))
    args = parser.parse_args(argv)
    keras.utils.set_random_seed(SEED)

    train = split_rows(args.dataset, "train")
    dev = split_rows(args.dataset, "dev")
    positives = sum(row["label"] for row in train)
    class_weight = {0: len(train) / (2 * (len(train) - positives)), 1: len(train) / (2 * positives)}

    model = build_model([model_text(row) for row in train])
    stop = keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=PATIENCE, restore_best_weights=True)
    history = model.fit(as_dataset(train, shuffle=True), validation_data=as_dataset(dev, shuffle=False),
                        epochs=EPOCHS, class_weight=class_weight, callbacks=[stop], verbose=2)

    def scores(rows: list[Row]) -> list[float]:
        texts = tf.constant([model_text(row) for row in rows])
        return model.predict(texts, batch_size=256, verbose=0).reshape(-1).tolist()

    threshold = best_threshold([row["label"] for row in dev], np.array(scores(dev)))

    def predict(rows: list[Row]) -> list[bool]:
        return [bool(score >= threshold) for score in scores(rows)]

    results = report(args.dataset, args.evals, predict, scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run = {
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
