import keras
import numpy as np
import tensorflow as tf

from baselines.keras_tfidf import MAX_DESCRIPTION, best_threshold, build_model, model_text


def test_the_model_reads_the_lane_the_title_and_the_description_haiku_read():
    text = model_text({"lane": "internship", "title": "Data Intern", "description": "x" * (MAX_DESCRIPTION + 10)})
    assert text.startswith("laneinternship Data Intern\n")
    assert text.count("x") == MAX_DESCRIPTION


def test_the_threshold_maximizes_f1():
    labels = [False, False, True, True]
    assert best_threshold(labels, np.array([0.1, 0.4, 0.6, 0.9])) == 0.6


def test_the_saved_model_takes_raw_text(tmp_path):
    texts = ["lanefulltime senior engineer", "lanefulltime junior engineer"]
    model = build_model(texts)
    model.fit(tf.constant(texts), np.array([0.0, 1.0]), epochs=1, verbose=0)
    model.save(tmp_path / "model.keras")
    loaded = keras.models.load_model(tmp_path / "model.keras")
    assert loaded.predict(tf.constant(texts), verbose=0).shape == (2, 1)
