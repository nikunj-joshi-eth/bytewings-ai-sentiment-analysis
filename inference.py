import json
from functools import lru_cache

import joblib
import numpy as np

from prepare import LABELS
from reviews import ARTIFACTS, features, sequences

MODELS = ("bow", "tfidf", "word2vec", "glove", "bert")


@lru_cache
def load(name):
    if name in ("bow", "tfidf"):
        return joblib.load(ARTIFACTS / f"{name}.joblib")
    if name in ("word2vec", "glove"):
        import tensorflow as tf
        vocab = json.loads((ARTIFACTS / "vocabulary.json").read_text(encoding="utf-8"))
        return tf.keras.models.load_model(ARTIFACTS / f"{name}.keras", compile=False), vocab
    if name == "bert":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = ARTIFACTS / "bert"
        return AutoModelForSequenceClassification.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)
    raise ValueError(f"Unknown model: {name}")


def probabilities(texts, name="tfidf"):
    model = load(name)
    if name in ("bow", "tfidf"):
        matrix = model.predict_proba([features(text) for text in texts])
        return matrix[:, [list(model.classes_).index(label) for label in LABELS]]
    if name in ("word2vec", "glove"):
        network, vocab = model
        return network.predict(sequences([features(text) for text in texts], vocab), verbose=0)
    import torch
    network, tokenizer = model
    output = []
    with torch.inference_mode():
        for index in range(0, len(texts), 32):
            encoded = tokenizer(texts[index:index + 32], truncation=True, max_length=96,
                                padding=True, return_tensors="pt")
            output.append(network(**encoded).logits.softmax(dim=-1).numpy())
    return np.concatenate(output)


def classify(text, name="tfidf"):
    scores = probabilities([text], name)[0]
    return dict(label=LABELS[int(scores.argmax())],
                probabilities={label: float(score) for label, score in zip(LABELS, scores)})
