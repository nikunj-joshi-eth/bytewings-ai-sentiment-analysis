import argparse
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from prepare import DATA, LABELS
from reviews import ARTIFACTS, BERT, LENGTH, features, sequences, vocabulary

GLOVE = "https://nlp.stanford.edu/data/wordvecs/glove.6B.zip"


def load_glove(vocab, matrix):
    local = DATA / "glove.6B.50d.txt"
    if local.exists():
        with local.open(encoding="utf-8") as stream:
            return fill_glove(stream, vocab, matrix)
    archive = DATA / "glove.6B.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urlretrieve(GLOVE, partial)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as source, source.open("glove.6B.50d.txt") as stream:
        return fill_glove((line.decode("utf-8") for line in stream), vocab, matrix)


def fill_glove(lines, vocab, matrix):
    matched = 0
    for line in lines:
        word, _, vector = line.partition(" ")
        if word in vocab:
            matrix[vocab[word]] = np.fromstring(vector, sep=" ", dtype="float32")
            matched += 1
    return matched


def fit_lstm(train, validation, epochs, embeddings=("word2vec", "glove")):
    import tensorflow as tf
    from gensim.models import Word2Vec

    tf.keras.utils.set_random_seed(42)
    words = [text.split() for text in train.tokens]
    vocab = vocabulary(train.tokens)
    x_train, x_val = [sequences(frame.tokens, vocab) for frame in (train, validation)]
    y_train, y_val = [frame.label.map(LABELS.index).to_numpy() for frame in (train, validation)]
    w2v = Word2Vec(words, vector_size=50, min_count=2, workers=1, seed=42, epochs=10)
    (ARTIFACTS / "vocabulary.json").write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(42)
    initial = rng.normal(0, 0.05, (len(vocab) + 2, 50)).astype("float32")
    initial[0] = 0
    for name in embeddings:
        tf.keras.utils.set_random_seed(42)
        matrix = initial.copy()
        if name == "word2vec":
            for token in w2v.wv.index_to_key:
                if token in vocab:
                    matrix[vocab[token]] = w2v.wv[token]
        else:
            print("GloVe vocabulary matches:", load_glove(vocab, matrix))
        model = tf.keras.Sequential([
            tf.keras.Input((LENGTH,), dtype="int32"),
            tf.keras.layers.Embedding(*matrix.shape, weights=[matrix], mask_zero=True),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(48)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(len(LABELS), activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(x_train, y_train, validation_data=(x_val, y_val), batch_size=64, epochs=epochs,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
        model.save(ARTIFACTS / f"{name}.keras")


def fit_bert(train, validation, epochs):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    device = "cpu"
    if torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda").add_(1)
            torch.cuda.synchronize()
            device = "cuda"
        except RuntimeError as error:
            print(f"CUDA verification failed, using CPU: {error}")
    print("BERT device:", device)
    tokenizer = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

    def batches(frame, shuffle):
        encoded = tokenizer(frame.text.tolist(), max_length=96, truncation=True,
                            padding="max_length", return_tensors="pt")
        labels = torch.tensor(frame.label.map(LABELS.index).to_numpy())
        return DataLoader(TensorDataset(encoded.input_ids, encoded.attention_mask, labels),
                          batch_size=32, shuffle=shuffle)

    train_batches, val_batches = batches(train, True), batches(validation, False)
    best, stale = float("inf"), 0
    destination = ARTIFACTS / "bert"
    for epoch in range(epochs):
        model.train()
        for ids, mask, labels in train_batches:
            optimizer.zero_grad()
            outputs = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for ids, mask, labels in val_batches:
                output = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
                total += output.loss.item() * len(labels)
        loss = total / len(validation)
        print(f"BERT epoch {epoch + 1}, validation loss {loss:.4f}", flush=True)
        if loss < best:
            model.save_pretrained(destination)
            tokenizer.save_pretrained(destination)
            best, stale = loss, 0
        else:
            stale += 1
            if stale >= 2:
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lstm-epochs", type=int, default=5)
    parser.add_argument("--bert-epochs", type=int, default=3)
    parser.add_argument("--models", nargs="+", choices=("bow", "tfidf", "word2vec", "glove", "bert"),
                        default=("bow", "tfidf", "word2vec", "glove", "bert"))
    args = parser.parse_args()
    import nltk

    try:
        nltk.corpus.wordnet.ensure_loaded()
    except LookupError:
        if not nltk.download("wordnet", quiet=True, raise_on_error=True):
            raise RuntimeError("WordNet was not installed.")
    frame = pd.read_csv(DATA / "reviews.csv", keep_default_na=False)
    train, validation = [frame.loc[frame.split == split].copy() for split in ("train", "validation")]
    for part in (train, validation):
        part["tokens"] = part.text.map(features)
    ARTIFACTS.mkdir(exist_ok=True)
    for name, vectorizer in (("bow", CountVectorizer), ("tfidf", TfidfVectorizer)):
        if name not in args.models:
            continue
        pipeline = make_pipeline(vectorizer(ngram_range=(1, 2), min_df=2, max_features=60000),
                                 MultinomialNB(alpha=0.5))
        pipeline.fit(train.tokens, train.label)
        joblib.dump(pipeline, ARTIFACTS / f"{name}.joblib")
    embeddings = [name for name in ("word2vec", "glove") if name in args.models]
    if embeddings:
        fit_lstm(train, validation, args.lstm_epochs, embeddings)
    if "bert" in args.models:
        fit_bert(train, validation, args.bert_epochs)


if __name__ == "__main__":
    main()
