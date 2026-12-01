import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from wordcloud import WordCloud

from inference import MODELS, probabilities
from prepare import DATA, LABELS
from reviews import tokenize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    frame = pd.read_csv(DATA / "reviews.csv", keep_default_na=False)
    test = frame[frame.split == "test"]
    reports = Path("reports")
    results = {"test_reviews": len(test), "models": {}}
    for name in args.models:
        predicted = [LABELS[index] for index in probabilities(test.text.tolist(), name).argmax(axis=1)]
        results["models"][name] = classification_report(test.label, predicted, labels=LABELS,
                                                       output_dict=True, zero_division=0)
        ConfusionMatrixDisplay.from_predictions(test.label, predicted, labels=LABELS, cmap="Blues")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(reports / f"confusion_{name}.png", dpi=140)
        plt.close()
    for label in ("positive", "negative"):
        reviews = frame[(frame.split == "train") & (frame.label == label)]
        counts = Counter(word for text in reviews.text for word in tokenize(text)
                         if word not in ENGLISH_STOP_WORDS or word in {"not", "no"})
        WordCloud(width=900, height=440, background_color="white", random_state=42
                  ).generate_from_frequencies(counts).to_file(reports / f"words_{label}.png")
    (reports / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
