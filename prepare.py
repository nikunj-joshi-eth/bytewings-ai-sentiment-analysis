import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA = Path("data")
URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl"
LABELS = ("negative", "neutral", "positive")


def label_for_rating(rating):
    return "negative" if rating <= 2 else "positive" if rating >= 4 else "neutral"


def split_for_product(product):
    bucket = int(hashlib.sha256(product.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def main():
    DATA.mkdir(exist_ok=True)
    source = DATA / "All_Beauty.jsonl"
    compressed = source.with_suffix(".jsonl.gz")
    if compressed.exists():
        source = compressed
    if not source.exists():
        partial = source.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.replace(source)
    rng = random.Random(42)
    limit = 6000
    sample = {label: [] for label in LABELS}
    counts = Counter()
    trends = Counter()
    seen = set()
    total = 0
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            total += 1
            product = row.get("parent_asin")
            review = (row.get("text") or "").strip()
            timestamp = row.get("timestamp")
            if not product or not review or not timestamp or row.get("rating") is None:
                continue
            label = label_for_rating(row["rating"])
            month = pd.Timestamp(timestamp, unit="ms", tz="UTC").strftime("%Y-%m")
            trends[month, label] += 1
            digest = hashlib.sha256(" ".join(review.casefold().split()).encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            counts[label] += 1
            index = counts[label] - 1 if counts[label] <= limit else rng.randrange(counts[label])
            if index >= limit:
                continue
            example = dict(text=review, label=label, split=split_for_product(product))
            if counts[label] <= limit:
                sample[label].append(example)
            else:
                sample[label][index] = example
    frame = pd.DataFrame([row for group in sample.values() for row in group])
    if len(frame) < 10000:
        raise ValueError("Source yielded fewer than 10,000 eligible sampled reviews.")
    frame.to_csv(DATA / "reviews.csv", index=False)
    pd.DataFrame([(month, label, count) for (month, label), count in sorted(trends.items())],
                 columns=["month", "label", "reviews"]).to_csv(DATA / "trends.csv", index=False)
    stats = dict(source_rows=total, unique_eligible=dict(counts), sample_rows=len(frame),
                 sample_by_split=frame.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict())
    Path("reports").mkdir(exist_ok=True)
    Path("reports/dataset.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
