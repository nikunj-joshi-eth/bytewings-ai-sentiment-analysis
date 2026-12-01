import json
from collections import Counter

import pandas as pd

from prepare import label_for_rating, main, split_for_product
from reviews import aspect_sentiment, clean, sequences, vocabulary


def test_text_and_labels():
    assert [label_for_rating(rating) for rating in range(1, 6)] == [
        "negative", "negative", "neutral", "positive", "positive"]
    assert clean("<b>Can't</b> and didn't") == " can not  and did not"
    assert list(sequences(["great unseen"], vocabulary(["great"]))[0, :3]) == [2, 1, 0]
    aspects = aspect_sentiment("Good price but unpleasant scent.", lambda _: {"label": "neutral"})
    assert [item["aspect"] for item in aspects] == ["price", "scent"]


def test_sample_and_trends(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    with (data / "All_Beauty.jsonl").open("w", encoding="utf-8") as stream:
        for rating in (1, 3, 5):
            for index in range(3500):
                row = dict(parent_asin=f"product{index % 100}", text=f"review {rating} {index}",
                           rating=rating, timestamp=1600000000000)
                stream.write(json.dumps(row) + "\n")
    main()
    reviews = pd.read_csv(data / "reviews.csv")
    assert Counter(reviews.label) == {"negative": 3500, "neutral": 3500, "positive": 3500}
    for row in reviews.itertuples():
        product = f"product{int(row.text.split()[-1]) % 100}"
        assert row.split == split_for_product(product)
    trends = pd.read_csv(data / "trends.csv")
    assert set(trends.month) == {"2020-09"}
    assert trends.reviews.sum() == 10500
