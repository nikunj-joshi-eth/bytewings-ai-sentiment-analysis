from pathlib import Path

import pandas as pd
import streamlit as st

from inference import MODELS, classify
from prepare import DATA
from reviews import ARTIFACTS, aspect_sentiment

st.set_page_config(page_title="Review Sentiment", layout="wide")
st.title("Review Sentiment")
st.caption("Amazon All Beauty · three sentiment classes · product aspects")
analysis, trends = st.tabs(["Analyze a review", "Dataset trends"])
with analysis:
    available = [name for name in MODELS if (ARTIFACTS / {
        "bow": "bow.joblib", "tfidf": "tfidf.joblib", "word2vec": "word2vec.keras",
        "glove": "glove.keras", "bert": "bert/config.json"}[name]).exists()]
    if available:
        name = st.selectbox("Classifier", available, index=available.index("tfidf") if "tfidf" in available else 0)
        review = st.text_area("Review text", max_chars=10000)
        if st.button("Analyze", disabled=not review.strip()):
            result = classify(review, name)
            st.metric("Sentiment", result["label"].title())
            st.bar_chart(pd.Series(result["probabilities"], name="Confidence"))
            aspects = aspect_sentiment(review, lambda text: classify(text, name))
            if aspects:
                st.dataframe(aspects, hide_index=True)
            else:
                st.caption("No supported aspects were detected.")
    else:
        st.info("Run the training pipeline to create a review classifier.")
with trends:
    path = DATA / "trends.csv"
    if path.exists():
        data = pd.read_csv(path)
        data["month"] = pd.to_datetime(data.month)
        st.line_chart(data.pivot_table(index="month", columns="label", values="reviews", fill_value=0))
        st.caption("Monthly source review counts based on UTC timestamps and star-derived labels.")
    else:
        st.info("Run dataset preparation to generate monthly trends.")
    columns = st.columns(2)
    for column, label in zip(columns, ("positive", "negative")):
        path = Path("reports") / f"words_{label}.png"
        if path.exists():
            column.image(str(path), caption=f"{label.title()} training reviews")
