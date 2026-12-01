from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from inference import classify
from reviews import aspect_sentiment

app = FastAPI(title="Product Review Sentiment")


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def trim(cls, text):
        if not text.strip():
            raise ValueError("Review text is required.")
        return text.strip()


@app.post("/predict")
def predict(review: Review):
    try:
        result = classify(review.text)
        return {**result, "aspects": aspect_sentiment(review.text, classify)}
    except (FileNotFoundError, LookupError) as error:
        raise HTTPException(status_code=503, detail="Train the TF-IDF model and install WordNet.") from error
