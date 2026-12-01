import html
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ARTIFACTS = Path("artifacts")
VOCABULARY = 15000
LENGTH = 100
BERT = "prajjwal1/bert-tiny"
ASPECTS = {
    "price": r"price|cost|value|expensive|cheap",
    "quality": r"quality|durable|broke|material|poorly made",
    "packaging": r"package|packaging|bottle|container",
    "delivery": r"delivery|shipping|arrived|shipped",
    "scent": r"scent|smell|fragrance|odor",
    "performance": r"works|worked|results|effective|texture|coverage|lasting",
}


@lru_cache(maxsize=1)
def lemmatizer():
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


@lru_cache(maxsize=40000)
def lemma(token):
    wordnet = lemmatizer()
    return wordnet.lemmatize(wordnet.lemmatize(token, 'v'))


def clean(text):
    text = html.unescape(text).lower()
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b(ca|wo)n't\b", lambda match: {"ca": "can not", "wo": "will not"}[match[1]], text)
    return re.sub(r"n't\b", " not", text)


def tokenize(text):
    return [lemma(token) for token in re.findall(r"[^\W\d_]+", clean(text), flags=re.UNICODE)]


def features(text):
    return " ".join(tokenize(text))


def vocabulary(documents):
    counts = Counter(token for document in documents for token in document.split())
    return {token: index for index, (token, _) in enumerate(counts.most_common(VOCABULARY - 2), 2)}


def sequences(documents, vocab):
    import numpy as np

    values = np.zeros((len(documents), LENGTH), dtype="int32")
    for index, document in enumerate(documents):
        ids = [vocab.get(token, 1) for token in document.split()[:LENGTH]]
        values[index, :len(ids)] = ids
    return values


def aspect_sentiment(text, classify):
    matches = []
    for clause in re.split(r"[.!?;]+|\b(?:but|however|although)\b", text, flags=re.IGNORECASE):
        names = [name for name, pattern in ASPECTS.items()
                 if re.search(r"\b(?:" + pattern + r")\b", clause, flags=re.IGNORECASE)]
        if names:
            result = classify(clause.strip())
            matches.extend(dict(aspect=name, evidence=clause.strip(), label=result["label"])
                           for name in names)
    return matches
