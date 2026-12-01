# Architecture

1. Stream source reviews into per-class reservoirs, deduplicate normalized text and split by a stable hash of product ID. Report exact counts for the run. Count timestamped source reviews separately so the chart reflects the original monthly distribution.
2. Clean text, expand common negations, tokenize and lemmatize with WordNet. Fit Bag-of-Words and TF-IDF Naive Bayes on training data. Compare two BiLSTMs with identical settings and embeddings initialized from train-only Word2Vec or [Stanford GloVe 6B 50d](https://nlp.stanford.edu/projects/glove/).
3. Fine-tune [BERT Tiny](https://huggingface.co/prajjwal1/bert-tiny), the two-layer, 128-hidden-unit substitute for BERT Base. It uses its own pretrained tokenizer on review text. CUDA is selected only after a PyTorch operation succeeds.
4. Score all five classifiers on the same held-out products. Write classification reports, confusion matrices and training-set word clouds under `reports/`.
5. Streamlit selects among trained models. The FastAPI endpoint defaults to TF-IDF. Both detect supported aspect keywords in clauses and classify the matching clause.

## Limitations

Star scores are proxy sentiment labels. The roughly balanced benchmark sample changes the class distribution, so confidence is not a calibrated probability for naturally distributed reviews. Aspect sentiment is heuristic and can miss implicit aspects and mixed opinions in a clause. GloVe's full download is large. A locally acquired 50-dimensional text file can be supplied at `data/glove.6B.50d.txt`.
