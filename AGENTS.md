# review sentiment

Run `.\setup.ps1` then `.\run.ps1 test` in PowerShell. Keep unit tests independent of downloads and local model artifacts. Use `.\run.ps1 pipeline` only for intentional experiments.

Keep the TF-IDF preprocessing shared with API inference. For baseline experiments pass `--models bow tfidf` to both train.py and evaluate.py. Keep vectors, review data and model weights local. Label evaluation reports with the actual models and epoch counts.
