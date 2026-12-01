# Amazon Product Review Sentiment

An independent implementation of the ByteWings Artificial Intelligence internship assignment specifications.

[Amazon Reviews 2023 All Beauty](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) has about 701,500 source reviews. Sample up to 6,000 unique eligible reviews per sentiment and fail preparation if the sample has fewer than 10,000 rows. The labels map one or two stars to negative, three to neutral, and four or five to positive.

## Windows quick start

Use 64-bit Python 3.11 or 3.12 and PowerShell from this repository. Pass the exact executable path to `setup.ps1` if multiple Python versions are installed.

```powershell
.\setup.ps1
.\run.ps1 pipeline
.\run.ps1 test
.\run.ps1 dashboard -Port 8502
```

Open `http://127.0.0.1:8502`. The pipeline can also be run as separate `prepare`, `train` and `evaluate` steps.

Start the API with `.\run.ps1 api -Port 8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body (@{text = 'The scent is lovely but the bottle leaked.'} | ConvertTo-Json)
```

## Artifacts and reports

Datasets and model artifacts are cached locally in `data/` and `artifacts/`. The evaluation scripts write measured results under `reports/`. See [verification status](reports/STATUS.md) for this checkout and [architecture](ARCHITECTURE.md) for experimental design.

The MIT license covers original project code only. Third-party data, pretrained weights and dependencies retain their own terms.


## Reproduce the measured run

After `setup.ps1`, run the following commands from the repository root. The trainer installs WordNet when needed. The optional lightweight GloVe download used for this run is the Gensim distribution of the Stanford Wikipedia 2014 + Gigaword 5 50-dimensional vectors. Remove its word2vec header and save the decompressed vectors as `data/glove.6B.50d.txt` to reuse them. The default trainer can also acquire these vectors from Stanford's full archive.

```powershell
.\run.ps1 prepare
.\.venv\Scripts\python.exe train.py --models bow tfidf word2vec glove bert --lstm-epochs 2 --bert-epochs 1
.\run.ps1 evaluate
```

For a faster baseline build, pass `--models bow tfidf` to both `train.py` and `evaluate.py`. This creates the TF-IDF artifact used by the API and both Naive Bayes classifiers shown in the dashboard.
