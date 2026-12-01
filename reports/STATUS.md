# Verification

Verified on Windows using 64-bit Python 3.11.15 and CPU inference. Automated tests reported 3 passed.

Compared both classical baselines, both BiLSTMs, and BERT Tiny on the same held-out split. Playwright exercised review analysis and trends. The live API returned probabilities and aspect labels for a valid review, HTTP 422 for a blank review, and HTTP 200 for the OpenAPI schema.

- [Observed dataset and split sizes](dataset.json)
- [Held-out evaluation](evaluation.json)
- [Artifact reproduction and launch commands](../README.md)
