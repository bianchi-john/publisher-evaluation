# Publisher Evaluation

A local research tool that estimates the **reliability score (0–100) of a news outlet from the text of its
articles**, with the models of the paper *Traces of Reliability: Rating Unseen News Outlets from Their Anonymized Articles* (journal version, in
preparation).

Give it an article (a URL, or pasted text with the outlet's domain): the tool extracts the text, **anonymizes** it as in
the paper (links, e-mails, the outlet's own name, and every outlet and journalist found by GLiNER become placeholders),
and every available model predicts the score. The outlet's score is the mean over its articles. The released dataset
(the out-of-fold predictions of the paper for 25,524 articles of 226 outlets) is browsable from the start.

> The scores are **predictions of a model**, not ratings and not fact-checks. The NewsGuard scores the models were
> trained on are licensed: they are not included and never shown.

## Install

```bash
git clone https://github.com/bianchi-john/publisher-evaluation && cd publisher-evaluation
uv sync --extra cpu                      # CPU: TF-IDF and ModernBERT
uv run publisher-evaluation setup        # downloads GLiNER (about 1.8 GB) for the anonymization
uv run publisher-evaluation serve        # http://127.0.0.1:8000
```

With a CUDA GPU (about 18 GB free) the two frozen LLMs of the paper can score new articles as well:

```bash
uv sync --extra gpu
uv run publisher-evaluation setup --gpu-models    # Qwen3-Embedding-8B and Mistral-Small-24B (about 60 GB)
```

Mistral-Small-24B is a gated model on Hugging Face: accept its licence and log in (`huggingface-cli login`) first.
Without a GPU their scores on the released dataset are still shown.

Docker: `docker build -t publisher-evaluation . && docker run -p 127.0.0.1:8000:8000 -v pe-data:/app/data publisher-evaluation`.

Command line:

```bash
uv run publisher-evaluation evaluate https://example.com/2026/11/article
uv run publisher-evaluation evaluate --text article.txt --domain example.com --title "Title"
uv run publisher-evaluation evaluate URL --models tfidf,modernbert      # only some models
uv run publisher-evaluation models scan
```

## The models

| model | what it is | runs on | MAE (paper) | Spearman (paper) |
|---|---|---|---|---|
| TF-IDF + ridge | word and bigram frequencies, linear regression | CPU | 17.8 | 0.67 |
| Qwen3-Embedding-8B + ridge | frozen embedding model, linear regression on its vectors | GPU | 16.3 | 0.71 |
| Mistral-Small-24B + ridge | frozen LLM (4 bit, layer 27 chosen on the inner folds), linear regression on its vectors | GPU | 15.8 | 0.74 |
| ModernBERT | encoder fine-tuned on the task (ONNX, half precision) | CPU/GPU | 17.5 | 0.61 |

The MAE is the mean distance, in NewsGuard points, between the predicted and the true score of an outlet never seen in
training, with all its articles. It is the typical error of an outlet score: the interval the tool shows next to a
score describes how much the predictions of its articles vary, not this error.

Memory: each ModernBERT fold takes about 650 MB of RAM once loaded; by default up to 5 ONNX models stay in memory
(`--max-loaded-models N` to keep fewer, at about 1 s to reload one).

Each model has five versions, one per fold of outlets (`models/builtin/<model>/fold<k>/`). **Leakage guard:** for an
outlet of the paper (`dataset/split.csv`) only the version that never saw it is used; for a new outlet the score is
the mean of the five.

The large files are split into parts below 50 MB (`*.partNNN` + `parts.json` with SHA-256); the tool joins and checks
them the first time it starts. Every file of a model is listed with its SHA-256 in its `model.json`.

## Your own models

Any **regressor of the 0–100 score** in ONNX format can be added in `models/custom/<name>/` or imported as a ZIP from
the Models page. It is used only after strict checks (graph, signature, and a probe run on synthetic articles). See
[models/custom/README.md](models/custom/README.md).

## The pipeline of the paper

`pipeline/` holds the code that built the dataset, trained these models and computed every number of the paper (one
notebook per step, without outputs). The NewsGuard scores and the articles are not included: to run it you need your own
NewsGuard export and your own scraping. See [pipeline/README.md](pipeline/README.md).

## What is stored

- `dataset/` (released, read-only): `predictions.csv` (article id, URL, outlet, fold, the out-of-fold score of each
  model; no text, no NewsGuard score), `split.csv` (outlet, fold), `probes.jsonl`, `anonymizer.json`.
- `data/` (yours, local): `articles.csv` and `predictions.csv` of the articles you evaluate. Pasted text gets the id
  `user-<hash>`, so it is never mistaken for a downloaded page. The anonymized text is kept only if you ask.

## Limits

English, political news, 100–1,500 words (the range of the training data; outside it the tool refuses). One article is
a weak signal: the outlet mean over many articles is far more reliable. Read-only public instances can be started with
`serve --public --host 0.0.0.0`: they show the dataset but evaluate nothing.

## Licence

Code and models: Apache-2.0 (`LICENSE`). The released dataset (`dataset/predictions.csv`, `dataset/split.csv`):
CC BY 4.0. Models: derived from Qwen3-Embedding-8B (Apache-2.0), Mistral-Small-24B-Base-2501 (Apache-2.0),
ModernBERT-base (Apache-2.0); GLiNER `urchade/gliner_large-v2.1` (Apache-2.0).
